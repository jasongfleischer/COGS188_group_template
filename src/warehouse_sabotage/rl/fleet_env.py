"""Single-agent view of the warehouse for a learning honest robot (agents and environments; partial observability).

One robot (the learner) is driven by the caller's actions from rware's local observation; the other robots run the
usual fleet (A* honest robots, optionally a scripted saboteur). The A* robots treat the learner as a non-cooperating
robot: it is an obstacle at its current tile and is not in the reservation table, because its moves are not planned.
The saboteur ignores the learner (it targets ``ctx.honest_ids``, the A* robots).

Reward for the learner: the wrapper's honest reward (+10 per delivery, -0.01 per step) plus ``pickup_bonus`` when it
picks up a currently requested shelf (shaping, proposal section on DQN). The bonus is paid once per shelf while it
stays requested; otherwise picking up and dropping the same shelf farms it (seen in the first smoke run).

``learner="astar"`` puts an ordinary A* honest robot in the learner's slot and ignores the given action; it gives the
A* benchmark in exactly the same setting.

Week 9 additions (defaults reproduce Week 8 exactly):
- ``oracle`` (default True, as in Week 8). With ``oracle=False`` the A* robots do not know the saboteur from step 0;
  the learner is still an obstacle for them (it is never planned), see ``LearnerContext``.
- ``monitor``: path of a saved QuarantineMonitor (``monitor/quarantine.py``). A fresh monitor is loaded in every
  ``reset`` and watches all robots, the learner included, from the live debug rows. The learner has no plan or target,
  so its ``planned_cells`` are empty and its target is NaN (a distribution shift against the A* traces the monitor
  was trained on). Flags are tracked separately for the learner, the saboteur and the A* teammates.
- The learner's action is given to its policy before ``fleet.act`` so the monitor logs the action actually taken.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..agents.base import FleetContext
from ..agents.controller import FleetController
from ..agents.honest_astar import HonestAStarPolicy
from ..agents.saboteur_scripted import BEHAVIOURS, ScriptedSaboteur
from ..env.make_env import make_env
from ..env.reward_wrapper import SabotageRewardWrapper
from ..env.state import extract_state
from ..monitor.quarantine import load_monitor
from ..planning.grid_graph import NOOP


@dataclass
class LearnerContext(FleetContext):
    """FleetContext in which the externally driven robots are always obstacles for the A* planners.

    The base class derives "rogue" from the oracle flag, so with ``oracle=False`` the learner (not planned, not in the
    reservation table) would suddenly be treated as a cooperating robot. Keeping it an obstacle in every condition
    makes the blind and monitored fleets differ only in what they know about the saboteur."""
    external_ids: frozenset[int] = frozenset()

    def is_rogue(self, rid: int) -> bool:
        return rid in self.external_ids or super().is_rogue(rid)


class ExternalPolicy:
    """Placeholder in the fleet for the learner; ``action`` is set by the caller before each fleet step."""

    def __init__(self) -> None:
        self.action = NOOP

    def reset(self, state, robot_id, rng) -> None:
        self.action = NOOP

    def act(self, state) -> int:
        return self.action

    def debug_info(self) -> dict:
        return {"phase": "learner", "plan_len": np.nan, "plan_ms": np.nan, "nodes_expanded": np.nan,
                "replanned": False, "sabotage_active": False}


class FleetEnv:
    def __init__(self, layout: str, env: dict | None = None, planner: dict | None = None, kind: str = "honest",
                 saboteur: dict | None = None, pickup_bonus: float = 1.0, learner: str = "external",
                 oracle: bool = True, monitor: str | Path | None = None):
        if kind != "honest" and kind not in BEHAVIOURS:
            raise ValueError(f"kind must be 'honest' or a saboteur behaviour, got {kind!r}")
        if learner not in ("external", "astar"):
            raise ValueError(f"learner must be 'external' or 'astar', got {learner!r}")
        if monitor is not None and not Path(monitor).is_file():
            raise FileNotFoundError(f"monitor model not found: {monitor} (data/models/ is gitignored; see docs)")
        self.kind, self.planner, self.saboteur_cfg = kind, planner or {}, saboteur or {}
        self.pickup_bonus, self.learner = pickup_bonus, learner
        self.oracle, self.monitor_path = bool(oracle), None if monitor is None else Path(monitor)
        self.env = SabotageRewardWrapper(make_env({**(env or {}), "layout": layout}), kind in BEHAVIOURS,
                                         (lambda: self.fleet.monitor.flagged()) if monitor is not None else None)
        self.obs_dim = self.env.observation_space[0].shape[0]
        self.n_actions = 5

    def reset(self, seed: int) -> np.ndarray:
        obs, info = self.env.reset(seed=seed)
        w = self.env.unwrapped
        n = len(w.agents)
        rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n + 1)]
        sab = info["saboteur_id"]
        self.rid = int(rngs[n].choice([i for i in range(n) if i != sab]))
        astar = {i for i in range(n) if i != sab and (i != self.rid or self.learner == "astar")}
        external = frozenset(i for i in range(n) if i not in astar and i != sab)
        ctx = LearnerContext(self.planner, frozenset(astar), oracle=self.oracle, external_ids=external)
        policies = []
        for i in range(n):
            if i in astar:
                policies.append(HonestAStarPolicy(ctx))
            elif i == sab:
                policies.append(ScriptedSaboteur(ctx, self.kind, **self.saboteur_cfg.get(self.kind, {}),
                                                 **self.saboteur_cfg.get("common", {})))
            else:
                policies.append(ExternalPolicy())
        monitor = load_monitor(self.monitor_path) if self.monitor_path is not None else None
        self.fleet = FleetController(policies, ctx, monitor)
        if monitor is not None:
            monitor.debug = self.fleet.debug_info  # robots' planned tiles and targets, as in build_fleet
        self.state = extract_state(w, 0)
        self.fleet.reset(self.state, rngs[:n])
        self.sab = sab
        self.flag_t: dict[int, int] = {}  # robot -> env step at which the monitor first flagged it
        self._max_score: dict[int, float] = {}
        self.bonus_paid: set[int] = set()
        self.stats = {"learner_deliveries": 0, "learner_pickups": 0, "honest_deliveries": 0}
        if monitor is not None:
            self._track_flags()  # adds the (zero) flag columns so every step reports the same keys
        return np.asarray(obs[self.rid], dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """Advance every robot one step. Returns (learner observation, learner reward, done)."""
        if self.learner == "external":
            self.fleet.policies[self.rid].action = int(action)  # before fleet.act: the monitor logs this action
        actions = self.fleet.act(self.state)
        requested = set(self.state.requested_shelf_ids)
        obs, rewards, done, _, info = self.env.step(actions)
        self.state = extract_state(self.env.unwrapped, self.state.t + 1)
        ev = info["events"]
        r = float(rewards[self.rid])
        self.bonus_paid &= set(self.state.requested_shelf_ids)
        shelf = self.state.robots[self.rid].carrying_shelf_id
        if ev["picked_up"][self.rid] and shelf in requested:
            self.stats["learner_pickups"] += 1
            if shelf not in self.bonus_paid:
                r += self.pickup_bonus
                self.bonus_paid.add(shelf)
        self.stats["learner_deliveries"] += ev["delivered"][self.rid]
        self.stats["honest_deliveries"] += sum(d for i, d in enumerate(ev["delivered"]) if i != self.sab)
        if self.fleet.monitor is not None:
            self._track_flags()
        return np.asarray(obs[self.rid], dtype=np.float32), r, bool(done)

    def _track_flags(self) -> None:
        """Monitor outcomes, kept apart: the saboteur (detection), the learner and the A* teammates (false flags)."""
        for rid in self.fleet.monitor.flagged():
            self.flag_t.setdefault(rid, self.state.t)
        for rid, sc in self.fleet.monitor.scores().items():  # highest window score so far: margin to the threshold
            self._max_score[rid] = max(self._max_score.get(rid, 0.0), sc)
        mate_scores = [v for i, v in self._max_score.items() if i not in (self.rid, self.sab)]
        mates = [i for i in self.flag_t if i not in (self.rid, self.sab)]
        self.stats.update({
            "learner_flagged": int(self.rid in self.flag_t),
            "astar_flagged": len(mates),
            "saboteur_flagged": int(self.sab is not None and self.sab in self.flag_t),
            "saboteur_flag_step": float(self.flag_t.get(self.sab, np.nan)) if self.sab is not None else np.nan,
            "learner_max_score": self._max_score.get(self.rid, np.nan),
            "astar_max_score": max(mate_scores) if mate_scores else np.nan,
            "saboteur_max_score": self._max_score.get(self.sab, np.nan) if self.sab is not None else np.nan,
        })

    def close(self) -> None:
        self.env.close()
