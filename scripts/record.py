"""Record a top-down demo video of a trained PPO policy (Task 10, run on the Mac).

python scripts/record.py --model runs/V-C_s0/final.zip --scenario 7 --noise L2 --out demos/V-C_test7_L2.mp4
"""
import argparse
import os
import sys

import imageio
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.envs import SPLITS, make_env  # noqa: E402


def record(model_path: str, scenario: int, noise: str, out: str, split: str = "test", fps: int = 20, size: int = 608) -> dict:
    start, num = SPLITS[split]
    if not start <= scenario < start + num:
        raise ValueError(f"scenario {scenario} is not in split '{split}' [{start}, {start + num})")
    model = PPO.load(model_path, device="cpu")
    env = make_env(split, noise_level=noise)
    frames, info = [], {}
    try:
        obs, _ = env.reset(seed=scenario)  # same seed -> same map and same noise for every policy
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            frame = env.unwrapped.render(mode="topdown", window=False, screen_size=(size, size), film_size=(2000, 2000),
                               text={"noise": noise, "scenario": scenario, "speed": f"{info.get('velocity', 0):.1f}"})
            frames.append(np.asarray(frame, dtype=np.uint8))
            if terminated or truncated:
                break
    finally:
        env.close()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    imageio.mimsave(out, frames, fps=fps)
    keys = ("arrive_dest", "crash_vehicle", "crash_object", "out_of_road", "max_step", "route_completion")
    return {k: info.get(k) for k in keys} | {"frames": len(frames)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenario", type=int, required=True, help="seed within the split")
    ap.add_argument("--noise", default="L0", choices=["L0", "L1", "L2", "L3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(record(a.model, a.scenario, a.noise, a.out, a.split))
