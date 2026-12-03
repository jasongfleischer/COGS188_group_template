"""LiDAR sensor-degradation model (Task 3).

Order of operations is fixed by the spec (docs/design.md section 6) and pinned by tests/test_noise.py:
  1. Gaussian noise on beams that hit something (value < 1.0), clip to [0, 1]
  2. range clip: values above c become 1.0
  3. dropout: dropped beams become 1.0
so a "no return" reading is always exactly 1.0.
"""
import gymnasium as gym
import numpy as np

# In the (259,) observation: 9 state + 10 navigation values, then 240 LiDAR beams.
# Confirmed in Task 1 (LidarStateObservation.observe, num_others=0).
# Defined here (and re-exported by src.envs) to avoid a circular import.
LIDAR_SLICE = slice(19, 259)

# level -> (sigma, p_drop, clip)
NOISE_LEVELS: dict[str, tuple[float, float, float]] = {
    "L0": (0.0, 0.0, 1.0),
    "L1": (0.05, 0.10, 0.8),
    "L2": (0.10, 0.25, 0.6),
    "L3": (0.20, 0.50, 0.4),
}


def _resolve(level):
    return NOISE_LEVELS[level] if isinstance(level, str) else tuple(level)


def corrupt_lidar(lidar: np.ndarray, level: tuple[float, float, float], rng: np.random.Generator) -> np.ndarray:
    """Return a corrupted copy of `lidar` (values in [0, 1], 1.0 = no return)."""
    sigma, p_drop, clip = level
    lidar = np.asarray(lidar)
    # Draw full-size arrays every call so RNG consumption doesn't depend on the data.
    noise = rng.normal(0.0, sigma, lidar.shape)
    drop = rng.random(lidar.shape) < p_drop
    out = lidar.astype(np.float64, copy=True)
    hit = lidar < 1.0
    out[hit] = np.clip(out[hit] + noise[hit], 0.0, 1.0)
    out[out > clip] = 1.0
    out[drop] = 1.0
    return out.astype(lidar.dtype if np.issubdtype(lidar.dtype, np.floating) else np.float64)


class LidarNoiseWrapper(gym.ObservationWrapper):
    """Corrupts only obs[LIDAR_SLICE].

    level:        fixed level name (or (sigma, p, clip) tuple).
    train_levels: if given, one level is sampled uniformly at every reset (per episode, not per step).
    reset(seed=s) reseeds the noise RNG from s, so every policy sees identical noise on a scenario.
    """

    def __init__(self, env, level="L0", train_levels: list[str] | None = None, seed=None):
        super().__init__(env)
        self.train_levels = list(train_levels) if train_levels else None
        self.level = level
        self._level = _resolve(level)
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.train_levels:
            self.level = self.train_levels[self._rng.integers(len(self.train_levels))]
            self._level = _resolve(self.level)
        # MetaDriveEnv.reset() doesn't accept `options`, so forward only the seed.
        obs, info = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        return self.observation(obs), info

    def observation(self, obs):
        obs = np.array(obs, copy=True)
        obs[LIDAR_SLICE] = corrupt_lidar(obs[LIDAR_SLICE], self._level, self._rng)
        return obs
