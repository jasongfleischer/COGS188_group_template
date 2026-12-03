"""Environment config, scenario splits, and the env factory (Task 2).

Every condition uses the same ENV_CONFIG; only the training split differs.
"""
import gymnasium as gym
from metadrive.envs import MetaDriveEnv

from src.noise_wrapper import LIDAR_SLICE, NOISE_LEVELS, LidarNoiseWrapper  # noqa: F401 (LIDAR_SLICE re-exported)

ENV_CONFIG: dict = dict(
    traffic_density=0.1,
    accident_prob=0.8,
    horizon=1000,
    use_render=False,
)

# split -> (start_seed, num_scenarios). train_fixed is a subset of train_varied so the
# F-vs-V comparison changes map diversity only. Test seeds 0-49 never overlap training/val.
SPLITS: dict[str, tuple[int, int]] = {
    "train_fixed": (1000, 5),
    "train_varied": (1000, 50),
    "val": (500, 20),
    "test": (0, 50),
}

TRAIN_NOISE_LEVELS = ["L0", "L1", "L2"]  # L3 is held out for testing


def make_env(split: str, noise_level: str | tuple = "L0", train_noise: bool = False, seed: int | None = None) -> gym.Env:
    """Build a MetaDrive env on `split`, optionally with LiDAR noise.

    train_noise=True samples a level from L0-L2 at every reset (noise_level is then ignored).
    `seed` seeds the noise RNG (reset(seed=s) reseeds it per scenario).
    """
    start, num = SPLITS[split]  # KeyError on unknown split
    env = MetaDriveEnv({**ENV_CONFIG, "start_seed": start, "num_scenarios": num})
    if train_noise:
        return LidarNoiseWrapper(env, train_levels=TRAIN_NOISE_LEVELS, seed=seed)
    if noise_level == "L0":
        return env
    return LidarNoiseWrapper(env, level=noise_level, seed=seed)
