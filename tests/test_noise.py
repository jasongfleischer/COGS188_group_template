import numpy as np

from src.envs import LIDAR_SLICE, make_env
from src.noise_wrapper import NOISE_LEVELS, corrupt_lidar


def rng():
    return np.random.default_rng(0)


x = np.linspace(0.05, 1.0, 240)


def test_L0_identity():
    assert np.array_equal(corrupt_lidar(x, NOISE_LEVELS["L0"], rng()), x)


def test_no_return_stays_exactly_one():
    ones = np.ones(240)
    for lvl in NOISE_LEVELS.values():
        assert np.all(corrupt_lidar(ones, lvl, rng()) == 1.0)


def test_output_in_unit_interval():
    out = corrupt_lidar(x, NOISE_LEVELS["L3"], rng())
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_range_clip():
    out = corrupt_lidar(np.full(240, 0.7), (0.0, 0.0, 0.6), rng())
    assert np.all(out == 1.0)


def test_dropout_rate_and_value():
    out = corrupt_lidar(np.full(240_000, 0.3), (0.0, 0.25, 1.0), rng())
    dropped = out == 1.0
    assert abs(dropped.mean() - 0.25) < 0.01


def test_deterministic_given_seed():
    a = corrupt_lidar(x, NOISE_LEVELS["L2"], rng())
    b = corrupt_lidar(x, NOISE_LEVELS["L2"], rng())
    assert np.array_equal(a, b)


def test_input_not_mutated():
    before = x.copy()
    corrupt_lidar(x, NOISE_LEVELS["L3"], rng())
    assert np.array_equal(x, before)


def test_wrapper_leaves_non_lidar_dims():
    # MetaDrive allows only one live env per process, so build them one at a time.
    env = make_env("val", noise_level="L3")
    o_noisy, _ = env.reset(seed=500)
    env.close()
    clean = make_env("val")
    o_clean, _ = clean.reset(seed=500)
    clean.close()
    mask = np.ones(259, bool)
    mask[LIDAR_SLICE] = False
    assert np.allclose(o_noisy[mask], o_clean[mask])


def test_wrapper_corrupts_lidar_and_stays_in_space():
    env = make_env("val", noise_level="L3")
    o, _ = env.reset(seed=500)
    o2, *_ = env.step(env.action_space.sample())
    for ob in (o, o2):
        assert ob.shape == (259,) and ob.dtype == np.float32
        assert ob.min() >= 0.0 and ob.max() <= 1.0
    env.close()


def test_same_seed_same_noise_across_resets():
    env = make_env("val", noise_level="L2")
    a, _ = env.reset(seed=505)
    env.reset(seed=510)
    b, _ = env.reset(seed=505)
    assert np.array_equal(a, b)
    env.close()


def test_train_levels_sampled_per_episode_not_per_step():
    env = make_env("train_varied", train_noise=True)
    levels = set()
    for s in range(1000, 1012):
        env.reset(seed=s)
        lvl = env.level
        levels.add(lvl)
        env.step(env.action_space.sample())
        assert env.level == lvl  # unchanged within the episode
    assert levels <= {"L0", "L1", "L2"}  # L3 is held out of training
    assert len(levels) > 1  # 12 draws from 3 levels
    env.close()


def test_wrapper_applies_corruption_to_lidar_slice_only():
    # custom level: drop every beam -> the whole slice must read exactly "no return"
    env = make_env("val", noise_level=(0.0, 1.0, 1.0))
    obs, _ = env.reset(seed=500)
    obs2, *_ = env.step(env.action_space.sample())
    env.close()
    assert np.all(obs[LIDAR_SLICE] == 1.0) and np.all(obs2[LIDAR_SLICE] == 1.0)
    assert not np.all(obs[:19] == 1.0)  # state/navigation dims untouched
