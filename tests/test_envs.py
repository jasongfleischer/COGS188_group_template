import pytest

from src.envs import ENV_CONFIG, LIDAR_SLICE, SPLITS, make_env


def test_splits_disjoint():
    ranges = {k: set(range(s, s + n)) for k, (s, n) in SPLITS.items()}
    assert not ranges["test"] & (ranges["train_varied"] | ranges["val"])
    assert not ranges["val"] & ranges["train_varied"]
    assert ranges["train_fixed"] <= ranges["train_varied"]


def test_make_env_obs_shape():
    env = make_env("val")
    obs, _ = env.reset(seed=500)
    assert obs.shape == (259,)
    env.close()


def test_config_values():
    assert ENV_CONFIG["traffic_density"] == 0.1 and ENV_CONFIG["accident_prob"] == 0.8
    assert ENV_CONFIG["horizon"] == 1000 and ENV_CONFIG["use_render"] is False


def test_lidar_slice_is_last_240():
    assert (LIDAR_SLICE.start, LIDAR_SLICE.stop) == (19, 259)


def test_split_values():
    assert SPLITS == {
        "train_fixed": (1000, 5),
        "train_varied": (1000, 50),
        "val": (500, 20),
        "test": (0, 50),
    }


def test_unknown_split_raises():
    with pytest.raises(KeyError):
        make_env("nope")


def test_env_uses_split_seed_range():
    env = make_env("train_fixed")
    env.reset(seed=1000)
    with pytest.raises(AssertionError):  # seed 0 is a test map, must be rejected
        env.reset(seed=0)
    env.close()
