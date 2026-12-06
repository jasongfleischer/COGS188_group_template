from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


def test_model_checkpoint(tmp_path):
    env = make_vec_env("CartPole-v1", n_envs=1)

    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=64,
            batch_size=32,
            device="cpu",
            verbose=0
        )

        model.learn(total_timesteps=128)

        checkpoint = tmp_path / "model"
        model.save(checkpoint)

        assert checkpoint.with_suffix(".zip").exists()

        loaded_model = PPO.load(checkpoint, env=env)

        assert loaded_model.num_timesteps == 128

    finally:
        env.close()


def test_resume_training(tmp_path):
    env = make_vec_env("CartPole-v1", n_envs=1)

    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=64,
            batch_size=32,
            device="cpu",
            verbose=0
        )

        model.learn(total_timesteps=128)

        checkpoint = tmp_path / "checkpoint"
        model.save(checkpoint)

        loaded_model = PPO.load(checkpoint, env=env)

        loaded_model.learn(
            total_timesteps=128,
            reset_num_timesteps=False
        )

        assert loaded_model.num_timesteps == 256

    finally:
        env.close()