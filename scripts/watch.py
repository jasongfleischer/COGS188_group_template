"""Watch a rule-based driver (IDM) in a live top-down window. Run from a terminal: python scripts/watch.py"""
from metadrive.envs import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy

if __name__ == "__main__":
    # start_seed=1000 is a training map. Seeds 0-49 are the test split.
    env = MetaDriveEnv(dict(
        use_render=False, agent_policy=IDMPolicy,
        traffic_density=0.1, accident_prob=0.8, horizon=1000, start_seed=1000,
    ))
    try:
        env.reset()
        for _ in range(1000):
            _, _, terminated, truncated, _ = env.step([0, 0])  # IDM chooses the real action
            env.render(mode="topdown", screen_size=(800, 800), film_size=(2000, 2000))
            if terminated or truncated:
                break
    finally:
        env.close()
