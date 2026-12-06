import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from src.envs import make_env, SPLITS

CONDITIONS = {
    'F-C': ('train_fixed', False),
    'F-N': ('train_fixed', True),
    'V-C': ('train_varied', False),
    'V-N': ('train_varied', True),
}


def parse_args():
    parser = argparse.ArgumentParser(description='Train PPO agents in MetaDrive')
    parser.add_argument('--condition', choices=CONDITIONS.keys(), required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timesteps', type=int, default=50000)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    parser.add_argument('--checkpoint-freq', type=int, default=250000)
    parser.add_argument('--output-dir', default='results/training')
    parser.add_argument('--resume', default=None)
    return parser.parse_args()


class ScenarioSeedWrapper(gym.Wrapper):
    """Keep PPO RNG seeds separate from MetaDrive scenario indices."""

    def __init__(self, env, split, seed):
        super().__init__(env)
        self.start, self.count = SPLITS[split]
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        scenario_seed = int(self.rng.integers(self.start, self.start + self.count))
        return self.env.reset(seed=scenario_seed)


def create_env(split, train_noise, seed, rank):
    def init_env():
        env = make_env(split=split, noise_level='L0',
                       train_noise=train_noise, seed=seed + rank)
        env = ScenarioSeedWrapper(env, split, seed + rank)
        return Monitor(env)
    return init_env


def build_vec_env(args):
    split, train_noise = CONDITIONS[args.condition]
    factories = [create_env(split, train_noise, args.seed, i)
                 for i in range(args.n_envs)]
    if args.n_envs == 1:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories, start_method='spawn')


def build_model(args, env):
    if args.resume:
        print(f'Resuming from {args.resume}')
        return PPO.load(args.resume, env=env, device=args.device)
    return PPO('MlpPolicy', env, learning_rate=args.lr, n_steps=2048,
               batch_size=64, gamma=0.99, gae_lambda=0.95,
               policy_kwargs={'net_arch': {'pi': [64, 64], 'vf': [64, 64]}},
               seed=args.seed, device=args.device, verbose=1)


def save_config(args, model, run_dir):
    split, train_noise = CONDITIONS[args.condition]
    config = vars(args).copy()
    config.update(split=split, train_noise=train_noise, algorithm='PPO',
                  policy='MlpPolicy', n_steps=model.n_steps,
                  batch_size=model.batch_size, gamma=model.gamma,
                  gae_lambda=model.gae_lambda,
                  learning_rate=float(model.lr_schedule(1.0)),
                  device=str(model.device), torch_version=str(torch.__version__),
                  starting_timesteps=model.num_timesteps)
    filename = 'resume_config.json' if args.resume else 'config.json'
    with open(run_dir / filename, 'w') as f:
        json.dump(config, f, indent=4)


def main():
    args = parse_args()
    if min(args.n_envs, args.timesteps, args.checkpoint_freq) < 1:
        raise ValueError('n-envs, timesteps and checkpoint-freq must be positive')
    run_dir = Path(args.output_dir) / f'{args.condition}_seed{args.seed}'
    checkpoint_dir = run_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f'MetaDrive PPO training: {args.condition}, seed={args.seed}, '
          f'target={args.timesteps}, lr={args.lr}, envs={args.n_envs}, device={args.device}')
    env = build_vec_env(args)
    try:
        model = build_model(args, env)
        save_config(args, model, run_dir)
        callback = CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),
            save_path=str(checkpoint_dir), name_prefix='ppo')
        start_steps = model.num_timesteps
        remaining_steps = args.timesteps - start_steps
        if remaining_steps <= 0:
            print('Training target already reached.')
            return
        start_time = time.perf_counter()
        model.learn(total_timesteps=remaining_steps, callback=callback,
                    reset_num_timesteps=not bool(args.resume))
        elapsed = time.perf_counter() - start_time
        trained_steps = model.num_timesteps - start_steps
        model.save(str(run_dir / 'final_model'))
        summary = dict(condition=args.condition, seed=args.seed,
                       requested_timesteps=args.timesteps,
                       actual_timesteps=model.num_timesteps,
                       steps_this_session=trained_steps, elapsed_seconds=elapsed,
                       steps_per_second=trained_steps / elapsed,
                       device=str(model.device))
        with open(run_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=4)
        print(json.dumps(summary, indent=4))
        print(f'Model saved to: {run_dir}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
