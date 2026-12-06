"""Train all final PPO conditions with a validation-selected learning rate."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lr', type=float, required=True, choices=[0.0001, 0.0003, 0.001])
    args = parser.parse_args()
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '1'
    output = Path('results/final') / f'lr_{args.lr}'
    for condition in ('F-C', 'F-N', 'V-C', 'V-N'):
        for seed in (42, 123):
            run = output / f'{condition}_seed{seed}'
            if (run / 'final_model.zip').is_file():
                print(f'Skipping completed model: {run}', flush=True)
                continue
            cmd = [sys.executable, '-m', 'scripts.train', '--condition', condition,
                   '--seed', str(seed), '--timesteps', '1000000', '--lr', str(args.lr),
                   '--n-envs', '8', '--device', 'cpu', '--checkpoint-freq', '250000',
                   '--output-dir', str(output)]
            checkpoints = []
            for path in (run / 'checkpoints').glob('ppo_*_steps.zip'):
                match = re.fullmatch(r'ppo_(\d+)_steps.zip', path.name)
                if match and int(match.group(1)) < 1000000:
                    checkpoints.append((int(match.group(1)), path))
            if checkpoints:
                cmd.extend(['--resume', str(max(checkpoints)[1])])
            print(f'Running {condition}, seed={seed}, lr={args.lr}', flush=True)
            subprocess.run(cmd, env=env, check=True)
    print('All final training runs finished.', flush=True)


if __name__ == '__main__':
    main()
