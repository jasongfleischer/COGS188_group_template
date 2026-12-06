"""Train one experimental condition across multiple seeds."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True,
                        choices=["F-C", "F-N", "V-C", "V-N"])
    parser.add_argument("--lr", required=True, type=float,
                        choices=[0.0001, 0.0003, 0.001])
    parser.add_argument("--timesteps", type=int, default=2000000)
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42, 123, 456])
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    output = Path("results/final") / f"lr_{args.lr}"

    for seed in args.seeds:
        run_dir = output / f"{args.condition}_seed{seed}"

        if (run_dir / "final_model.zip").exists():
            print(f"Skipping completed model: {run_dir}", flush=True)
            continue

        cmd = [
            sys.executable, "-u", "-m", "scripts.train",
            "--condition", args.condition,
            "--seed", str(seed),
            "--timesteps", str(args.timesteps),
            "--lr", str(args.lr),
            "--n-envs", "8",
            "--device", "cpu",
            "--checkpoint-freq", "250000",
            "--output-dir", str(output),
        ]

        checkpoints = []
        for path in (run_dir / "checkpoints").glob("ppo_*_steps.zip"):
            match = re.fullmatch(r"ppo_(\d+)_steps.zip", path.name)
            if match and int(match.group(1)) < args.timesteps:
                checkpoints.append((int(match.group(1)), path))

        if checkpoints:
            latest = max(checkpoints)[1]
            cmd.extend(["--resume", str(latest)])

        print(f"Starting {args.condition}, seed {seed}", flush=True)
        subprocess.run(cmd, check=True)

    print(f"Completed condition {args.condition}", flush=True)

if __name__ == "__main__":
    main()
