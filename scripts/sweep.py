import os
import subprocess
import sys

LEARNING_RATES = [0.0001, 0.0003, 0.001]
SEED = 42
TIMESTEPS = 500_000
N_ENVS = 8


def main():
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    for i, lr in enumerate(LEARNING_RATES, start=1):
        print(f"\nExperiment {i}/3: learning rate = {lr}", flush=True)

        command = [
            sys.executable, "-m", "scripts.train",
            "--condition", "V-C",
            "--seed", str(SEED),
            "--timesteps", str(TIMESTEPS),
            "--lr", str(lr),
            "--n-envs", str(N_ENVS),
            "--device", "cpu",
            "--checkpoint-freq", "250000",
            "--output-dir", f"results/sweep/lr_{lr}",
        ]

        subprocess.run(command, env=env, check=True)
        print(f"Completed learning rate {lr}", flush=True)

    print("\nAll learning rate experiments completed!")


if __name__ == "__main__":
    main()
