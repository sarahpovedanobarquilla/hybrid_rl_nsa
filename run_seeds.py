import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Ruta al YAML")
    parser.add_argument("--start_seed", type=int, default=0, help="Semilla inicial")
    parser.add_argument("--num_seeds", type=int, default=5, help="Número de semillas")
    args = parser.parse_args()

    for seed in range(args.start_seed, args.start_seed + args.num_seeds):
        cmd = [sys.executable, "train.py", "--config", args.config, "--seed", str(seed)]
        print(f"Running seed {seed}: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"Seed {seed} failed with code {result.returncode}")
            break


if __name__ == "__main__":
    main()