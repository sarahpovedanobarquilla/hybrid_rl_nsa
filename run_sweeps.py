import subprocess
import sys


SWEEP_CONFIGS = [
    "configs/sweeps/lr_0p0001.yaml",
    "configs/sweeps/lr_0p0005.yaml",
    "configs/sweeps/lr_0p001.yaml",
    "configs/sweeps/dist_0p15.yaml",
    "configs/sweeps/dist_0p25.yaml",
    "configs/sweeps/dist_0p35.yaml",
    "configs/sweeps/det_16.yaml",
    "configs/sweeps/det_32.yaml",
    "configs/sweeps/det_64.yaml",
]


def run_command(cmd):
    print(f"\nRunning: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}")


def main():
    python_exec = sys.executable

    for config_path in SWEEP_CONFIGS:
        run_command([
            python_exec,
            "run_seeds.py",
            "--config",
            config_path,
            "--start_seed",
            "0",
            "--num_seeds",
            "5",
        ])

    print("\nAll sweeps finished successfully.")


if __name__ == "__main__":
    main()