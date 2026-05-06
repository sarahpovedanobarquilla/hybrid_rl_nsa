import subprocess
import sys


HEATMAP_CONFIGS = [
    "configs/heatmap/hm_dist015_det16.yaml",
    "configs/heatmap/hm_dist015_det32.yaml",
    "configs/heatmap/hm_dist015_det64.yaml",
    "configs/heatmap/hm_dist025_det16.yaml",
    "configs/heatmap/hm_dist025_det32.yaml",
    "configs/heatmap/hm_dist025_det64.yaml",
    "configs/heatmap/hm_dist035_det16.yaml",
    "configs/heatmap/hm_dist035_det32.yaml",
    "configs/heatmap/hm_dist035_det64.yaml",
]


def run_command(cmd):
    print(f"\nRunning: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}")


def main():
    python_exec = sys.executable

    for config_path in HEATMAP_CONFIGS:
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

    print("\nAll heatmap experiments finished successfully.")


if __name__ == "__main__":
    main()