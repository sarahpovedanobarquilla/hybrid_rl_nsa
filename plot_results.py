import subprocess
import sys


def run_step(cmd, step_name: str) -> None:
    print(f"\n=== {step_name} ===")
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"{step_name} failed with code {result.returncode}")


def main():
    python_exec = sys.executable

    # 1) Figuras principales baseline vs híbrido
    run_step(
        [python_exec, "plot_main_results.py"],
        "Generating main comparison figures"
    )

    # 2) Métricas principales
    run_step(
        [python_exec, "analyze_results.py"],
        "Analyzing main experiment results"
    )

    # 3) Análisis de sweeps
    run_step(
        [python_exec, "analyze_sweeps.py"],
        "Analyzing sweep experiments"
    )

    # 4) Figuras de sweeps
    run_step(
        [python_exec, "plot_sweeps.py"],
        "Generating sweep figures"
    )

    # 5) Análisis del heatmap
    run_step(
        [python_exec, "analyze_heatmap.py"],
        "Analyzing heatmap experiments"
    )

    print("\nAll figures and summary tables were regenerated successfully.")
    print("Check the 'figures/' directory.")


if __name__ == "__main__":
    main()