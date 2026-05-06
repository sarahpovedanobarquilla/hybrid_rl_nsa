import os
import pandas as pd
import matplotlib.pyplot as plt


SUMMARY_PATH = "figures/sweeps_summary.csv"
BEST_PATH = "figures/best_sweep_configs.csv"
OUTPUT_DIR = "figures"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_bar(df: pd.DataFrame, group_name: str, x_col: str, y_col: str, title: str, filename: str) -> None:
    sub = df[df["sweep_group"] == group_name].copy()

    plt.figure(figsize=(8, 5))
    plt.bar(sub[x_col], sub[y_col])
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=220)
    plt.close()


def main():
    ensure_dir(OUTPUT_DIR)

    df = pd.read_csv(SUMMARY_PATH)
    best_df = pd.read_csv(BEST_PATH)

    plot_bar(
        df,
        group_name="lr",
        x_col="experiment",
        y_col="mean_convergence_return",
        title="Sweep: Learning Rate vs Convergence Return",
        filename="sweep_lr_convergence.png",
    )

    plot_bar(
        df,
        group_name="distance_threshold",
        x_col="experiment",
        y_col="mean_convergence_return",
        title="Sweep: Distance Threshold vs Convergence Return",
        filename="sweep_distance_convergence.png",
    )

    plot_bar(
        df,
        group_name="max_detectors",
        x_col="experiment",
        y_col="mean_convergence_return",
        title="Sweep: Max Detectors vs Convergence Return",
        filename="sweep_detectors_convergence.png",
    )

    plot_bar(
        df,
        group_name="lr",
        x_col="experiment",
        y_col="mean_sample_efficiency_episode",
        title="Sweep: Learning Rate vs Sample Efficiency",
        filename="sweep_lr_efficiency.png",
    )

    plot_bar(
        df,
        group_name="distance_threshold",
        x_col="experiment",
        y_col="mean_sample_efficiency_episode",
        title="Sweep: Distance Threshold vs Sample Efficiency",
        filename="sweep_distance_efficiency.png",
    )

    plot_bar(
        df,
        group_name="max_detectors",
        x_col="experiment",
        y_col="mean_sample_efficiency_episode",
        title="Sweep: Max Detectors vs Sample Efficiency",
        filename="sweep_detectors_efficiency.png",
    )

    best_df.to_csv(os.path.join(OUTPUT_DIR, "best_sweep_configs_pretty.csv"), index=False)

    print("Sweep plots generated successfully.")
    print("Saved:")
    print("- figures/sweep_lr_convergence.png")
    print("- figures/sweep_distance_convergence.png")
    print("- figures/sweep_detectors_convergence.png")
    print("- figures/sweep_lr_efficiency.png")
    print("- figures/sweep_distance_efficiency.png")
    print("- figures/sweep_detectors_efficiency.png")
    print("- figures/best_sweep_configs_pretty.csv")


if __name__ == "__main__":
    main()