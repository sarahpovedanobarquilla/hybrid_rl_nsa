import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


LOGS_DIR = "logs"
OUTPUT_DIR = "figures"

DIST_VALUES = [0.15, 0.25, 0.35]
DET_VALUES = [16, 32, 64]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def exp_name(dist: float, det: int) -> str:
    dist_str = str(dist).replace(".", "")
    return f"heatmap_dist{dist_str}_det{det}"


def list_csv_files(folder: str) -> List[str]:
    return sorted(
        [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".csv")
        ]
    )


def load_runs(folder: str) -> List[pd.DataFrame]:
    files = list_csv_files(folder)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")

    runs = []
    for path in files:
        df = pd.read_csv(path)

        if "success" not in df.columns or df["success"].isna().all():
            df["success"] = (df["episode_return"] > 0).astype(int)

        for col in ["episode", "episode_return", "success"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["episode", "episode_return"])
        df["episode"] = df["episode"].astype(int)
        df["success"] = df["success"].fillna(0).astype(float)

        runs.append(df)

    return runs


def final_convergence_score(df: pd.DataFrame) -> float:
    n = len(df)
    tail_n = max(1, int(np.ceil(0.10 * n)))
    return float(df["episode_return"].tail(tail_n).mean())


def final_success_score(df: pd.DataFrame) -> float:
    n = len(df)
    tail_n = max(1, int(np.ceil(0.10 * n)))
    return float(df["success"].tail(tail_n).mean())


def main():
    ensure_dir(OUTPUT_DIR)

    rows = []

    for dist in DIST_VALUES:
        for det in DET_VALUES:
            name = exp_name(dist, det)
            folder = os.path.join(LOGS_DIR, name)
            runs = load_runs(folder)

            conv_scores = [final_convergence_score(df) for df in runs]
            succ_scores = [final_success_score(df) for df in runs]

            rows.append({
                "experiment": name,
                "distance_threshold": dist,
                "max_detectors": det,
                "mean_convergence_return": float(np.mean(conv_scores)),
                "std_convergence_return": float(np.std(conv_scores, ddof=1)),
                "mean_convergence_success": float(np.mean(succ_scores)),
                "std_convergence_success": float(np.std(succ_scores, ddof=1)),
            })

    results_df = pd.DataFrame(rows)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "heatmap_summary.csv"), index=False)

    pivot_df = results_df.pivot(
        index="distance_threshold",
        columns="max_detectors",
        values="mean_convergence_return",
    )
    pivot_df.to_csv(os.path.join(OUTPUT_DIR, "heatmap_matrix.csv"))

    plt.figure(figsize=(7, 5))
    plt.imshow(pivot_df.values, aspect="auto")
    plt.colorbar(label="Mean Convergence Return")
    plt.xticks(range(len(pivot_df.columns)), pivot_df.columns)
    plt.yticks(range(len(pivot_df.index)), pivot_df.index)
    plt.xlabel("Max Detectors")
    plt.ylabel("Distance Threshold")
    plt.title("Sensitivity Heatmap: Convergence Return")

    for i in range(pivot_df.shape[0]):
        for j in range(pivot_df.shape[1]):
            value = pivot_df.values[i, j]
            plt.text(j, i, f"{value:.3f}", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "heatmap_convergence.png"), dpi=220)
    plt.close()

    best_idx = results_df["mean_convergence_return"].idxmax()
    best_row = results_df.loc[[best_idx]]
    best_row.to_csv(os.path.join(OUTPUT_DIR, "heatmap_best_config.csv"), index=False)

    print("Heatmap analysis completed.")
    print("Saved:")
    print("- figures/heatmap_summary.csv")
    print("- figures/heatmap_matrix.csv")
    print("- figures/heatmap_convergence.png")
    print("- figures/heatmap_best_config.csv")
    print("\nBest heatmap config:")
    print(best_row.to_string(index=False))


if __name__ == "__main__":
    main()