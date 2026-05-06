import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


LOGS_DIR = "logs"
OUTPUT_DIR = "figures"


SWEEP_GROUPS = {
    "lr": [
        "sweep_lr_0p0001",
        "sweep_lr_0p0005",
        "sweep_lr_0p001",
    ],
    "distance_threshold": [
        "sweep_dist_0p15",
        "sweep_dist_0p25",
        "sweep_dist_0p35",
    ],
    "max_detectors": [
        "sweep_det_16",
        "sweep_det_32",
        "sweep_det_64",
    ],
}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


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

        numeric_cols = ["episode", "episode_return", "success"]
        for col in numeric_cols:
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


def sample_efficiency(df: pd.DataFrame, target_return: float) -> float:
    reached = df[df["episode_return"] >= target_return]
    if len(reached) == 0:
        return float("inf")
    return float(reached["episode"].iloc[0])


def moving_std(series: pd.Series, window: int = 20) -> float:
    roll_std = series.rolling(window=window, min_periods=1).std()
    return float(roll_std.fillna(0.0).mean())


def summarise_experiment(exp_name: str, target_return: float) -> Tuple[pd.DataFrame, Dict[str, float]]:
    folder = os.path.join(LOGS_DIR, exp_name)
    runs = load_runs(folder)

    rows = []
    for i, df in enumerate(runs):
        rows.append({
            "experiment": exp_name,
            "seed_idx": i,
            "convergence_return": final_convergence_score(df),
            "convergence_success": final_success_score(df),
            "sample_efficiency_episode": sample_efficiency(df, target_return),
            "training_stability": moving_std(df["episode_return"], window=20),
        })

    per_seed_df = pd.DataFrame(rows)

    summary = {
        "experiment": exp_name,
        "mean_convergence_return": float(per_seed_df["convergence_return"].mean()),
        "std_convergence_return": float(per_seed_df["convergence_return"].std(ddof=1)),
        "mean_convergence_success": float(per_seed_df["convergence_success"].mean()),
        "std_convergence_success": float(per_seed_df["convergence_success"].std(ddof=1)),
        "mean_sample_efficiency_episode": float(
            per_seed_df["sample_efficiency_episode"].replace(np.inf, np.nan).mean()
        ),
        "std_sample_efficiency_episode": float(
            per_seed_df["sample_efficiency_episode"].replace(np.inf, np.nan).std(ddof=1)
        ),
        "mean_training_stability": float(per_seed_df["training_stability"].mean()),
        "std_training_stability": float(per_seed_df["training_stability"].std(ddof=1)),
    }

    return per_seed_df, summary


def compute_global_target_return() -> float:
    all_max_returns = []

    for group in SWEEP_GROUPS.values():
        for exp_name in group:
            folder = os.path.join(LOGS_DIR, exp_name)
            runs = load_runs(folder)
            for df in runs:
                all_max_returns.append(float(df["episode_return"].max()))

    return 0.8 * max(all_max_returns)


def best_by_group(summary_df: pd.DataFrame, group_names: List[str]) -> pd.DataFrame:
    sub = summary_df[summary_df["experiment"].isin(group_names)].copy()
    sub = sub.sort_values(
        by=["mean_convergence_return", "mean_convergence_success"],
        ascending=[False, False],
    )
    return sub


def main():
    ensure_dir(OUTPUT_DIR)

    target_return = compute_global_target_return()

    all_per_seed = []
    all_summary = []

    for group_name, experiments in SWEEP_GROUPS.items():
        for exp_name in experiments:
            per_seed_df, summary = summarise_experiment(exp_name, target_return)
            per_seed_df["sweep_group"] = group_name
            summary["sweep_group"] = group_name

            all_per_seed.append(per_seed_df)
            all_summary.append(summary)

    per_seed_all_df = pd.concat(all_per_seed, ignore_index=True)
    summary_df = pd.DataFrame(all_summary)

    per_seed_all_df.to_csv(os.path.join(OUTPUT_DIR, "sweeps_metrics_per_seed.csv"), index=False)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "sweeps_summary.csv"), index=False)

    best_lr = best_by_group(summary_df, SWEEP_GROUPS["lr"])
    best_dist = best_by_group(summary_df, SWEEP_GROUPS["distance_threshold"])
    best_det = best_by_group(summary_df, SWEEP_GROUPS["max_detectors"])

    best_configs_df = pd.concat([
        best_lr.head(1),
        best_dist.head(1),
        best_det.head(1),
    ], ignore_index=True)

    best_configs_df.to_csv(os.path.join(OUTPUT_DIR, "best_sweep_configs.csv"), index=False)

    print("Sweep analysis completed.")
    print(f"Target return for sample efficiency: {target_return:.4f}")
    print("\nBest LR config:")
    print(best_lr.head(1).to_string(index=False))
    print("\nBest distance_threshold config:")
    print(best_dist.head(1).to_string(index=False))
    print("\nBest max_detectors config:")
    print(best_det.head(1).to_string(index=False))
    print("\nSaved:")
    print("- figures/sweeps_metrics_per_seed.csv")
    print("- figures/sweeps_summary.csv")
    print("- figures/best_sweep_configs.csv")


if __name__ == "__main__":
    main()