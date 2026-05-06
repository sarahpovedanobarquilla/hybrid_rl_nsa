import os
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


BASELINE_DIR = "logs/baseline_dqn"
HYBRID_DIR = "logs/hybrid_dqn_nsa"
OUTPUT_DIR = "figures"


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


def load_group(folder: str) -> pd.DataFrame:
    files = list_csv_files(folder)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")

    dfs = []
    for path in files:
        df = pd.read_csv(path)
        seed_name = os.path.splitext(os.path.basename(path))[0]

        # Reconstruimos success si no existe o si está vacío
        if "success" not in df.columns or df["success"].isna().all():
            df["success"] = (df["episode_return"] > 0).astype(int)

        # Aseguramos columnas numéricas importantes
        numeric_cols = [
            "episode",
            "episode_return",
            "success",
            "episode_time_sec",
            "novelty_mean",
            "num_detectors_mean",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Quitamos filas inválidas en episode
        df = df.dropna(subset=["episode"])
        df["episode"] = df["episode"].astype(int)

        # Success limpio
        df["success"] = df["success"].fillna(0).astype(float)

        df["seed"] = seed_name
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def summarise_by_episode(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    df = df.copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")

    grouped = (
        df.groupby("episode")[metric]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std"})
    )

    grouped = grouped.dropna(subset=[f"{metric}_mean"])
    grouped[f"{metric}_std"] = grouped[f"{metric}_std"].fillna(0.0)
    return grouped


def plot_mean_std(
    baseline_df: pd.DataFrame,
    hybrid_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
) -> None:
    base_stats = summarise_by_episode(baseline_df, metric)
    hyb_stats = summarise_by_episode(hybrid_df, metric)

    plt.figure(figsize=(9, 5))

    plt.plot(
        base_stats["episode"],
        base_stats[f"{metric}_mean"],
        label="Baseline DQN",
    )
    plt.fill_between(
        base_stats["episode"],
        base_stats[f"{metric}_mean"] - base_stats[f"{metric}_std"],
        base_stats[f"{metric}_mean"] + base_stats[f"{metric}_std"],
        alpha=0.2,
    )

    plt.plot(
        hyb_stats["episode"],
        hyb_stats[f"{metric}_mean"],
        label="Hybrid DQN + NSA",
    )
    plt.fill_between(
        hyb_stats["episode"],
        hyb_stats[f"{metric}_mean"] - hyb_stats[f"{metric}_std"],
        hyb_stats[f"{metric}_mean"] + hyb_stats[f"{metric}_std"],
        alpha=0.2,
    )

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=220)
    plt.close()


def plot_hybrid_only(
    hybrid_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
) -> None:
    hyb_stats = summarise_by_episode(hybrid_df, metric)

    plt.figure(figsize=(9, 5))
    plt.plot(
        hyb_stats["episode"],
        hyb_stats[f"{metric}_mean"],
        label="Hybrid DQN + NSA",
    )
    plt.fill_between(
        hyb_stats["episode"],
        hyb_stats[f"{metric}_mean"] - hyb_stats[f"{metric}_std"],
        hyb_stats[f"{metric}_mean"] + hyb_stats[f"{metric}_std"],
        alpha=0.2,
    )

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=220)
    plt.close()


def save_summary_tables(baseline_df: pd.DataFrame, hybrid_df: pd.DataFrame) -> None:
    baseline_return = summarise_by_episode(baseline_df, "episode_return")
    hybrid_return = summarise_by_episode(hybrid_df, "episode_return")

    baseline_success = summarise_by_episode(baseline_df, "success")
    hybrid_success = summarise_by_episode(hybrid_df, "success")

    baseline_return.to_csv(os.path.join(OUTPUT_DIR, "baseline_return_summary.csv"), index=False)
    hybrid_return.to_csv(os.path.join(OUTPUT_DIR, "hybrid_return_summary.csv"), index=False)
    baseline_success.to_csv(os.path.join(OUTPUT_DIR, "baseline_success_summary.csv"), index=False)
    hybrid_success.to_csv(os.path.join(OUTPUT_DIR, "hybrid_success_summary.csv"), index=False)


def main():
    ensure_dir(OUTPUT_DIR)

    baseline_df = load_group(BASELINE_DIR)
    hybrid_df = load_group(HYBRID_DIR)

    plot_mean_std(
        baseline_df,
        hybrid_df,
        metric="episode_return",
        ylabel="Return",
        title="Learning Curve: Return per Episode",
        filename="return_comparison.png",
    )

    plot_mean_std(
        baseline_df,
        hybrid_df,
        metric="success",
        ylabel="Success Rate",
        title="Learning Curve: Success per Episode",
        filename="success_comparison.png",
    )

    plot_mean_std(
        baseline_df,
        hybrid_df,
        metric="episode_time_sec",
        ylabel="Episode Time (s)",
        title="Episode Runtime Comparison",
        filename="episode_time_comparison.png",
    )

    if "novelty_mean" in hybrid_df.columns:
        plot_hybrid_only(
            hybrid_df,
            metric="novelty_mean",
            ylabel="Novelty",
            title="NSA Internal Dynamics: Mean Novelty",
            filename="hybrid_novelty.png",
        )

    if "num_detectors_mean" in hybrid_df.columns:
        plot_hybrid_only(
            hybrid_df,
            metric="num_detectors_mean",
            ylabel="Active Detectors",
            title="NSA Internal Dynamics: Active Detectors",
            filename="hybrid_detectors.png",
        )

    save_summary_tables(baseline_df, hybrid_df)

    print("Plots and summary tables saved in 'figures/'.")


if __name__ == "__main__":
    main()