import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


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
    """
    Retorno medio sobre el 10% final de episodios.
    """
    n = len(df)
    tail_n = max(1, int(np.ceil(0.10 * n)))
    return float(df["episode_return"].tail(tail_n).mean())


def final_success_score(df: pd.DataFrame) -> float:
    """
    Éxito medio sobre el 10% final.
    """
    n = len(df)
    tail_n = max(1, int(np.ceil(0.10 * n)))
    return float(df["success"].tail(tail_n).mean())


def sample_efficiency(df: pd.DataFrame, target_return: float) -> float:
    """
    Primer episodio en el que se alcanza o supera el retorno objetivo.
    Si no se alcanza, devolvemos inf.
    """
    reached = df[df["episode_return"] >= target_return]
    if len(reached) == 0:
        return float("inf")
    return float(reached["episode"].iloc[0])


def moving_std(series: pd.Series, window: int = 20) -> float:
    """
    Estabilidad: media de la desviación estándar móvil.
    """
    roll_std = series.rolling(window=window, min_periods=1).std()
    return float(roll_std.fillna(0.0).mean())


def summarise_group(runs: List[pd.DataFrame], target_return: float) -> Tuple[pd.DataFrame, dict]:
    rows = []

    for i, df in enumerate(runs):
        conv = final_convergence_score(df)
        succ = final_success_score(df)
        eff = sample_efficiency(df, target_return)
        stab = moving_std(df["episode_return"], window=20)

        rows.append({
            "seed_idx": i,
            "convergence_return": conv,
            "convergence_success": succ,
            "sample_efficiency_episode": eff,
            "training_stability": stab,
        })

    summary_df = pd.DataFrame(rows)

    stats = {
        "mean_convergence_return": float(summary_df["convergence_return"].mean()),
        "std_convergence_return": float(summary_df["convergence_return"].std(ddof=1)),
        "mean_convergence_success": float(summary_df["convergence_success"].mean()),
        "std_convergence_success": float(summary_df["convergence_success"].std(ddof=1)),
        "mean_sample_efficiency_episode": float(summary_df["sample_efficiency_episode"].replace(np.inf, np.nan).mean()),
        "std_sample_efficiency_episode": float(summary_df["sample_efficiency_episode"].replace(np.inf, np.nan).std(ddof=1)),
        "mean_training_stability": float(summary_df["training_stability"].mean()),
        "std_training_stability": float(summary_df["training_stability"].std(ddof=1)),
    }

    return summary_df, stats


def main():
    ensure_dir(OUTPUT_DIR)

    baseline_runs = load_runs(BASELINE_DIR)
    hybrid_runs = load_runs(HYBRID_DIR)

    # objetivo para eficiencia muestral:
    # 80% del mejor retorno máximo observado entre todos los runs
    all_max_returns = []
    for df in baseline_runs + hybrid_runs:
        all_max_returns.append(float(df["episode_return"].max()))
    target_return = 0.8 * max(all_max_returns)

    baseline_summary, baseline_stats = summarise_group(baseline_runs, target_return)
    hybrid_summary, hybrid_stats = summarise_group(hybrid_runs, target_return)

    # mejora relativa en convergencia
    base_conv = baseline_summary["convergence_return"].mean()
    hyb_conv = hybrid_summary["convergence_return"].mean()
    relative_improvement = (hyb_conv - base_conv) / abs(base_conv) if base_conv != 0 else np.nan

    # Welch t-test sobre convergencia final
    t_stat, p_value = ttest_ind(
        hybrid_summary["convergence_return"],
        baseline_summary["convergence_return"],
        equal_var=False,
    )

    # Guardamos tablas por semilla
    baseline_summary.to_csv(os.path.join(OUTPUT_DIR, "baseline_metrics_per_seed.csv"), index=False)
    hybrid_summary.to_csv(os.path.join(OUTPUT_DIR, "hybrid_metrics_per_seed.csv"), index=False)

    # Guardamos resumen global
    summary_rows = [
        {
            "model": "baseline_dqn",
            **baseline_stats,
        },
        {
            "model": "hybrid_dqn_nsa",
            **hybrid_stats,
        },
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "metrics_summary.csv"), index=False)

    comparison_df = pd.DataFrame([
        {
            "target_return_for_sample_efficiency": target_return,
            "baseline_mean_convergence_return": base_conv,
            "hybrid_mean_convergence_return": hyb_conv,
            "relative_improvement_convergence": relative_improvement,
            "welch_t_statistic": t_stat,
            "welch_p_value": p_value,
        }
    ])
    comparison_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    print("Analysis completed.")
    print(f"Target return for sample efficiency: {target_return:.4f}")
    print(f"Baseline convergence return: {base_conv:.4f}")
    print(f"Hybrid convergence return: {hyb_conv:.4f}")
    print(f"Relative improvement: {relative_improvement:.4f}")
    print(f"Welch t-test p-value: {p_value:.6f}")
    print("Saved:")
    print("- figures/baseline_metrics_per_seed.csv")
    print("- figures/hybrid_metrics_per_seed.csv")
    print("- figures/metrics_summary.csv")
    print("- figures/model_comparison.csv")


if __name__ == "__main__":
    main()