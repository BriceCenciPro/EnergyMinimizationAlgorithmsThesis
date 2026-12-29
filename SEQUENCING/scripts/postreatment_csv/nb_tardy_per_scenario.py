"""Plot evolution of late totes percentage per scenario.

Usage:
    python nb_tardy_per_scenario.py --csv results/main_due_dates.csv --outdir results/plots

Generates two plots:
 - late_vs_relaxation.png : Late totes (%) vs Relaxation
 - late_vs_mean_augmentation.png : Late totes (%) vs Mean augmentation per tote (s)
"""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set(style="whitegrid")
except Exception:
    sns = None


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names
    df.columns = [c.strip() for c in df.columns]
    # ensure expected columns exist
    expected = ["Instance", "Method", "Late totes (%)", "Relaxation", "Mean augmentation per tote (s)"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    # convert numeric columns
    df["Late totes (%)"] = pd.to_numeric(df["Late totes (%)"], errors="coerce")
    df["Relaxation"] = pd.to_numeric(df["Relaxation"], errors="coerce")
    df["Mean augmentation per tote (s)"] = pd.to_numeric(df["Mean augmentation per tote (s)"], errors="coerce")
    return df


def plot_late_vs_relaxation(df: pd.DataFrame, outpath: Path):
    plt.figure(figsize=(8, 5))
    if sns is not None:
        ax = sns.lineplot(
            data=df,
            x="Relaxation",
            y="Late totes (%)",
            hue="Method",
            estimator="mean",
            marker="o",
        )
        ax.set_title("Late totes (%) vs Relaxation")
    else:
        # fallback: simple matplotlib plot grouped by Method
        methods = df["Method"].unique()
        for m in methods:
            sub = df[df["Method"] == m].groupby("Relaxation")["Late totes (%)"].mean().reset_index()
            plt.plot(sub["Relaxation"], sub["Late totes (%)"], marker="o", label=m)
        plt.legend()
        plt.xlabel("Relaxation")
        plt.ylabel("Late totes (%)")
        plt.title("Late totes (%) vs Relaxation")
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_late_vs_mean_aug(df: pd.DataFrame, outpath: Path):
    plt.figure(figsize=(8, 5))
    if sns is not None:
        # scatter points + mean trend per Method
        ax = sns.scatterplot(
            data=df,
            x="Mean augmentation per tote (s)",
            y="Late totes (%)",
            hue="Method",
            alpha=0.7,
        )
        # overlay mean line per method
        methods = df["Method"].unique()
        for m in methods:
            sub = df[df["Method"] == m].copy()
            sub = sub.sort_values("Mean augmentation per tote (s)")
            mean_by_x = sub.groupby("Mean augmentation per tote (s)")["Late totes (%)"].mean().reset_index()
            sns.lineplot(data=mean_by_x, x="Mean augmentation per tote (s)", y="Late totes (%)", label=None, legend=False)
        ax.set_title("Late totes (%) vs Mean augmentation per tote (s)")
    else:
        methods = df["Method"].unique()
        for m in methods:
            sub = df[df["Method"] == m]
            plt.scatter(sub["Mean augmentation per tote (s)"], sub["Late totes (%)"], label=m, alpha=0.7)
            # mean trend
            mean_by_x = sub.groupby("Mean augmentation per tote (s)")["Late totes (%)"].mean().reset_index()
            plt.plot(mean_by_x["Mean augmentation per tote (s)"], mean_by_x["Late totes (%)"], alpha=0.8)
        plt.legend()
        plt.xlabel("Mean augmentation per tote (s)")
        plt.ylabel("Late totes (%)")
        plt.title("Late totes (%) vs Mean augmentation per tote (s)")
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("results/main_due_dates.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    df = load_csv(args.csv)

    out_rel = args.outdir / "late_vs_relaxation.png"
    out_aug = args.outdir / "late_vs_mean_augmentation.png"

    plot_late_vs_relaxation(df, out_rel)
    plot_late_vs_mean_aug(df, out_aug)

    print(f"Saved: {out_rel}")
    print(f"Saved: {out_aug}")


if __name__ == "__main__":
    main()
