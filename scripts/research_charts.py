"""Render publication figures from experiment outputs at 220 dpi."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save(fig, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def part1_charts(out):
    metrics = pd.read_csv(out / "metrics.csv")
    groups = pd.read_csv(out / "bootstrap.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for index, (name, rows) in enumerate(groups.loc[groups.metric == "ap"].groupby("experiment")):
        for offset, role, color in [(-.18, "baseline", "#6b7b8f"), (.18, "winner", "#087e78")]:
            item = rows.loc[rows.role == role].iloc[0]
            ax.bar(index + offset, item.estimate, .32, color=color, label=role if index == 0 else None)
            ax.vlines(index + offset, item.low, item.high, color="#17253b", linewidth=2)
        ax.text(index, .02, name, ha="center", color="white",
                bbox=dict(facecolor="#17253b", edgecolor="none", pad=3))
    ax.set(ylim=(0, 1.03), xticks=[], ylabel="Test Average Precision")
    ax.legend()
    save(fig, out / "charts", "ap_bootstrap")

    fig, ax = plt.subplots(figsize=(8, 5))
    curve = pd.read_csv(out / "pr_curve.csv")
    for name, rows in curve.groupby("model"):
        ax.plot(rows.recall, rows.precision, label=name, linewidth=1)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(fontsize=7, ncols=2)
    save(fig, out / "charts", "pooled_precision_recall")

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, rows in metrics.groupby("experiment"):
        ax.scatter(rows.train_seconds, rows.pr_auc_ap, label=name, alpha=.8)
    ax.set(xscale="log", xlabel="Training time (seconds)", ylabel="Test Average Precision")
    ax.legend()
    save(fig, out / "charts", "runtime_vs_ap")

    history = pd.read_csv(out / "optuna_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, (source, rows) in zip(axes, history.groupby("experiment")):
        for name, series in rows.loc[rows.state == "COMPLETE"].groupby("model"):
            ax.plot(series.trial, series.ap, marker="o", label=name.replace("_tuned", ""))
        ax.set(title=source, xlabel="Trial")
    axes[0].set_ylabel("Mean inner CV AP")
    axes[-1].legend(fontsize=7)
    save(fig, out / "charts", "optuna_history")

    path = out / "importance.csv"
    if path.stat().st_size > 2:
        importance = pd.read_csv(path)
        groups = list(importance.groupby("experiment"))
        fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), squeeze=False)
        for ax, (source, rows) in zip(axes[0], groups):
            rows = rows.sort_values("importance")
            ax.barh(rows.parameter, rows.importance, color="#087e78")
            ax.set(title=f"{source} / {rows.model.iloc[0]}", xlabel="Optuna importance")
        save(fig, out / "charts", "optuna_importance")


def part4_charts(out):
    curves = pd.read_csv(out / "reliability.csv")
    for (source, role), rows in curves.groupby(["experiment", "role"]):
        splits = list(rows.groupby("split"))
        fig, axes = plt.subplots(1, len(splits), figsize=(4.3 * len(splits), 4), squeeze=False)
        for ax, (target, panel) in zip(axes[0], splits):
            ax.plot([0, 1], [0, 1], "--", color="#6b7b8f", linewidth=1)
            for name, series in panel.groupby("calibration"):
                series = series.sort_values("score")
                ax.plot(series.score, series.observed, marker="o", markersize=3, label=name)
            ax.set(xlim=(0, 1), ylim=(0, 1), title=target,
                   xlabel="Mean predicted probability", ylabel="Observed phishing frequency")
            ax.legend(fontsize=8)
        suffix = "" if role == "winner" else "_hgb_baseline"
        save(fig, out / "charts", f"reliability_{source}{suffix}")

    risk = pd.read_csv(out / "risk_coverage.csv")
    risk = risk.loc[(risk.role == "winner") & (risk.calibration == "platt")]
    scopes = list(risk.loc[risk.split.isin(["test", "external"])].groupby(["experiment", "split"]))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False)
    for ax, ((source, target), panel) in zip(axes.flat, scopes):
        for name, series in panel.groupby("policy"):
            series = series.dropna(subset="risk").sort_values("coverage")
            ax.plot(series.coverage, series.risk, marker="o", markersize=2, label=name)
        ax.set(title=f"{source} / {target}", xlabel="Fraction decided", ylabel="Error on decided URLs",
               xlim=(0, 1.03), ylim=(0, 1.03))
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(scopes):]:
        ax.set_visible(False)
    save(fig, out / "charts", "risk_coverage")
