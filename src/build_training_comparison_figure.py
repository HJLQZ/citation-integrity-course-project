"""Render the Test comparison between frozen and Dev-selected classifiers."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "training_matrix_analysis" / "training_matrix_comparisons.json"
OUTPUT = ROOT / "paper" / "figures" / "figure5_training_comparison.png"


def main() -> None:
    result = json.loads(SOURCE.read_text(encoding="utf-8"))
    pairs = [item for item in result["comparisons"] if item["comparison"].startswith("frozen vs trained")]
    labels = ["BM25@5", "BM25@10", "BM25@20", "BM25+T5@5", "BM25+T5@10", "BM25+T5@20"]
    if len(pairs) != len(labels):
        raise ValueError(f"Expected six matched frozen/trained pairs, found {len(pairs)}")

    frozen = {
        "Macro-F1": [item["method_a_metrics"]["macro_f1"] for item in pairs],
        "Accuracy": [item["method_a_metrics"]["accuracy"] for item in pairs],
    }
    trained = {
        "Macro-F1": [item["method_b_metrics"]["macro_f1"] for item in pairs],
        "Accuracy": [item["method_b_metrics"]["accuracy"] for item in pairs],
    }

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#344054",
        "xtick.color": "#475467",
        "ytick.color": "#475467",
        "text.color": "#1D2939",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    colors = {"Frozen public checkpoint": "#376A9E", "Dev-selected trained model": "#D47752"}
    x = list(range(len(labels)))
    offset = 0.12

    for ax, metric, limits in zip(axes, ("Macro-F1", "Accuracy"), ((0.40, 0.54), (0.45, 0.62))):
        left, right = frozen[metric], trained[metric]
        for index, (a, b) in enumerate(zip(left, right)):
            ax.plot([index - offset, index + offset], [a, b], color="#C7D0D9", linewidth=1.5, zorder=1)
        ax.scatter([value - offset for value in x], left, s=62, color=colors["Frozen public checkpoint"],
                   label="Frozen public checkpoint", zorder=3)
        ax.scatter([value + offset for value in x], right, s=62, color=colors["Dev-selected trained model"],
                   label="Dev-selected trained model", zorder=3)
        for index, (a, b) in enumerate(zip(left, right)):
            ax.annotate(f"{a:.3f}", (index - offset, a), xytext=(0, 8), textcoords="offset points",
                        ha="center", color=colors["Frozen public checkpoint"], fontsize=8)
            ax.annotate(f"{b:.3f}", (index + offset, b), xytext=(0, -15), textcoords="offset points",
                        ha="center", color=colors["Dev-selected trained model"], fontsize=8)
        ax.set_title(metric, fontweight="bold", pad=10)
        ax.set_ylabel("Score")
        ax.set_ylim(*limits)
        ax.set_xticks(x, labels, rotation=27, ha="right")
        ax.grid(axis="y", color="#E7ECF0", linewidth=0.8)
        ax.set_axisbelow(True)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2,
               frameon=False, columnspacing=2.0, handletextpad=0.5)
    fig.suptitle("Test performance across evidence settings", y=1.16, fontsize=14, fontweight="bold")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
