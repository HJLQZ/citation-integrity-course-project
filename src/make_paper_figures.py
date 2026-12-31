"""Build the figures used by the course paper from the saved evaluation JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def configure_chinese_font() -> None:
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            prop = font_manager.FontProperties(fname=str(path))
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.size"] = 10


def pipeline_figure(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 3.25))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.25)
    ax.axis("off")
    boxes = [
        (0.15, 1.22, 1.55, 0.92, "引用完整句\n+ 指定被引论文", "#EAF2F8"),
        (2.07, 1.22, 1.55, 0.92, "BM25\nTop-60 句候选", "#EAF2F8"),
        (4.00, 1.22, 1.55, 0.92, "可选 MonoT5\n重排同一候选池", "#E9F7EF"),
        (5.93, 1.22, 1.55, 0.92, "按排序截取\nTop-5 / 10 / 20", "#E9F7EF"),
        (7.86, 1.22, 1.55, 0.92, "固定 MultiVerS\n三分类检查点", "#FDF2E9"),
        (9.62, 1.22, 1.03, 0.92, "三类\n预测", "#F4ECF7"),
    ]
    for x, y, w, h, label, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#3A506B", linewidth=1.2,
                             joinstyle="round", zorder=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.2,
                color="#17202A", zorder=3)
    for left, right in [(1.70, 2.07), (3.62, 4.00), (5.55, 5.93), (7.48, 7.86), (9.41, 9.62)]:
        ax.annotate("", xy=(right, 1.68), xytext=(left, 1.68),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "#566573"}, zorder=4)
    ax.text(4.77, 2.65, "六种推理输入条件共享同一检查点", ha="center", va="center",
            fontsize=10, color="#34495E", weight="bold")
    ax.plot([2.4, 9.18], [2.37, 2.37], color="#8A9AA9", lw=1.0, ls="--")
    ax.text(5.8, 0.48, "检索与分类均在指定被引论文内部完成。标签只在推理后用于评分。",
            ha="center", va="center", fontsize=9, color="#34495E")
    ax.text(5.8, 0.12, "固定检查点下的证据输入敏感性分析，不代表为各个 k 重新训练分类器",
            ha="center", va="center", fontsize=8.7, color="#7B241C")
    fig.tight_layout(pad=0.35)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def classification_figure(summary: dict, output: Path) -> None:
    ks = [5, 10, 20]
    names = [("BM25", "BM25"), ("BM25 + MonoT5", "BM25+MonoT5")]
    colors = ["#3366A6", "#C45A3A"]
    metrics = ["micro_f1", "macro_f1"]
    titles = ["Micro-F1（单标签下等于准确率）", "Macro-F1（类别等权平均）"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.05), sharex=True)
    for ax, metric, title in zip(axes, metrics, titles):
        for (legend, key), color in zip(names, colors):
            values = [summary["classification"][f"{key}@{k}"][metric] for k in ks]
            ax.plot(ks, values, marker="o", linewidth=2.2, markersize=6,
                    color=color, label=legend)
            for k, value in zip(ks, values):
                offset = 12 if key == "BM25" else -14
                ax.annotate(f"{value:.3f}", (k, value), textcoords="offset points",
                            xytext=(0, offset), ha="center", color=color, fontsize=8)
        baseline = summary["classification"]["MAJORITY_TRAIN"][metric]
        ax.axhline(baseline, color="#606060", linestyle="--", linewidth=1.4,
                   label=f"训练集多数类基线 {baseline:.3f}")
        ax.set_title(title, fontsize=10, pad=12)
        ax.set_xlabel("分类器输入证据句数 k")
        ax.set_ylabel("分数")
        ax.set_xticks(ks)
        ax.set_ylim(0.20 if metric == "macro_f1" else 0.50, 0.70 if metric == "macro_f1" else 0.67)
        ax.grid(axis="y", color="#D5D8DC", linewidth=0.7, alpha=0.8)
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("固定公开检查点的分类输入敏感性", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def retrieval_figure(summary: dict, output: Path) -> None:
    ks = [1, 5, 10, 20, 60]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    styles = [("BM25", "macro_recall_at_", "#2D6A9F", "-", "BM25 宏平均"),
              ("BM25+MonoT5", "macro_recall_at_", "#C45A3A", "-", "重排后宏平均"),
              ("BM25", "micro_recall_at_", "#2D6A9F", "--", "BM25 微平均"),
              ("BM25+MonoT5", "micro_recall_at_", "#C45A3A", "--", "重排后微平均")]
    for method, prefix, color, linestyle, label in styles:
        values = [summary["retrieval"]["methods"][method][prefix + str(k)] for k in ks]
        ax.plot(ks, values, marker="o", linewidth=2.0, markersize=4.5,
                color=color, linestyle=linestyle, label=label)
    ax.set_xticks(ks)
    ax.set_xlabel("证据截断位置 k（BM25 候选上限为 60）")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 0.82)
    ax.grid(color="#D5D8DC", linewidth=0.7, alpha=0.8)
    ax.legend(frameon=False, ncol=2, fontsize=8.5, loc="lower right")
    ax.set_title("检索 Recall 随证据深度的变化", fontsize=12, weight="bold")
    ax.text(0.01, -0.20, "分母为 487 个有可定位金标准证据的查询，micro 分母为 1,215 条句定位。",
            transform=ax.transAxes, fontsize=8.5, color="#4D5656")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def per_class_figure(summary: dict, output: Path) -> None:
    classes = ["ACCURATE", "NOT_ACCURATE", "IRRELEVANT"]
    labels = ["ACCURATE", "NOT_ACCURATE", "IRRELEVANT"]
    conditions = [("BM25@20", "BM25 Top-20", "#3366A6"),
                  ("BM25+MonoT5@20", "BM25 + MonoT5 Top-20", "#C45A3A"),
                  ("MAJORITY_TRAIN", "多数类基线", "#909497")]
    x = np.arange(len(classes))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.4, 4.25))
    for i, (condition, legend, color) in enumerate(conditions):
        values = [summary["classification"][condition]["per_class"][c]["f1"] for c in classes]
        bars = ax.bar(x + (i - 1) * width, values, width=width, label=legend,
                      color=color, edgecolor="white", linewidth=0.6)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 0.88)
    ax.set_title("Top-20 设置的逐类 F1", fontsize=12, weight="bold")
    ax.grid(axis="y", color="#D5D8DC", linewidth=0.7, alpha=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("results/evaluation_test/evaluation_summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    configure_chinese_font()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_figure(args.output_dir / "figure1_pipeline.png")
    classification_figure(summary, args.output_dir / "figure2_classification.png")
    retrieval_figure(summary, args.output_dir / "figure3_retrieval.png")
    per_class_figure(summary, args.output_dir / "figure4_per_class_f1.png")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "figures": 4}, ensure_ascii=False))


if __name__ == "__main__":
    main()
