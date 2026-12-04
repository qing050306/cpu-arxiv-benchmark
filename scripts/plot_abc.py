"""Plot the three course classification comparisons from the measured CSV files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BASE = "#455d76"
NEW = "#ae502b"
GRID = "#d7dfe2"


def canvas(title):
    fig, ax = plt.subplots(figsize=(7.05, 4.4), layout="constrained")
    ax.set_title(title, loc="left", pad=13, fontsize=13)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def export(fig, output, name):
    fig.savefig(output / f"{name}.pdf", facecolor="white")
    fig.savefig(output / f"{name}.svg", facecolor="white")
    fig.savefig(output / f"{name}.png", dpi=320, facecolor="white")
    plt.close(fig)


def mlp(path, output):
    df = pd.read_csv(path / "trials.csv").set_index(["seed", "depth"], verify_integrity=True)
    fig, ax = canvas("增加一个隐藏层后，训练时间与分类效果怎样变化？")
    for seed, shape in [(42, "o"), (43, "s"), (44, "^")]:
        pair = df.loc[seed].loc[[1, 2]]
        ax.plot(pair.fit_s, 100 * pair.macro_f1, color="#9aa6ac", lw=1.05, zorder=1)
        for (_, row), color in zip(pair.iterrows(), [BASE, NEW]):
            ax.scatter(row.fit_s, 100 * row.macro_f1, marker=shape, color=color,
                       edgecolor="white", linewidth=0.7, s=80, zorder=3)
    handles = [Line2D([], [], color=c, lw=3, label=label) for c, label in
               [(BASE, "单隐藏层"), (NEW, "双隐藏层")]]
    handles += [Line2D([], [], linestyle="none", marker=shape, color="#55616a", label=str(seed))
                for seed, shape in [(42, "o"), (43, "s"), (44, "^")]]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=9)
    ax.set(xlabel="拟合时间（秒）", ylabel="测试集 40 类 Macro-F1（%）")
    ax.margins(x=0.10, y=0.20)
    export(fig, output, "A_加深网络的收益与代价")


def tree(path, output):
    detail = pd.read_csv(path / "per_class.csv")
    grouped = detail.groupby(["label", "model"]).agg(recall=("recall", "mean"),
                                                      count=("train_support", "first"))
    recall = grouped.recall.unstack("model")
    counts = grouped["count"].unstack("model")
    if len(counts) != 40 or not counts.tree.equals(counts.forest):
        raise ValueError("The two classifiers must use the same 40 training classes.")
    cold = counts.tree.sort_values(kind="stable").head(10).index
    delta = 100 * (recall.tree - recall.forest)
    fig, ax = canvas("用一棵树替代森林，哪些学科的召回率变化最大？")
    ax.axhline(0, color="#455059", lw=0.8)
    for labels, color, marker, desc in [(counts.index.difference(cold), BASE, "o", "其余 30 类"),
                                        (cold, NEW, "D", "训练样本最少的 10 类")]:
        ax.scatter(counts.tree.loc[labels], delta.loc[labels], s=45, c=color, marker=marker,
                   edgecolor="white", linewidth=0.6, label=desc)
    ax.set(xscale="log", xlabel="该学科训练论文数（篇，对数坐标）",
           ylabel="单树召回率 − 森林召回率（百分点）")
    fig.legend(loc="outside lower center", ncol=2, fontsize=9)
    ax.margins(y=0.12)
    export(fig, output, "B_单树与森林的逐类差异")


def pca(path, output):
    cold = pd.read_csv(path / "cold_classes.csv").sort_values(["train_count", "label"])
    if len(cold) != 10 or any(not np.allclose(cold[f"recall_{n}"], cold[f"correct_{n}"] / cold.support)
                              for n in [128, 64]):
        raise ValueError("Recall must equal the correct count divided by class support.")
    fig, ax = canvas("特征压缩到 64 维，冷门学科的召回率怎样变化？")
    y = np.arange(len(cold))
    ax.grid(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.hlines(y, 100 * cold.recall_128, 100 * cold.recall_64, color="#aab3b8", lw=1.5)
    ax.scatter(100 * cold.recall_128, y, s=58, edgecolor=BASE, linewidth=1.7, facecolor="white",
               label="原始 128 维", zorder=3)
    ax.scatter(100 * cold.recall_64, y, s=21, c=NEW, marker="D", label="PCA 64 维", zorder=4)
    ax.set_yticks(y, labels=[f"学科 {int(row.label)}（{int(row.support)} 篇）" for row in cold.itertuples()])
    ax.invert_yaxis()
    ax.margins(x=0.08, y=0.075)
    ax.set_xlabel("该学科测试论文的召回率（%）")
    fig.legend(loc="outside lower center", ncol=2, fontsize=9)
    export(fig, output, "C_压缩前后的冷门学科召回")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei") if f in fonts), None)
    if family is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC for these charts.")
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
                         "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "legend.frameon": False, "axes.spines.right": False, "axes.spines.top": False}):
        mlp(args.results_dir / "A_隐藏层", args.output_dir)
        tree(args.results_dir / "B_单树", args.output_dir)
        pca(args.results_dir / "C_主成分", args.output_dir)


if __name__ == "__main__":
    main()
