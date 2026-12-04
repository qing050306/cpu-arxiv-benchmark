"""Draw validation-ready report figures using aggregate course experiment results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd


def year_figure(years):
    labels = ["1993—2009", "2010—2014", "2015—2017", "2018—2020"]
    if years.support.sum() != 15000 or (years.support <= 0).any():
        raise ValueError("Expected groups covering the 15000 historical test papers.")
    if "era" in years.columns:
        if years.era.tolist() != labels:
            raise ValueError("Expected four ordered era groups.")
        rows = list(years[["era", "support", "mae_squared_error", "mae_absolute_error"]].itertuples(index=False, name=None))
    else:
        if years.year.duplicated().any() or not years.year.between(1993, 2020).all():
            raise ValueError("Expected one row per observed year.")
        grouped = years.groupby(pd.cut(years.year, [1992, 2009, 2014, 2017, 2020], labels=labels), observed=True)
        rows = [(str(label), block.support.sum(),
                 np.average(block.mae_squared_error, weights=block.support),
                 np.average(block.mae_absolute_error, weights=block.support)) for label, block in grouped]
    if not rows:
        raise ValueError("No year groups found.")
    label, support, baseline, candidate = zip(*rows)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    ax.hlines(y, baseline, candidate, color="#a8b4bc", lw=2)
    ax.scatter(baseline, y, label="平方误差训练", s=65, color="white", edgecolor="#185e7d", lw=1.8, zorder=3)
    ax.scatter(candidate, y, label="绝对误差训练", s=30, color="#a74c25", marker="D", zorder=4)
    ax.set_yticks(y, [f"{l}（{n:,} 篇）" for l, n in zip(label, support)])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_ylim(len(rows) - .55, -.55)
    ax.set_xlabel("测试集平均绝对误差（年）")
    ax.set_title("更换训练损失后，哪些年代的年份预测更准确？", loc="left")
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    return fig


def community_figure(runs):
    piv = runs.pivot(index="resolution", columns="seed", values="giant_community_count").sort_index()
    if set(piv.index) != {.5, 1., 1.5, 2.} or set(piv.columns) != {42, 43, 44} or piv.isna().any().any():
        raise ValueError("Expected three paired seeds at each of the four prespecified resolutions.")
    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    for seed, color, marker, pattern in [(42, "#185e7d", "o", "-"), (43, "#a74c25", "s", "--"),
                                         (44, "#487750", "^", ":")]:
        ax.plot(piv.index, piv[seed], lw=1.4, ls=pattern, marker=marker, color=color,
                markerfacecolor="white", markersize=6, label=f"种子 {seed}")
    ax.set_xticks(piv.index)
    ax.set_xlabel("Louvain 分辨率 γ（原基线为 1）")
    ax.set_ylabel("最大连通分量内的社区数（个）")
    ax.set_title("分辨率怎样改变同一片引用网络的社区粒度？", loc="left")
    ax.grid(axis="y", alpha=.22)
    ax.margins(x=.065, y=.20)
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year-table", type=Path, required=True)
    p.add_argument("--community-table", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
                 if f in available), None)
    if font is None:
        raise RuntimeError("A Chinese font is required for these report figures.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"],
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        for name, chart in [("年份回归_分年代误差", year_figure(pd.read_csv(args.year_table))),
                            ("引用图_最大连通分量的社区数", community_figure(pd.read_csv(args.community_table)))]:
            chart.savefig(args.output_dir / f"{name}.png", dpi=320, facecolor="white")
            chart.savefig(args.output_dir / f"{name}.svg", facecolor="white")
            plt.close(chart)


if __name__ == "__main__":
    main()
