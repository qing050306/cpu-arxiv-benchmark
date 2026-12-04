"""Draw the two citation-graph comparisons from the nine aggregate run records."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import pandas as pd


def plot(runs, output):
    conditions = ["louvain_base", "label_propagation", "louvain_triangle"]
    if set(runs.condition) != set(conditions) or set(runs.seed) != {42, 43, 44} or len(runs.drop_duplicates(["condition","seed"])) != 9 or len(runs) != 9:
        raise ValueError("Expected nine distinct runs, one per condition and seed.")
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    name = next((family for family in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
                 if family in fonts), None)
    if name is None:
        raise RuntimeError("Install a Chinese sans-serif font to render the labels.")
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": [name,"DejaVu Sans"],
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "svg.fonttype": "none"}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.8,3.8), layout="constrained")
        for y, (condition, color) in enumerate(zip(conditions, ["#205878", "#937239", "#267461"])):
            values = runs.loc[runs.condition == condition].sort_values("seed").q_common_1
            # Offset the three observations vertically so nearly identical Q values remain visible.
            left.scatter(values, [y-.12, y, y+.12], s=28, color=color, zorder=3)
            left.text(.813, y, f"{values.mean():.5f}", va="center", color=color, fontsize=9)
        left.set_yticks([0,1,2], ["原 Louvain", "异步标签传播", "三角加权 Louvain"])
        left.set_ylim(2.6,-.65)
        left.set_xlim(.59,.86)
        left.set_xticks([.60,.65,.70,.75,.80])
        left.set_xlabel("原始无权图上的经典模块度 Q")
        left.set_title("（a）每个方法的三个种子与均值", loc="left")
        left.grid(axis="x", alpha=.18)
        left.set_axisbelow(True)
        fields = ["within_closed_fraction", "within_open_fraction"]
        for idx, (condition, color, marker, label) in enumerate([
            ("louvain_base", "#205878", "o", "原 Louvain"),
            ("louvain_triangle", "#267461", "D", "三角加权 Louvain"),
        ]):
            values = 100*runs.loc[runs.condition == condition, fields].mean()
            right.scatter(values, [0,1], marker=marker, s=52, color=color, label=label, zorder=3)
            for y, v in enumerate(values):
                right.annotate(f"{v:.2f}%", (v,y), xytext=(0,10 if idx else -17),
                               textcoords="offset points", ha="center", color=color, fontsize=9)
        means = 100*runs.groupby("condition")[fields].mean()
        for y, field in enumerate(fields):
            right.plot([means.at["louvain_base",field], means.at["louvain_triangle",field]],
                       [y,y],color="#9ca8aa",linewidth=1.7,zorder=1)
        right.set_yticks([0,1], ["有共同邻居的边", "无共同邻居的边"])
        right.set_ylim(1.55,-.65)
        right.set_xlim(77,94)
        right.set_xticks([78,81,84,87,90,93])
        right.set_xlabel("边的两个端点留在同一社区的比例（%）")
        right.set_title("（b）三角加权保留了哪些连接？", loc="left")
        right.grid(axis="x",alpha=.18)
        right.set_axisbelow(True)
        right.legend(loc="lower right", frameon=False, fontsize=8)
        output.parent.mkdir(parents=True,exist_ok=True)
        for suffix in [".png",".svg"]:
            fig.savefig(output.with_suffix(suffix),dpi=300,facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Figure output stem; writes PNG and SVG.")
    args = parser.parse_args()
    plot(pd.read_csv(args.runs), args.output)
