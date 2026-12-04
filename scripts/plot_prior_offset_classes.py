"""用最终测试的逐类汇总表绘制少数十类的配对召回率图。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


def plot(final_dir, output):
    detail = pd.read_csv(final_dir / "per_class.csv")
    strengths = sorted(detail.tau.unique())
    if len(strengths) != 2 or strengths[0] != 0 or strengths[1] <= 0:
        raise ValueError("Expected the baseline and one frozen comparison.")
    tau = strengths[1]
    baseline = detail.loc[detail.tau == 0].set_index("label", verify_integrity=True)
    adjusted = detail.loc[detail.tau == tau].set_index("label", verify_integrity=True)
    counts = ["support", "training_count"]
    if not baseline[counts].sort_index().equals(adjusted[counts].sort_index()):
        raise ValueError("The paired rows must describe the same class populations.")
    if (len(baseline) != 40 or baseline.training_count.sum() != 35000
            or baseline.support.sum() != 15000 or (baseline.support <= 0).any()):
        raise ValueError("Expected the course final split with all 40 classes.")

    rare = baseline.reset_index().sort_values(["training_count", "label"]).head(10).label
    base = baseline.loc[rare]
    candidate = adjusted.loc[rare]
    for frame in (base, candidate):
        if not np.allclose(frame.recall, frame.tp / frame.support):
            raise ValueError("Recall must match the number correct divided by test support.")
    if not np.array_equal(candidate.tp - base.tp, candidate.fixed_vs_baseline - candidate.lost_vs_baseline):
        raise ValueError("Paired changes must match the change in the number correct.")

    families = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                                      "SimHei", "PingFang SC") if name in families), None)
    if chinese is None:
        raise RuntimeError("A Chinese font such as Noto Sans CJK SC is required.")
    y = np.arange(len(rare))
    base_pct, adjusted_pct = 100 * base.recall, 100 * candidate.recall
    with plt.rc_context({"font.family": chinese, "font.size": 10}):
        fig, (ax, counts_ax) = plt.subplots(1, 2, figsize=(9.6, 5.65), sharey=True,
                                            gridspec_kw={"width_ratios": [5, 1.65]})
        fig.subplots_adjust(left=.245, right=.98, bottom=.16, top=.76, wspace=.045)
        fig.text(.035, .945, "预测分数偏移前后，训练样本最少十类的召回率", fontsize=16, weight="bold")
        fig.text(.035, .89, "训练 35,000 篇，测试 15,000 篇。学科按训练样本数从少到多排列。", color="#40515B")
        ax.hlines(y, base_pct, adjusted_pct, color="#B8C3CC", linewidth=2, zorder=2)
        ax.scatter(base_pct, y, s=77, color="white", edgecolor="#285D86", linewidth=1.8,
                   label="基线  τ = 0", zorder=3)
        ax.scatter(adjusted_pct, y, s=24, marker="D", color="#B75017",
                   label=f"冻结对照  τ = {tau:g}", zorder=4)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(.027, .827),
                   frameon=False, ncol=2, columnspacing=1.8, handletextpad=.35)
        ax.set_yticks(y, [f"学科 {label}   ·   {int(row.support)} 篇" for label, row in base.iterrows()])
        ax.set_ylim(9.65, -.65)
        ax.set_xlim(-3, 103)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_xlabel("该学科测试论文的召回率（%）")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E5E9")
        ax.tick_params(axis="both", length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        counts_ax.set_xlim(0, 1)
        counts_ax.set_axis_off()
        for column, title in ((.23, "纠正（篇）"), (.76, "新增错判（篇）")):
            counts_ax.text(column, 1.015, title, transform=counts_ax.transAxes, ha="center", fontsize=9)
        for i, (_, row) in enumerate(candidate.iterrows()):
            counts_ax.text(.23, i, str(int(row.fixed_vs_baseline)), ha="center", va="center", color="#263B44")
            counts_ax.text(.76, i, str(int(row.lost_vs_baseline)), ha="center", va="center", color="#263B44")
        fig.text(.035, .035, "学科编号旁标出该类测试篇数。右表比较同一批论文在两种预测规则下的对错变化。",
                 fontsize=9, color="#40515B")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="png", dpi=200, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.final_dir, args.output)
