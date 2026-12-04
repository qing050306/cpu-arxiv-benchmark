"""Plot the validation sweep and analyse paired changes on the frozen final comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


def validation_choice(sweep, protocol):
    baseline = sweep.loc[0.0]
    correct_floor = int(baseline.correct) - protocol["max_validation_correct_loss"]
    recall_floor = baseline.rare_recall + protocol["min_rare_recall_gain"]
    accepted = sweep.loc[(sweep.index > 0) & (sweep.correct >= correct_floor)
                         & (sweep.rare_recall >= recall_floor - 1e-12)].reset_index()
    ranked = accepted.sort_values(["rare_recall", "macro_f1", "correct", "tau"],
                                  ascending=[False, False, False, True])
    chosen = float(ranked.iloc[0].tau) if len(ranked) else protocol["fallback_tau"]
    return chosen, correct_floor, recall_floor


def chinese_font_name():
    families = {f.name for f in font_manager.fontManager.ttflist}
    chinese_font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                                     "SimHei", "PingFang SC") if f in families), None)
    if chinese_font is None:
        raise RuntimeError("Please make a Chinese font such as Noto Sans CJK SC available to Matplotlib.")
    return chinese_font


def plot_validation(sweep, protocol, floors, target):
    size = protocol["validation_size"]
    with plt.rc_context({"font.family": chinese_font_name(), "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, panels = plt.subplots(1, 2, figsize=(10.8, 4.4))
        fig.subplots_adjust(left=.09, right=.98, bottom=.18, top=.71, wspace=.34)
        fig.suptitle(f"预测得分偏移对 {size:,} 篇验证论文分类结果的影响",
                     fontsize=16, fontweight="bold", y=.96)
        metrics = [(sweep.correct, floors[0], f"总体判对篇数（门槛 {floors[0]:,} 篇）", "正确篇数"),
                   (100 * sweep.rare_recall, 100 * floors[1],
                    f"训练最少十类的平均召回（门槛 {100 * floors[1]:.2f}%）", "平均召回率（%）")]
        for ax, (values, threshold, title, unit) in zip(panels, metrics):
            ax.plot(sweep.index, values, marker="o", ms=5, lw=1.8, color="#216685", label="验证实测")
            ax.axhline(threshold, ls="--", lw=1.6, color="#b65b29", label="预设最低要求")
            ax.set(title=title, xlabel="预测偏移强度 τ", ylabel=unit, xticks=sweep.index)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.22)
            ax.title.set_fontsize(11)
        handles, labels = panels[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .885),
                   ncol=2, frameon=False)
        fig.savefig(target, dpi=195, facecolor="white")
        plt.close(fig)


def plot_fine_grid(fine_dir, fine_protocol_file, validation, main_protocol, target):
    protocol = json.loads(fine_protocol_file.read_text(encoding="utf-8-sig"))
    for key in ("validation_size", "validation_train_size", "rare_class_count", "selection_order",
                "max_validation_correct_loss", "min_rare_recall_gain", "baseline_tau"):
        if protocol[key] != main_protocol[key]:
            raise ValueError(f"The exploratory protocol changed the original rule: {key}")
    sweep = pd.read_csv(fine_dir / "sweep.csv").set_index("tau").sort_index()
    if not np.array_equal(sweep.index, protocol["grid"]):
        raise ValueError("Exploratory sweep differs from its declared fine grid.")
    overlap = sweep.index.intersection(validation.index)
    cols = ["correct", "accuracy", "macro_f1", "rare_recall"]
    if not np.allclose(sweep.loc[overlap, cols], validation.loc[overlap, cols], rtol=0, atol=1e-12):
        raise ValueError("Overlapping tau values must reproduce the main validation result.")
    chosen, _, _ = validation_choice(sweep, protocol)
    x_limit = protocol["max_validation_correct_loss"]
    y_limit = 100 * protocol["min_rare_recall_gain"]
    loss = sweep.loc[0, "correct"] - sweep.correct
    gain = 100 * (sweep.rare_recall - sweep.loc[0, "rare_recall"])
    accepted = (sweep.index > 0) & (loss <= x_limit) & (gain >= y_limit - 1e-10)
    with plt.rc_context({"font.family": chinese_font_name(), "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8.6, 5.3))
        fig.subplots_adjust(left=.12, right=.97, bottom=.16, top=.76)
        fig.suptitle(f"{protocol['validation_size']:,} 篇验证论文上的小幅偏移探索", fontsize=16, y=.965)
        ax.axvline(x_limit, ls="--", lw=1.3, color="#a96036")
        ax.axhline(y_limit, ls="--", lw=1.3, color="#a96036")
        ax.plot(loss, gain, lw=1, color="#c6cdd2", zorder=1)
        rejected = ~accepted & (sweep.index > 0)
        ax.scatter(loss[rejected], gain[rejected], color="#657589", s=42, zorder=3, label="未同时达标")
        ax.scatter(loss[accepted], gain[accepted], color="#087a64", edgecolor="white",
                   linewidth=.7, s=95, marker="D", zorder=4, label="同时达标")
        ax.scatter([0], [0], facecolor="white", edgecolor="#263640", marker="s", s=55, zorder=4, label="基线 τ=0")
        if chosen > 0:
            ax.annotate(f"τ={chosen:g}   少判对 {int(loss[chosen])} 篇，召回 {gain[chosen]:+.2f} 个百分点",
                        xy=(loss[chosen], gain[chosen]), xytext=(36, -8), textcoords="offset points",
                        fontsize=10, color="#07594b", va="center",
                        bbox={"fc": "white", "ec": "none", "alpha": .94, "pad": 2},
                        arrowprops={"arrowstyle": "-", "color": "#087a64", "lw": .9})
        last = sweep.index.max()
        ax.annotate(f"τ={last:g}", (loss[last], gain[last]), xytext=(-2, 7),
                    textcoords="offset points", ha="right", fontsize=10)
        ax.margins(x=.06, y=.12)
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        ax.fill_betweenx([max(ymin, y_limit), ymax], xmin, x_limit, color="#d8eee8", alpha=.58, zorder=0)
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="相对零偏移净少判对的论文数（篇）",
               ylabel="训练最少十类平均召回增量（百分点）")
        ax.set_title(f"筛选条件：总正确数最多减少 {x_limit} 篇，冷门学科召回至少提高 {y_limit:g} 个百分点",
                     fontsize=10, color="#46515b", pad=10)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5,.90))
        fig.savefig(target, dpi=195, facecolor="white")
        plt.close(fig)


def paired_summary(sweep, detail, candidate, chosen, protocol):
    baseline = detail.loc[detail.tau == 0].set_index("label").sort_index()
    adjusted = detail.loc[detail.tau == candidate].set_index("label").sort_index()
    if not baseline.index.is_unique or not adjusted.index.is_unique or not baseline.index.equals(adjusted.index):
        raise ValueError("Class labels must match one-to-one between both final rules.")
    if not baseline[["training_count", "support"]].equals(adjusted[["training_count", "support"]]):
        raise ValueError("Both rules must have identical class training and evaluation counts.")
    for field in ("training_count", "support", "tp", "fixed_vs_baseline", "lost_vs_baseline"):
        for frame in (baseline, adjusted):
            vals = frame[field].to_numpy()
            if not (np.isfinite(vals).all() and (vals >= 0).all() and (np.floor(vals) == vals).all()):
                raise ValueError(f"Invalid count in {field}")
    support = adjusted.support.to_numpy(dtype=int)
    base_tp = baseline.tp.to_numpy(dtype=int)
    cand_tp = adjusted.tp.to_numpy(dtype=int)
    fixes = adjusted.fixed_vs_baseline.to_numpy(dtype=int)
    losses = adjusted.lost_vs_baseline.to_numpy(dtype=int)
    net = fixes - losses
    if (support <= 0).any() or support.sum() != protocol["final_size"]:
        raise ValueError("Invalid final class supports.")
    if (losses > base_tp).any() or (fixes > support - base_tp).any() or not np.array_equal(cand_tp - base_tp, net):
        raise ValueError("Paired gains and losses disagree with the class true-positive counts.")
    rare = np.lexsort((baseline.index.to_numpy(), baseline.training_count.to_numpy()))[:protocol["rare_class_count"]]
    for tau, tp in ((0., base_tp), (candidate, cand_tp)):
        expected = sweep.loc[tau]
        if (tp.sum() != expected.correct or not np.isclose(tp.sum() / support.sum(), expected.accuracy)
                or not np.isclose(np.mean(tp[rare] / support[rare]), expected.rare_recall)):
            raise ValueError("Final sweep does not agree with reconstructed counts or rare-class recall.")

    draws, seed = 5000, 42
    rng = np.random.default_rng(seed)
    sampled_net = np.empty((len(support), draws), dtype=int)
    for i, n in enumerate(support):
        counts = [fixes[i], losses[i], n - fixes[i] - losses[i]]
        pairs = rng.multinomial(n, np.asarray(counts) / n, size=draws)
        sampled_net[i] = pairs[:, 0] - pairs[:, 1]
    rare_delta = (100 * net[rare] / support[rare]).mean()
    return {
        "baseline_tau": 0.0, "comparison_tau": candidate, "validation_selected_tau": chosen,
        "comparison_role": "adopted" if chosen > 0 else "prespecified_rejected_diagnostic",
        "correct_baseline": int(base_tp.sum()), "correct_comparison": int(cand_tp.sum()),
        "fixed": int(fixes.sum()), "lost": int(losses.sum()),
        "unchanged_correctness": int(support.sum() - fixes.sum() - losses.sum()),
        "net_correct": int(net.sum()), "accuracy_change_pp": float(100 * net.sum() / support.sum()),
        "accuracy_change_pp_ci95": np.percentile(100 * sampled_net.sum(axis=0) / support.sum(), [2.5, 97.5]).tolist(),
        "rare_recall_change_pp": float(rare_delta),
        "rare_recall_change_pp_ci95": np.percentile(
            (100 * sampled_net[rare] / support[rare, None]).mean(axis=0), [2.5, 97.5]).tolist(),
        "rare10": {"labels": baseline.index[rare].to_list(), "supports": support[rare].tolist(),
                   "improved": int((net[rare] > 0).sum()), "unchanged": int((net[rare] == 0).sum()),
                   "worsened": int((net[rare] < 0).sum()), "net_correct": int(net[rare].sum()),
                   "fixed": int(fixes[rare].sum()), "lost": int(losses[rare].sum())},
        "bootstrap": {"seed": seed, "draws": draws, "interval": "paired stratified percentile 95%",
                      "unit": "paper within true class, class counts held fixed",
                      "limitation": "区间以本次测试样本和固定类别篇数为条件。支持数很小的学科不确定性难以估计；仅一篇时，类内重采样只能重复该篇。"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation-dir", "final-dir", "protocol", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fine-validation-dir", type=Path)
    parser.add_argument("--fine-protocol", type=Path)
    args = parser.parse_args()
    if bool(args.fine_validation_dir) != bool(args.fine_protocol):
        parser.error("--fine-validation-dir and --fine-protocol must be supplied together.")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
    validation = pd.read_csv(args.validation_dir / "sweep.csv").set_index("tau").sort_index()
    if not np.array_equal(validation.index, protocol["grid"]):
        raise ValueError("Validation sweep differs from the frozen grid.")
    chosen, correct_floor, recall_floor = validation_choice(validation, protocol)
    candidate = chosen if chosen > 0 else protocol["diagnostic_tau_if_rejected"]
    final = pd.read_csv(args.final_dir / "sweep.csv").set_index("tau").sort_index()
    if not np.array_equal(final.index, [0., candidate]):
        raise ValueError("Final comparison differs from the frozen validation decision.")
    result = paired_summary(final, pd.read_csv(args.final_dir / "per_class.csv"), candidate, chosen, protocol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.fine_validation_dir:
        plot_fine_grid(args.fine_validation_dir, args.fine_protocol, validation, protocol,
                       args.output_dir / "fine_tradeoff.png")
    plot_validation(validation, protocol, (correct_floor, recall_floor), args.output_dir / "validation_tradeoff.png")
    output_file = args.output_dir / "paired_summary.json"
    output_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output_file)


if __name__ == "__main__":
    main()
