"""Enumerate A's validation predictions at matched rare-class recall to B at tau=0."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
import math
from time import perf_counter
from pathlib import Path

from diagnose_prior_offset import CLASSES, MODELS, REPO, read_inputs
import numpy as np
import pandas as pd
from cpu_arxiv.io import file_hash, write_json
from cpu_arxiv.metrics import prediction_hash


def envelope_events(scores, slopes, groups):
    """Return the left-of-zero winner and the transitions in [0,1], including ties."""
    intercepts = [Fraction(float(value)) for value in scores]
    hull, starts = [], []
    for group in groups:
        label = max(group, key=lambda c: (intercepts[c], -c))
        while hull:
            previous = hull[-1]
            cross = (intercepts[previous] - intercepts[label]) / (slopes[label] - slopes[previous])
            # Retain zero-width segments so a third line tied only at one boundary
            # still participates in the minimum-class-ID rule for that point.
            if len(hull) == 1 or cross >= starts[-1]:
                break
            hull.pop()
            starts.pop()
        starts.append(cross if hull else None)
        hull.append(label)
    initial = hull[0]
    events = []
    for when, items in groupby(range(1, len(hull)), key=starts.__getitem__):
        positions = list(items)
        before, after = hull[positions[0] - 1], hull[positions[-1]]
        if when < 0:
            initial = after
        elif when <= 1:
            at_point = min([before] + [hull[index] for index in positions])
            events.append((when, before, at_point, after))
        else:
            break
    return initial, events


class Totals:
    def __init__(self, truth, predicted, rare_labels):
        self.support = np.bincount(truth, minlength=len(CLASSES))
        self.predicted = np.bincount(predicted, minlength=len(CLASSES))
        self.tp = np.bincount(truth[truth == predicted], minlength=len(CLASSES))
        self.rare = rare_labels
        self.lcm = math.lcm(*(int(n) for n in self.support[rare_labels]))
        self.weights = self.lcm // self.support[rare_labels]

    def move(self, truth, old, new):
        if old != new:
            self.predicted[old] -= 1
            self.predicted[new] += 1
            self.tp[truth] += int(truth == new) - int(truth == old)

    def metrics(self):
        recall_units = int(self.tp[self.rare] @ self.weights)
        return {
            "correct": int(self.tp.sum()),
            "accuracy": float(self.tp.sum() / self.support.sum()),
            "rare_correct": int(self.tp[self.rare].sum()),
            "rare_recall_units": recall_units,
            "rare_recall": recall_units / (self.lcm * len(self.rare)),
            "macro_f1": float((2 * self.tp / (self.support + self.predicted)).mean()),
        }


def sweep(scores, slope, truth, rare):
    slopes = [Fraction(float(s)) for s in slope]
    groups = [list(labels) for _, labels in groupby(sorted(range(len(slopes)), key=slopes.__getitem__),
                                                    key=slopes.__getitem__)]
    events = defaultdict(list)
    events[Fraction(0)] = []
    events[Fraction(1)] = []
    initial = np.empty(len(truth), dtype=int)
    for row, row_scores in enumerate(scores):
        initial[row], changes = envelope_events(row_scores, slopes, groups)
        for when, before, tied, after in changes:
            events[when].append((int(truth[row]), before, tied, after))
    total = Totals(truth, initial, rare)
    rows = []
    previous = Fraction(0)
    for when in sorted(events):
        if previous < when:
            rows.append({"kind": "open", "left": float(previous), "right": float(when),
                         "tau": float((previous + when) / 2), **total.metrics()})
        for label, old, at, _ in events[when]:
            total.move(label, old, at)
        rows.append({"kind": "point", "left": float(when), "right": float(when),
                     "tau": float(when), **total.metrics()})
        for label, _, at, new in events[when]:
            total.move(label, at, new)
        previous = when
    return pd.DataFrame(rows)


def draw(frame, b0, best, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    families = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
                 if f in families), None)
    if not font:
        raise ValueError("Install a Chinese font such as Noto Sans CJK SC.")
    with plt.rc_context({"font.family": font, "font.size": 11}):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
        pairs = frame[["rare_recall", "correct"]].drop_duplicates()
        for ax in axes:
            ax.scatter(100 * pairs.rare_recall, pairs.correct, s=6, color="#23748c",
                       alpha=.7, lw=0, label="A 在不同偏移强度下的实际结果")
            ax.axvline(100 * b0["rare_recall"], color="#777777", lw=1.1, ls="--")
            ax.scatter(100 * b0["rare_recall"], b0["correct"], marker="D", color="#8f482d", s=58,
                       label=f"B 原规则，正确 {b0['correct']:,} 篇", zorder=4)
            if best is not None:
                ax.scatter(100 * best.rare_recall, best.correct, marker="o", s=85, facecolor="none",
                           edgecolor="#151515", lw=1.5, zorder=3,
                           label=f"A 达到门槛时，最多正确 {int(best.correct):,} 篇")
            ax.set_xlabel("冷门十类宏平均召回率（%）")
            ax.grid(axis="y", alpha=.2)
        axes[0].set(title="全部偏移强度（0 ≤ τ ≤ 1）", ylabel="总体正确篇数")
        axes[0].legend(loc="lower left", framealpha=.96, fontsize=8)
        axes[1].set(title="参考门槛附近的实际取值", ylabel="总体正确篇数（局部放大）")
        x, y = 100 * b0["rare_recall"], b0["correct"]
        x2, y2 = (100 * best.rare_recall, best.correct) if best is not None else (x, y)
        axes[1].set(xlim=(min(x,x2)-6, max(x,x2)+5), ylim=(min(y,y2)-35, max(y,y2)+20))
        fig.suptitle("达到平方根加权模型 B 的召回门槛时，不加权模型 A 能判对多少篇？", fontsize=15)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def run(args):
    start = perf_counter()
    ids, truth, counts, scores, _ = read_inputs(args)
    ref = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id")
    for model, trial in MODELS.items():
        if prediction_hash(ids, truth, scores[model].argmax(axis=1)) != ref.loc[trial, "prediction_sha256"]:
            raise ValueError(f"Historical {model} predictions differ.")
    slope = -np.log(counts / counts.sum())
    rare = np.lexsort((CLASSES, counts))[:10]
    b0 = Totals(truth, scores["W_SQRT"].argmax(axis=1), rare).metrics()
    frame = sweep(scores["W0"], slope, truth, rare)
    suitable = frame[frame.rare_recall_units >= b0["rare_recall_units"]]
    best = None
    if not suitable.empty:
        best = suitable.sort_values(["correct", "kind", "macro_f1", "tau"],
                                    ascending=[False, True, False, True]).iloc[0]
    # Cross-check the endpoints, the numerical witness and sampled open intervals with direct argmax.
    opens = frame[frame.kind == "open"]
    check_rows = pd.concat([frame.iloc[[0, -1]], opens.iloc[np.linspace(0, len(opens)-1, 101, dtype=int)]])
    if best is not None and best.kind == "open":
        check_rows = pd.concat([check_rows, best.to_frame().T])
    for row in check_rows.itertuples():
        exact = Totals(truth, (scores["W0"] + row.tau * slope).argmax(axis=1), rare).metrics()
        if (exact["correct"] != row.correct or exact["rare_recall_units"] != row.rare_recall_units
                or not np.isclose(exact["macro_f1"], row.macro_f1, atol=1e-12, rtol=0)):
            raise ValueError(f"Disagreement with direct argmax at tau={row.tau}.")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    frame.to_csv(args.output_dir/"validation_path.csv", index=False)
    # Rare classes have very different supports. Preserve the ten denominators and numerators.
    if best is not None and best.kind == "open":
        a_pred = (scores["W0"] + best.tau * slope).argmax(axis=1)
        b_pred = scores["W_SQRT"].argmax(axis=1)
        rare_comparison = pd.DataFrame({"label": rare, "training": counts[rare],
                                        "validation": np.bincount(truth, minlength=len(CLASSES))[rare]})
        for tag, predictions in [("A", a_pred), ("B", b_pred)]:
            rare_comparison[tag + "_correct"] = np.bincount(
                truth[truth == predictions], minlength=len(CLASSES))[rare]
            rare_comparison[tag + "_recall"] = rare_comparison[tag + "_correct"] / rare_comparison.validation
        rare_comparison.to_csv(args.output_dir / "rare_counts_at_witness.csv", index=False)
    summary = {
        "scope": "post-hoc original 7000-row validation comparison; no final-test evaluation; no refits",
        "domain": [0., 1.], "reference_B0": b0, "point_count_including_endpoints": int((frame.kind=="point").sum()),
        "open_intervals": len(opens), "checked_direct_argmax_states": len(check_rows),
        "best_A_at_or_above_B_recall": best.to_dict() if best is not None else None,
        "A_states_both_at_least_B": int((suitable.correct >= b0["correct"]).sum()),
        "A_states_with_exact_B_recall": int((frame.rare_recall_units == b0["rare_recall_units"]).sum()),
        "minimum_A_recall_meeting_target": float(suitable.rare_recall.min()) if best is not None else None,
        "best_A_correct_minus_B": int(best.correct - b0["correct"]) if best is not None else None,
        "script_sha256": file_hash(__file__)}
    draw(frame, b0, best, args.output_dir/"召回与正确数.png")
    summary["elapsed_seconds_including_plot"] = perf_counter() - start
    write_json(args.output_dir/"summary.json", summary)
    print(f"validation={len(truth)}  training={counts.sum()}  refits=0  states={len(frame)}")
    print("model         correct   rare-correct   rare-macro-recall   40-class macro-F1")
    print(f"B original    {b0['correct']:>7}   {b0['rare_correct']:>12}   "
          f"{b0['rare_recall']:>17.4%}   {b0['macro_f1']:>17.6f}")
    if best is not None:
        print(f"A at target   {best.correct:>7}   {best.rare_correct:>12}   "
              f"{best.rare_recall:>17.4%}   {best.macro_f1:>17.6f}")
        print(f"A witness: tau={best.tau:.9f}, {best.kind} ({best.left:.9f}, {best.right:.9f})")
    print(f"A states meeting both thresholds: {summary['A_states_both_at_least_B']}")
    print(f"Direct argmax checks: {len(check_rows)}; CPU run wall time: "
          f"{summary['elapsed_seconds_including_plot']:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--step18", type=Path)
    source.add_argument("--tuning-run", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())
