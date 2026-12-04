"""Tables and publication-style figures derived only from the current run."""
from pathlib import Path
import numpy as np
import pandas as pd
from .io import read_json, write_json, verify_artifacts, file_hash

MEASURES = ("accuracy", "macro_f1", "weighted_f1", "r2", "mae", "modularity", "fit_seconds", "predict_seconds",
            "fit_plus_predict_seconds", "n_iter", "zero_recall_classes", "rarest10_recall", "rarest10_macro_f1")


def summarize(run_dir, make_plots=True):
    root = Path(run_dir)
    plan = read_json(root / "run_plan.json")
    records = []
    for spec in plan:
        directory = root / "trials" / spec["id"]
        path = directory / "result.json"
        if not path.exists():
            continue
        record = read_json(path)
        if not verify_artifacts(directory, record):
            raise ValueError("Invalid artifacts for " + spec["id"])
        row = {k: record.get(k) for k in ("trial_id", "stage", "phase", "variant", "family", "task", "seed", "repeat", "evaluation_split", *MEASURES)}
        records.append(row)
    if not records:
        raise ValueError("No completed trials to summarize.")
    df = pd.DataFrame(records)
    out = root / "summary"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "all_trials.csv", index=False)
    groups = []
    for (stage, variant), group in df.groupby(["stage", "variant"], sort=False):
        row = {"stage": stage, "variant": variant, "phase": group.iloc[0].phase, "task": group.iloc[0].task, "n": len(group)}
        for metric in MEASURES:
            values = group[metric].dropna().astype(float)
            if len(values):
                row[metric + "_mean"] = values.mean()
                row[metric + "_std"] = values.std(ddof=1) if len(values) > 1 else None
        groups.append(row)
    grouped = pd.DataFrame(groups)
    grouped.to_csv(out / "grouped_metrics.csv", index=False)
    pairs = []
    config = read_json(root / "config.json")
    for stage in config["stages"]:
        subset = df[df.stage == stage["id"]]
        if subset.empty:
            continue
        pairs_to_compare = [(v, stage["reference_variant"]) for v in subset.variant.unique() if v != stage["reference_variant"]]
        if stage["id"] in {"19", "22"}:
            pairs_to_compare.append(("SVC_SQRT", "SVC_W0"))
        for variant, reference in pairs_to_compare:
            candidate = subset[subset.variant == variant]
            control = subset[subset.variant == reference]
            matched = candidate.merge(control, on=["seed", "repeat"], suffixes=("_candidate", "_reference"), validate="one_to_one")
            if matched.empty:
                continue
            row = {"stage": stage["id"], "candidate": variant, "reference": reference, "pairs": len(matched),
                   "fit_speedup_ratio_of_means": matched.fit_seconds_reference.mean() / matched.fit_seconds_candidate.mean(),
                   "faster_pairs": int((matched.fit_seconds_candidate < matched.fit_seconds_reference).sum())}
            for metric in ("accuracy", "macro_f1", "weighted_f1", "r2", "mae"):
                differences = (matched[metric + "_candidate"] - matched[metric + "_reference"]).dropna()
                if len(differences):
                    # Metric changes use proportions; percentage points are x100.
                    row[metric + "_delta_mean"] = differences.mean()
                    row[metric + "_delta_std"] = differences.std(ddof=1) if len(differences) > 1 else None
            pairs.append(row)
    pd.DataFrame(pairs).to_csv(out / "paired_comparisons.csv", index=False)
    if make_plots:
        plot_summary(df, grouped, out)
    record = {"completed_trials": len(df), "planned_trials": len(plan),
              "supervised_fits": int((df.task != "graph").sum()), "graph_runs": int((df.task == "graph").sum()),
              "fit_seconds_total": float(df.fit_seconds.sum()), "complete": len(df) == len(plan),
              "artifacts": {p.name: file_hash(p) for p in out.iterdir() if p.is_file() and p.name != "summary.json"}}
    write_json(out / "summary.json", record)
    return record


def plot_summary(df, groups, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 120, "savefig.dpi": 220})
    for stage, group in groups.groupby("stage", sort=False):
        if group.iloc[0].task == "graph":
            continue
        metric = "macro_f1" if group.iloc[0].task == "classification" else "r2"
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        x = np.arange(len(group))
        for ax, name, label, color in [(axes[0], metric, "Macro-F1" if metric == "macro_f1" else "R²", "#386a9c"),
                                        (axes[1], "fit_seconds", "Training wall time (s)", "#a65f40")]:
            ax.bar(x, group[name + "_mean"], yerr=group[name + "_std"].fillna(0), capsize=3, color=color, width=0.65)
            ax.set_xticks(x, group.variant, rotation=25, ha="right")
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        fig.suptitle(f"Stage {stage}: {group.iloc[0].phase}; error bars = sample SD")
        for extension in ("png", "svg"):
            fig.savefig(out / f"stage_{stage}.{extension}")
        plt.close(fig)
    final = groups[(groups.phase == "final") & (groups.task == "classification")]
    if not final.empty:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        colors = {"20": "#386a9c", "21": "#a65f40", "22": "#3c8872"}
        for _, row in final.iterrows():
            ax.scatter(row.fit_seconds_mean, row.macro_f1_mean, s=55, color=colors.get(row.stage, "gray"))
            ax.annotate(f"{row.stage}/{row.variant}", (row.fit_seconds_mean, row.macro_f1_mean), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Mean training wall time (s; log scale)")
        ax.set_ylabel("Mean test Macro-F1")
        ax.grid(alpha=0.2)
        fig.savefig(out / "final_quality_time.png")
        fig.savefig(out / "final_quality_time.svg")
        plt.close(fig)
