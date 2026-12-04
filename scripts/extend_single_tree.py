"""Compare a standalone decision tree with the original course random forest."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import configure_environment

configure_environment(1, 1)
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from cpu_arxiv.data import make_splits
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.metrics import classification_metrics, prediction_hash
from cpu_arxiv.runtime import check_versions, native_thread_status


def load_course_sample(run_dir, config):
    prepared = run_dir / "prepared"
    source = read_json(prepared / "summary.json")
    if source["split_sha256"] != config["expected_split_sha256"] or source["raw_sha256"] != config["raw_sha256"]:
        raise ValueError("Expected the fixed ogbn-arxiv course release and 50K sample.")
    for name in ("X.npy", "y.npy", "split_ids.npz"):
        if file_hash(prepared / name) != source["artifacts"][name]:
            raise ValueError(f"Changed prepared input: {name}")
    X = np.load(prepared / "X.npy", mmap_mode="r")
    y = np.load(prepared / "y.npy", mmap_mode="r")
    _, expected_ids, _ = make_splits(y, config)
    with np.load(prepared / "split_ids.npz") as ids:
        train, test = ids["outer_train"], ids["outer_test"]
    for actual, key in ((train, "outer_train"), (test, "outer_test")):
        if not np.array_equal(actual, expected_ids[key]):
            raise ValueError(f"Wrong course partition: {key}")
    return X[train], y[train], X[test], y[test], test


def run(run_dir, output):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory to preserve prior results: {output}")
    config = read_json(REPO / "configs/course.json")
    versions = check_versions(config["versions"])
    threads = native_thread_status(1, 1)
    stage = next(s for s in config["stages"] if s["id"] == "20")
    baseline = [trial for trial in stage["trials"] if trial["variant"] == "B0"]
    x_train, y_train, x_test, y_test, ids = load_course_sample(run_dir, config)
    n_classes = config["expected_shape"]["classes"]
    train_counts = np.bincount(y_train, minlength=n_classes)
    rare = np.lexsort((np.arange(n_classes), train_counts))[:10]
    reference = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id")
    output_predictions = pd.DataFrame({"node_id": ids, "truth": y_test})
    runs, structure, class_tables, times, paired = [], [], [], [], []
    tree_keys = DecisionTreeClassifier().get_params().keys()
    timestamp = datetime.now(timezone.utc).isoformat()
    protocol = {
        "recorded_utc": timestamp, "split": "course 35K outer training / 15K historical test",
        "split_sha256": config["expected_split_sha256"], "feature_matrix": "raw float32, 128 features",
        "baseline_trials": [trial["id"] for trial in baseline],
        "matched_parameters_first_seed": {k: v for k, v in baseline[0]["parameters"].items() if k in tree_keys},
        "tree_splitter": "best", "forest_parameters_first_seed": baseline[0]["parameters"],
        "sample_rule": "Tree uses every training row once. Forest draws 35000 rows with replacement per tree.",
        "prediction_rule": "Tree selects highest leaf probability. Forest averages per-tree class probabilities before argmax.",
        "training_order": {"42": ["forest", "tree"], "43": ["tree", "forest"], "44": ["forest", "tree"]},
        "timing": "In-memory perf_counter wall time for fit, and five predict calls on the whole 15K. "
                  "Report median of five predictions in each fit; evaluate labels from first prediction. "
                  "Report mean per model across fixed seeds; speed ratio is ratio of means. Excludes data load and metrics.",
        "rare_labels": rare.tolist(), "script_sha256": file_hash(__file__),
        "versions": versions, "native_threads": threads,
    }
    write_json(output / "protocol.json", protocol)
    lines = []

    def log(text):
        print(text, flush=True)
        lines.append(text)
        (output / "run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    log(f"course 50K: train={len(y_train)}, test={len(y_test)}, features={x_train.shape[1]}; native BLAS/OMP=1/1")
    for trial in baseline:
        seed, params = trial["seed"], trial["parameters"]
        for name in protocol["training_order"][str(seed)]:
            if name == "forest":
                estimator = RandomForestClassifier(**params)
            else:
                estimator = DecisionTreeClassifier(splitter="best", **{k: v for k, v in params.items() if k in tree_keys})
            start = perf_counter()
            estimator.fit(x_train, y_train)
            fit_seconds = perf_counter() - start
            batch_times = []
            first = None
            for repeat in range(1, 6):
                start = perf_counter()
                predicted = estimator.predict(x_test)
                seconds = perf_counter() - start
                batch_times.append(seconds)
                if repeat == 1:
                    first = predicted
                times.append({"seed": seed, "model": name, "repeat": repeat, "predict_seconds": seconds,
                              "predictions_different_from_first": int(np.count_nonzero(first != predicted))})
            metrics, classes = classification_metrics(y_test, first, n_classes)
            classes.insert(0, "model", name)
            classes.insert(0, "seed", seed)
            classes["train_support"] = train_counts
            classes["correct"] = np.bincount(y_test[y_test == first], minlength=n_classes)
            class_tables.append(classes)
            output_predictions[f"{name}_s{seed}"] = first
            digest = prediction_hash(ids, y_test, first)
            current = []
            for i, tree in enumerate(estimator.estimators_ if name == "forest" else [estimator]):
                record = {"seed": seed, "model": name, "tree_index": i, "tree_seed": tree.random_state,
                          "depth": tree.get_depth(), "leaves": tree.get_n_leaves(), "nodes": tree.tree_.node_count,
                          "root_unique_rows": int(tree.tree_.n_node_samples[0]),
                          "root_weighted_rows": int(tree.tree_.weighted_n_node_samples[0]),
                          "max_features_resolved": int(tree.max_features_)}
                current.append(record)
            structure.extend(current)
            trees = pd.DataFrame(current)
            historical_hash = reference.loc[trial["id"], "prediction_sha256"] if name == "forest" else None
            runs.append({"seed": seed, "model": name, **metrics, "correct": int(np.sum(first == y_test)),
                         "rare_recall": classes.loc[classes.label.isin(rare), "recall"].mean(),
                         "fit_seconds": fit_seconds, "predict_seconds": float(np.median(batch_times)),
                         "first_predict_seconds": batch_times[0],
                         "mean_tree_depth": trees.depth.mean(), "mean_tree_leaves": trees.leaves.mean(),
                         "total_leaves": int(trees.leaves.sum()), "mean_root_unique_rows": trees.root_unique_rows.mean(),
                         "prediction_sha256": digest, "historical_forest_sha256": historical_hash})
            log(f"{name:<6s} seed={seed} correct={runs[-1]['correct']:5d}/15000 acc={metrics['accuracy']:.6f} "
                f"Macro-F1={metrics['macro_f1']:.6f} fit={fit_seconds:.6f}s "
                f"predict_median={np.median(batch_times):.6f}s depth={trees.depth.mean():.2f} "
                f"leaves/tree={trees.leaves.mean():.2f}")
            del estimator, tree
        tree_correct = output_predictions[f"tree_s{seed}"] == y_test
        forest_correct = output_predictions[f"forest_s{seed}"] == y_test
        paired.append({"seed": seed, "both_correct": int((forest_correct & tree_correct).sum()),
                       "only_tree_correct": int((~forest_correct & tree_correct).sum()),
                       "only_forest_correct": int((forest_correct & ~tree_correct).sum()),
                       "both_wrong": int((~forest_correct & ~tree_correct).sum())})
    rows = pd.DataFrame(runs)
    for filename, frame in (("runs", rows), ("paired", pd.DataFrame(paired)), ("trees", pd.DataFrame(structure)),
                            ("per_class", pd.concat(class_tables)), ("predict_timing", pd.DataFrame(times)),
                            ("test_predictions", output_predictions)):
        frame.to_csv(output / f"{filename}.csv", index=False)
    cols = ["accuracy", "macro_f1", "correct", "rare_recall", "zero_recall_classes", "fit_seconds", "predict_seconds",
            "mean_tree_depth", "mean_tree_leaves", "total_leaves", "mean_root_unique_rows"]
    mean = rows.groupby("model")[cols].mean()
    std = rows.groupby("model")[cols].std(ddof=1)
    checks = {str(row.seed): row.prediction_sha256 == row.historical_forest_sha256
              for row in rows[rows.model == "forest"].itertuples()}
    summary = {"mean": mean.to_dict(orient="index"), "sample_std": std.to_dict(orient="index"),
               "baseline_hash_matches_course": checks,
               "fit_forest_over_tree": mean.loc["forest", "fit_seconds"] / mean.loc["tree", "fit_seconds"],
               "predict_forest_over_tree": mean.loc["forest", "predict_seconds"] / mean.loc["tree", "predict_seconds"],
               "elapsed_seconds": perf_counter() - started}
    write_json(output / "summary.json", summary)
    log(f"Forest/tree mean times: training={summary['fit_forest_over_tree']:.2f}x, "
        f"prediction={summary['predict_forest_over_tree']:.2f}x; historical B0 hashes={checks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Course run with verified prepared/ inputs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.run_dir, args.output_dir)
