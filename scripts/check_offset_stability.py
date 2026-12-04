"""Check two fixed score offsets on repeated partitions of the original training pool."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import check_versions, configure_environment, native_thread_status

configure_environment(4, 4)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from cpu_arxiv.config import load_config, trials_for
from cpu_arxiv.data import make_splits
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.metrics import classification_metrics, class_weights, prediction_hash


def check_splits(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary_file = out / "summary.json"
    if summary_file.exists() or (out / "metrics.csv").exists():
        raise ValueError("A completed result already exists; use a fresh output directory.")
    started = datetime.now(timezone.utc).isoformat()
    protocol = read_json(args.protocol)
    config = load_config(REPO / "configs/course.json")
    spec = next(trial for trial in trials_for(config, "full") if trial["id"] == protocol["course_trial"])
    params = spec["parameters"]
    if params["random_state"] != protocol["model_seed"] or spec["weight_mode"] != "sqrt":
        raise ValueError("Model parameters do not match the fixed protocol.")
    runtime = check_versions(config["versions"])
    threads = native_thread_status(spec["blas_threads"], spec["openmp_threads"])
    raw = args.data_dir / "raw"
    hashes = {name: file_hash(raw / name) for name in ["node-feat.csv.gz", "node-label.csv.gz"]}
    if any(config["raw_sha256"][name] != val for name, val in hashes.items()):
        raise ValueError("Raw input hash mismatch.")
    y = pd.read_csv(raw / "node-label.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
    _, ids, course_split_hash = make_splits(y, config)
    pool = ids["outer_train"]
    reference_seed = protocol["reference_split_seed"]
    if (len(pool) != 35000 or reference_seed != config["seed"] or
            protocol["split_seeds"][0] != reference_seed):
        raise ValueError("Reference split must be the original course split.")
    X_pool = pd.read_csv(raw / "node-feat.csv.gz", header=None, dtype=np.float32).to_numpy()[pool]
    y_pool = y[pool]
    rows, splits, heldout = [], [], {}
    original_hash = pd.read_csv(REPO / "results/reference/metrics.csv", usecols=["trial_id", "prediction_sha256"]
                                ).set_index("trial_id").at[spec["id"], "prediction_sha256"]
    ref_lambda = None
    for seed in protocol["split_seeds"]:
        tr, va = train_test_split(np.arange(len(pool)), test_size=protocol["validation_fraction"],
                                  stratify=y_pool, random_state=seed)
        if len(tr) != 28000 or len(va) != 7000 or np.intersect1d(tr, va).size:
            raise ValueError("Invalid inner split.")
        if seed == reference_seed and (not np.array_equal(pool[tr], ids["tuning_train"])
                                       or not np.array_equal(pool[va], ids["validation"])):
            raise ValueError("Reference rows or order differ from the historical split.")
        heldout[seed] = va
        y_train, truth = y_pool[tr], y_pool[va]
        scaler = StandardScaler()
        train = scaler.fit_transform(X_pool[tr].astype(np.float64))
        valid = scaler.transform(X_pool[va].astype(np.float64))
        model = LinearSVC(**dict(params, class_weight=class_weights(y_train, "sqrt")))
        start = perf_counter()
        model.fit(train, y_train)
        fit_secs = perf_counter() - start
        if model.n_iter_ >= model.max_iter:
            raise RuntimeError("LinearSVC failed to converge.")
        classes = model.classes_
        if not np.array_equal(classes, np.arange(config["expected_shape"]["classes"])):
            raise ValueError("Missing training classes.")
        counts = np.bincount(y_train, minlength=len(classes))
        rare = np.lexsort((classes, counts))[:protocol["rare_classes"]]
        top2 = np.partition(model.decision_function(train), -2, axis=1)[:, -2:]
        median_gap = float(np.median(top2[:, 1] - top2[:, 0]))
        if not np.isfinite(median_gap) or median_gap <= 0:
            raise ValueError("Relative threshold needs a positive finite training score gap.")
        if seed == reference_seed:
            ref_lambda = protocol["reference_tau"] / median_gap
        taus = {"zero": 0., "fixed_tau": protocol["reference_tau"], "relative_tau": ref_lambda * median_gap}
        log_prior = np.log(counts / len(tr))
        scores = model.decision_function(valid)
        baseline_correct = None
        baseline_recall = None
        for rule in protocol["rules"]:
            tau = taus[rule]
            prediction = classes[np.argmax(scores - tau * log_prior, axis=1)]
            correct = int(np.count_nonzero(prediction == truth))
            metrics, table = classification_metrics(truth, prediction, len(classes))
            if (table.support == 0).any():
                raise ValueError("Validation lacks an expected class.")
            recall = float(table.loc[rare, "recall"].mean())
            if rule == "zero":
                baseline_correct, baseline_recall = correct, recall
                if seed == reference_seed and prediction_hash(pool[va], truth, prediction) != original_hash:
                    raise ValueError("Reference zero-offset predictions do not match historical data.")
            delta, gain = correct - baseline_correct, recall - baseline_recall
            rows.append({"split_seed": seed, "rule": rule, "tau": tau, "lambda_ref": ref_lambda,
                         "training_median_gap": median_gap, "correct": correct, "accuracy": metrics["accuracy"],
                         "macro_f1": metrics["macro_f1"], "rare_recall": recall, "delta_correct": delta,
                         "delta_rare_recall_pp": 100 * gain,
                         "meets_both": rule != "zero" and delta >= -protocol["max_lost_correct"]
                         and gain >= protocol["min_rare_recall_gain"] - 1e-12})
        splits.append({"split_seed": seed, "rare_labels": rare.tolist(), "fit_seconds": fit_secs,
                       "train_size": len(tr), "validation_size": len(va), "training_median_gap": median_gap})
        print(f"inner split {seed}: one shared fit in {fit_secs:.3f} seconds", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    overlap = {f"{left}/{right}": int(np.intersect1d(heldout[left], heldout[right]).size)
               for left in heldout for right in heldout if left < right}
    write_json(summary_file, {"started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
                               "status": "complete", "lambda_ref": ref_lambda, "validation_overlap": overlap,
                               "outer_test_predictions_or_metrics_used": False, "original_baseline_hash_matched": True,
                               "splits": splits, "protocol_sha256": file_hash(args.protocol),
                               "results_sha256": file_hash(out / "metrics.csv"), "script_sha256": file_hash(__file__),
                               "raw_sha256": hashes, "course_split_sha256": course_split_hash,
                               "runtime": runtime, "native_threads": threads})
    print(table[["split_seed", "rule", "tau", "delta_correct", "delta_rare_recall_pp", "meets_both"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    check_splits(parser.parse_args())
