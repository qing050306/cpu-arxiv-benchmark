"""Refit the course's sqrt-weighted LinearSVC and evaluate a frozen score offset."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import check_versions, configure_environment, native_thread_status

configure_environment(4, 4)
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from cpu_arxiv.config import load_config, trials_for
from cpu_arxiv.data import make_splits
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.metrics import class_weights, classification_metrics, prediction_hash


def choose_tau(sweep, protocol):
    baseline = sweep.loc[sweep.tau == 0].iloc[0]
    eligible = sweep.loc[
        (sweep.tau > 0)
        & (sweep.correct >= baseline.correct - protocol["max_validation_correct_loss"])
        & (sweep.rare_recall >= baseline.rare_recall + protocol["min_rare_recall_gain"] - 1e-12)
    ]
    ranked = eligible.sort_values(["rare_recall", "macro_f1", "correct", "tau"],
                                  ascending=[False, False, False, True])
    candidates = ranked.tau.tolist()
    return (float(candidates[0]) if candidates else protocol["fallback_tau"]), candidates


def frozen_choice(directory, protocol, fingerprints):
    record = read_json(directory / "summary.json")
    if record["stage"] != "validation" or record["status"] != "complete":
        raise ValueError("Final evaluation needs a completed validation stage.")
    if record["fingerprints"] != fingerprints or record["sweep_sha256"] != file_hash(directory / "sweep.csv"):
        raise ValueError("Validation data, configuration, protocol, runner or sweep changed.")
    sweep = pd.read_csv(directory / "sweep.csv", float_precision="round_trip")
    if sweep.tau.tolist() != protocol["grid"]:
        raise ValueError("Validation did not complete the prespecified grid.")
    selected, _ = choose_tau(sweep, protocol)
    if selected != record["selected_tau"]:
        raise ValueError("Validation selection differs from its recorded decision.")
    return selected


def label_scores(scores, classes, offset):
    adjusted = scores if offset is None else scores + offset
    return classes[adjusted.argmax(axis=1)]


def run(args, out):
    start = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cfg_path = REPO / "configs/course.json"
    config = load_config(cfg_path)
    protocol = read_json(args.protocol)
    if protocol["selection_order"] != ["rare_recall_desc", "macro_f1_desc", "correct_desc", "tau_asc"]:
        raise ValueError("Unsupported selection order.")
    if protocol["baseline_tau"] != 0 or protocol["fallback_tau"] != 0:
        raise ValueError("This design uses zero as both baseline and fallback.")
    validation = args.stage == "validation"
    spec_id = "18_02_W_SQRT_s42" if validation else "22_03_SVC_SQRT_s42"
    spec = next(t for t in trials_for(config, "full") if t["id"] == spec_id)
    raw = args.data_dir / "raw"
    raw_files = ["node-feat.csv.gz", "node-label.csv.gz"]
    hashes = {name: file_hash(raw / name) for name in raw_files}
    if any(hashes[name] != config["raw_sha256"][name] for name in raw_files):
        raise ValueError("Raw files differ from the course dataset.")
    fingerprints = {"protocol": file_hash(args.protocol), "config": file_hash(cfg_path),
                    "runner": file_hash(__file__), "raw": hashes}
    if validation:
        selected = None
        taus = protocol["grid"]
    else:
        selected = frozen_choice(args.validation_dir, protocol, fingerprints)
        taus = [0.0, selected or protocol["diagnostic_tau_if_rejected"]]
    runtime = check_versions(config["versions"])
    threads = native_thread_status(spec["blas_threads"], spec["openmp_threads"])
    # Regenerate the historical stratified split and verify its hash. No outer-test
    # predictions or metrics participate in model fitting or validation selection.
    y = pd.read_csv(raw / "node-label.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
    _, ids, split_hash = make_splits(y, config)
    train_idx = ids["tuning_train" if validation else "outer_train"]
    eval_idx = ids["validation" if validation else "outer_test"]
    y_train, truth = y[train_idx], y[eval_idx]
    if (len(y_train), len(truth)) != (protocol[args.stage + "_train_size"], protocol[args.stage + "_size"]):
        raise ValueError("Unexpected split sizes.")
    features = pd.read_csv(raw / "node-feat.csv.gz", header=None, dtype=np.float32).to_numpy()
    scale_start = perf_counter()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_idx].astype(np.float64))
    x_eval = scaler.transform(features[eval_idx].astype(np.float64))
    scale_seconds = perf_counter() - scale_start
    del features
    params = dict(spec["parameters"])
    params["class_weight"] = class_weights(y_train, "sqrt")
    model = LinearSVC(**params)
    print(f"stage={args.stage} train={len(y_train)} evaluate={len(truth)} fit=1", flush=True)
    fit_start = perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = perf_counter() - fit_start
    if model.n_iter_ >= model.max_iter:
        raise RuntimeError("Model reached its iteration limit.")
    classes = model.classes_
    counts = np.bincount(y_train, minlength=len(classes))
    if not np.array_equal(classes, np.arange(config["expected_shape"]["classes"])) or min(counts) == 0:
        raise ValueError("Missing training classes or unexpected class order.")
    rare = np.lexsort((classes, counts))[:protocol["rare_class_count"]]
    log_prior = np.log(counts / counts.sum())
    score_start = perf_counter()
    scores = model.decision_function(x_eval)
    score_seconds = perf_counter() - score_start
    baseline = label_scores(scores, classes, None)
    baseline_hash = prediction_hash(eval_idx, truth, baseline)
    reference = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id").loc[spec_id]
    if baseline_hash != reference["prediction_sha256"]:
        raise ValueError("Zero-offset predictions do not match the original trial.")
    tables, rows = [], []
    offsets = {tau: (-tau * log_prior if tau else None) for tau in taus}
    for tau, offset in offsets.items():
        apply_start = perf_counter()
        pred = label_scores(scores, classes, offset)
        apply_seconds = perf_counter() - apply_start
        metrics, table = classification_metrics(truth, pred, len(classes))
        table["tau"] = tau
        table["training_count"] = counts
        table["rare"] = table.label.isin(rare)
        correct = pred == truth
        table["tp"] = np.bincount(truth[correct], minlength=len(classes))
        table["fixed_vs_baseline"] = np.bincount(truth[correct & (baseline != truth)], minlength=len(classes))
        table["lost_vs_baseline"] = np.bincount(truth[~correct & (baseline == truth)], minlength=len(classes))
        if (table.support == 0).any():
            raise ValueError("Evaluation split lacks support for one or more classes.")
        rows.append({"tau": tau, "correct": int(correct.sum()), "accuracy": metrics["accuracy"],
                     "macro_f1": metrics["macro_f1"], "rare_recall": table.loc[table.rare, "recall"].mean(),
                     "apply_seconds": apply_seconds})
        tables.append(table)
    # Rotate measurement order across rounds, post-warmup. Every timed call
    # independently computes the scores and chooses the winning class.
    repeats = 12
    samples = []
    for round_idx in range(repeats):
        for tau in taus[round_idx % len(taus):] + taus[:round_idx % len(taus)]:
            before = perf_counter()
            label_scores(model.decision_function(x_eval), classes, offsets[tau])
            samples.append({"round": round_idx + 1, "tau": tau, "predict_seconds": perf_counter() - before})
    timing = pd.DataFrame(samples)
    timing.to_csv(out / "timing.csv", index=False)
    sweep = pd.DataFrame(rows)
    medians = timing.groupby("tau").predict_seconds.median()
    sweep["predict_seconds_median"] = sweep.tau.map(medians)
    sweep.to_csv(out / "sweep.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(out / "per_class.csv", index=False)
    if validation:
        selected, eligible = choose_tau(sweep, protocol)
    else:
        eligible = None
    summary = {"stage": args.stage, "status": "complete", "started_utc": started,
               "selected_tau": selected, "evaluated_tau": taus, "eligible_validation_taus": eligible,
               "final_diagnostic_only": not validation and selected == 0,
               "validation_summary_sha256": None if validation else file_hash(args.validation_dir / "summary.json"),
               "fingerprints": fingerprints, "sweep_sha256": file_hash(out / "sweep.csv"),
               "split_sha256": split_hash, "zero_offset_prediction_sha256": baseline_hash,
               "zero_offset_matches_historical": True, "historical_reference_trial": spec_id,
               "train_size": len(y_train), "evaluation_size": len(truth), "rare_labels": rare.tolist(),
               "fit_calls": 1, "fit_seconds": fit_seconds, "score_seconds": score_seconds,
               "standardization_seconds": scale_seconds, "timed_prediction_rounds": repeats,
               "timing_scope": "fit: shared estimator.fit. score: initial decision_function. apply: cached scores to labels. predict: decision_function + rule on standardized evaluation features.",
               "elapsed_seconds_before_summary": perf_counter() - start, "model_parameters": params,
               "solver_iterations": model.n_iter_, "runtime": runtime, "cpu": platform.processor(),
               "native_threads": threads, "interpreter": sys.executable}
    write_json(out / "summary.json", summary)
    print(sweep[["tau", "correct", "accuracy", "macro_f1", "rare_recall"]].to_string(index=False))
    print(f"selected_tau={selected:g} historical_baseline_match=True fit_seconds={fit_seconds:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["validation", "final"])
    for name in ("data-dir", "output-dir", "protocol"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    args = parser.parse_args()
    if (args.stage == "final") != bool(args.validation_dir):
        parser.error("Supply --validation-dir only for final evaluation.")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Use a new output directory to preserve the previous measurement.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Create beside the final directory so the published results inherit its normal access.
    staging = output.with_name(f".{output.name}.{uuid4().hex}.partial")
    staging.mkdir()
    print(f"Staging results in {staging}", flush=True)
    run(args, staging)
    os.rename(staging, output)
    print(output)


if __name__ == "__main__":
    main()
