"""Compare fixed 128D and PCA-64 features for the original weighted LinearSVC."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import check_versions, configure_environment, native_thread_status

configure_environment(4, 4)
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from cpu_arxiv.config import load_config, trials_for
from cpu_arxiv.data import make_splits
from cpu_arxiv.io import file_hash, write_json
from cpu_arxiv.metrics import class_weights, classification_metrics, prediction_hash

TRIAL = "22_03_SVC_SQRT_s42"
ORDERS = [(128, 64), (64, 128), (128, 64)]


def load_features(data_dir, config):
    raw = data_dir / "raw"
    for name in ("node-feat.csv.gz", "node-label.csv.gz"):
        if file_hash(raw / name) != config["raw_sha256"][name]:
            raise ValueError(f"Unexpected source file: {name}")
    y = pd.read_csv(raw / "node-label.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
    _, splits, digest = make_splits(y, config)
    features = pd.read_csv(raw / "node-feat.csv.gz", header=None, dtype=np.float32).to_numpy()
    train, test = splits["outer_train"], splits["outer_test"]
    return features[train], y[train], features[test], y[test], test, digest


def measure(features, y, evaluation, parameters, dimensions):
    # These boundaries cover one complete fit and one batch prediction, using fresh transforms.
    start = perf_counter()
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(features.astype(np.float64))
    scaled = perf_counter()
    pca = None
    if dimensions == 64:
        pca = PCA(n_components=64, svd_solver="full", whiten=False)
        train_scaled = pca.fit_transform(train_scaled)
    projected = perf_counter() if pca is not None else scaled
    weights = class_weights(y, "sqrt")
    estimator = LinearSVC(**{**parameters, "class_weight": weights})
    ready = perf_counter()
    estimator.fit(train_scaled, y)
    trained = perf_counter()
    test_scaled = scaler.transform(evaluation.astype(np.float64))
    test_ready = perf_counter()
    if pca is not None:
        test_scaled = pca.transform(test_scaled)
    test_projected = perf_counter() if pca is not None else test_ready
    predicted = estimator.predict(test_scaled)
    end = perf_counter()

    if scaler.n_samples_seen_ != len(y) or (pca is not None and pca.n_samples_ != len(y)):
        raise AssertionError("Transform was not fitted on the complete training split.")
    if estimator.n_iter_ >= estimator.max_iter:
        raise RuntimeError("LinearSVC reached its iteration limit.")
    timing = {
        "train_scale_s": scaled - start, "train_pca_s": projected - scaled,
        "train_weights_setup_s": ready - projected, "train_preprocess_s": ready - start,
        "classifier_fit_s": trained - ready, "train_pipeline_s": trained - start,
        "test_scale_s": test_ready - trained, "test_pca_s": test_projected - test_ready,
        "test_preprocess_s": test_projected - trained, "classifier_predict_s": end - test_projected,
        "prediction_pipeline_s": end - trained, "total_pipeline_s": end - start,
    }
    return predicted, pca, weights, int(estimator.n_iter_), timing


def run(data_dir, out):
    start = perf_counter()
    config_path = REPO / "configs/course.json"
    config = load_config(config_path)
    spec = next(t for t in trials_for(config, "full") if t["id"] == TRIAL)
    historical = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id").loc[TRIAL]
    runtime = check_versions(config["versions"])
    pools = native_thread_status(spec["blas_threads"], spec["openmp_threads"])
    protocol = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "source_trial": TRIAL,
        "source_config_sha256": file_hash(config_path), "script_sha256": file_hash(__file__),
        "split": "historical outer split (35000 train / 15000 test); dimensions fixed before evaluation",
        "orders": ORDERS, "source_svc_parameters": spec["parameters"], "weight_mode": spec["weight_mode"],
        "standardization": "StandardScaler on float64 training features only; apply stored transform to test",
        "pca": {"n_components": 64, "svd_solver": "full", "whiten": False, "fit_set": "outer_train"},
        "class_group": "smallest 10 by current training count, ascending label to break ties",
        "timing": "Wall seconds. Total = train preprocessing, classifier fit, test preprocessing and classifier predict. Train preprocessing includes current-label weight calculation and estimator setup. Shared loading, hashing, metrics and logging are outside this total.",
        "runtime": runtime, "native_threads": pools, "processor": platform.processor(),
    }
    if spec["weight_mode"] != "sqrt":
        raise ValueError("Expected the original normalized square-root weight rule.")
    write_json(out / "protocol.json", protocol)
    load_start = perf_counter()
    X, y, X_test, truth, ids, digest = load_features(data_dir, config)
    load_seconds = perf_counter() - load_start
    if X.shape != (35000, 128) or X_test.shape != (15000, 128):
        raise ValueError("Unexpected training or evaluation dimensions.")
    counts = np.bincount(y, minlength=40)
    rare = np.lexsort((np.arange(len(counts)), counts))[:10]
    rows, per_class, fingerprints = [], [], {}
    with (out / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        def record(message):
            print(message, flush=True)
            print(message, file=log)

        record(f"Split train={len(y)} test={len(truth)} seed={spec['seed']} native threads=4")
        record(f"Cold 10 labels (in ascending frequency order): {rare.tolist()}")
        for repeat, order in enumerate(ORDERS, 1):
            for position, dims in enumerate(order, 1):
                pred, pca, weights, n_iter, times = measure(X, y, X_test, spec["parameters"], dims)
                fingerprint = prediction_hash(ids, truth, pred)
                if dims == 128 and fingerprint != historical.prediction_sha256:
                    raise RuntimeError("Original 128D predictions disagree with the course reference.")
                if dims in fingerprints and fingerprints[dims] != fingerprint:
                    raise RuntimeError("Repeated run produced different predictions.")
                fingerprints[dims] = fingerprint
                metrics, table = classification_metrics(truth, pred, len(counts))
                table["train_count"] = counts
                table["cold"] = table.label.isin(rare)
                table["correct"] = np.bincount(truth[truth == pred], minlength=len(counts))
                table["dimension"] = dims
                table["class_weight"] = table.label.map(weights)
                cold = table[table.cold]
                variance = float(pca.explained_variance_ratio_.sum()) if pca is not None else None
                row = {"repeat": repeat, "position": position, "dimension": dims, "n_iter": n_iter,
                       "correct": int((pred == truth).sum()), "accuracy": metrics["accuracy"],
                       "macro_f1": metrics["macro_f1"], "cold_recall": float(cold.recall.mean()),
                       "cold_correct": int(cold.correct.sum()), "cold_support": int(cold.support.sum()),
                       "pca_cumulative_variance": variance, "prediction_sha256": fingerprint, **times}
                rows.append(row)
                pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
                if repeat == 1:
                    np.savez_compressed(out / f"predictions_{dims}.npz", node_id=ids,
                                        truth=truth, prediction=pred)
                    per_class.append(table)
                    if pca is not None:
                        pd.DataFrame({"component": np.arange(1, 65), "variance_ratio": pca.explained_variance_ratio_,
                                      "cumulative_ratio": pca.explained_variance_ratio_.cumsum()}).to_csv(out / "pca_variance.csv", index=False)
                record(f"round={repeat} position={position} dimensions={dims} correct={row['correct']} "
                       f"macroF1={row['macro_f1']:.6f} cold={row['cold_correct']}/{row['cold_support']} "
                       f"cold_recall={row['cold_recall']:.6f} fit={times['classifier_fit_s']:.3f}s "
                       f"total={times['total_pipeline_s']:.3f}s")
        frame = pd.DataFrame(rows)
        time_fields = list(times)
        grouped = frame.groupby("dimension", sort=False)
        quality = grouped[["correct", "accuracy", "macro_f1", "cold_recall", "cold_correct", "cold_support",
                           "pca_cumulative_variance"]].first()
        summary = quality.join(grouped[time_fields].mean().add_suffix("_mean"))
        summary.to_csv(out / "condition_summary.csv")
        classes = pd.concat(per_class, ignore_index=True)
        classes.to_csv(out / "per_class.csv", index=False)
        cold_report = classes[classes.cold].pivot(index="label", columns="dimension", values=["correct", "recall"])
        cold_report.columns = [f"{stat}_{dimension}" for stat, dimension in cold_report.columns]
        cold_report = classes[classes.cold & (classes.dimension == 128)].set_index("label")[["train_count", "support", "class_weight"]].join(cold_report)
        cold_report["delta_correct"] = cold_report["correct_64"] - cold_report["correct_128"]
        cold_report["delta_recall_pp"] = 100 * (cold_report["recall_64"] - cold_report["recall_128"])
        cold_report.sort_values(["train_count", "label"]).to_csv(out / "cold_classes.csv")
        record(f"PCA-64 cumulative explained variance = {summary.loc[64, 'pca_cumulative_variance']:.9f}")
        record(f"Mean pipeline seconds: 128D={summary.loc[128, 'total_pipeline_s_mean']:.6f} "
               f"64D={summary.loc[64, 'total_pipeline_s_mean']:.6f}")
    write_json(out / "summary.json", {
        "status": "complete", "original_predictions_match_reference": True, "split_sha256": digest,
        "raw_sha256": {key: config["raw_sha256"][key] for key in ("node-feat.csv.gz", "node-label.csv.gz")},
        "prediction_hashes": fingerprints, "cold_labels": rare, "fit_count": len(rows),
        "shared_load_and_hash_wall_s": load_seconds, "wall_time_before_final_summary_s": perf_counter() - start,
        "conditions": summary.reset_index().to_dict("records"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Local arxiv directory containing raw/")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a new or empty output directory to retain the earlier run.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args.data_dir, args.output_dir)
