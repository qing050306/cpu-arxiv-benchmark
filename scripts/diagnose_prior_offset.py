"""Replay the two training rules on the original 7K validation split and audit paired changes."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import configure_environment

configure_environment(4, 4)
import numpy as np
import pandas as pd
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.metrics import classification_metrics, prediction_hash

MODELS = {"W0": "18_01_W0_s42", "W_SQRT": "18_02_W_SQRT_s42"}
CLASSES = np.arange(40)
TAU = 0.02


def read_inputs(args):
    if args.step18:
        root = args.step18
        if not args.data_dir:
            raise ValueError("--step18 needs --data-dir pointing to the local arxiv directory")
        with np.load(root / "tuning_indices.npz") as ids:
            val_ids = ids["validation_node_ids"]
            train_ids = ids["training_node_ids"]
        raw_features = args.data_dir / "raw/node-feat.csv.gz"
        if file_hash(raw_features) != read_json(REPO / "configs/course.json")["raw_sha256"][raw_features.name]:
            raise ValueError("Feature file differs from the course release")
        features = pd.read_csv(raw_features, header=None, dtype=np.float32).to_numpy()[val_ids].astype(np.float64)
        truth = pd.read_csv(root / "W0/validation_predictions.csv").set_index("node_id",
                    verify_integrity=True).loc[val_ids, "true_label"].to_numpy()
        counts = pd.read_csv(root / "class_counts.csv").set_index("label").loc[CLASSES, "training"].to_numpy()
        scaler_path = root / "scaler_parameters.npz"
        model_paths = {key: root / key / "linear_parameters.npz" for key in MODELS}
        coef_name = "coefficients"
    else:
        root = args.tuning_run
        prepared = root / "prepared"
        with np.load(prepared / "split_ids.npz") as ids:
            val_ids = ids["validation"]
            train_ids = ids["tuning_train"]
        features = np.load(prepared / "X.npy", mmap_mode="r")[val_ids].astype(np.float64)
        y = np.load(prepared / "y.npy", mmap_mode="r")
        truth = y[val_ids]
        counts = np.bincount(y[train_ids], minlength=len(CLASSES))
        scaler_path = root / "trials" / MODELS["W0"] / "scaler.npz"
        model_paths = {key: root / "trials" / trial / "parameters.npz" for key, trial in MODELS.items()}
        coef_name = "coef"
    if (len(train_ids), len(truth), counts.sum()) != (28000, 7000, 28000) or (counts <= 0).any():
        raise ValueError("Unexpected training counts or split sizes")
    if np.unique(np.r_[train_ids, val_ids]).size != 35000:
        raise ValueError("Duplicate nodes or overlapping splits")
    with np.load(scaler_path) as scale:
        features -= scale["mean"]
        features /= scale["scale"]
    scores, coefficients = {}, {}
    for key, path in model_paths.items():
        with np.load(path) as stored:
            if not np.array_equal(stored["classes"], CLASSES):
                raise ValueError("Unexpected model class order")
            coefficients[key] = stored[coef_name]
            scores[key] = features @ coefficients[key].T + stored["intercept"]
    return val_ids, truth, counts, scores, coefficients


def paired_bootstrap(truth, old, new, rare, repeats=5000, seed=42):
    # Sample joint (old prediction,new prediction) cells within each true class.
    # This keeps the two rules paired and the validation class counts intact.
    rng = np.random.default_rng(seed)
    k = len(CLASSES)
    support = np.bincount(truth, minlength=k)
    pred_n = np.zeros((2, repeats, k), dtype=int)
    correct = np.zeros_like(pred_n)
    for c in CLASSES:
        keep = truth == c
        pairs, frequency = np.unique(k * old[keep] + new[keep], return_counts=True)
        draws = rng.multinomial(support[c], frequency / support[c], size=repeats)
        for rule, labels in enumerate((pairs // k, pairs % k)):
            for label in np.unique(labels):
                totals = draws[:, labels == label].sum(axis=1)
                pred_n[rule, :, label] += totals
                if label == c:
                    correct[rule, :, c] = totals
    precision = np.divide(correct, pred_n, out=np.zeros_like(correct, dtype=float), where=pred_n > 0)
    measures = {
        "accuracy": correct.sum(axis=2) / len(truth),
        "cold_macro_recall": (correct / support)[:, :, rare].mean(axis=2),
        "cold_macro_precision": precision[:, :, rare].mean(axis=2),
        "macro_f1": (2 * correct / (pred_n + support)).mean(axis=2),
    }
    return {name: np.percentile(100 * (values[1] - values[0]), [2.5, 97.5]).tolist()
            for name, values in measures.items()}


def paired_changes(old, new, truth, counts, rare, name):
    _, b = classification_metrics(truth, old, len(CLASSES))
    _, c = classification_metrics(truth, new, len(CLASSES))
    comparison = pd.DataFrame({"comparison": name, "label": CLASSES, "is_cold": np.isin(CLASSES, rare),
                               "training_count": counts, "support": b.support})
    for metric in ("precision", "recall", "f1"):
        comparison["old_" + metric] = b[metric]
        comparison["new_" + metric] = c[metric]
        comparison[metric + "_change_pp"] = 100 * (c[metric] - b[metric])
    old_ok, new_ok = old == truth, new == truth
    fixed = np.bincount(truth[~old_ok & new_ok], minlength=len(CLASSES))
    lost = np.bincount(truth[old_ok & ~new_ok], minlength=len(CLASSES))
    net = fixed - lost
    comparison["fixed"], comparison["lost"], comparison["net_correct"] = fixed, lost, net
    if net.sum() != new_ok.sum() - old_ok.sum():
        raise ValueError("Paired counts failed to reconcile")
    changed = old != new
    group = np.where(np.isin(CLASSES, rare), "cold10", "other30")
    transitions = pd.DataFrame({"true_group": group[truth[changed]], "old_prediction_group": group[old[changed]],
                               "new_prediction_group": group[new[changed]], "old_correct": old_ok[changed],
                               "new_correct": new_ok[changed]}).value_counts(sort=False).rename("papers").reset_index()
    transitions.insert(0, "comparison", name)
    summary = {"fixed": fixed.sum(), "lost": lost.sum(), "changed_labels": changed.sum(),
               "both_wrong_changed": (changed & ~old_ok & ~new_ok).sum(), "net_correct": net.sum(),
               "cold_fixed": fixed[rare].sum(), "cold_lost": lost[rare].sum(), "cold_net": net[rare].sum(),
               "other_fixed": fixed.sum() - fixed[rare].sum(), "other_lost": lost.sum() - lost[rare].sum(),
               "other_net": net.sum() - net[rare].sum(),
               "cold_improved": int((net[rare] > 0).sum()), "cold_equal": int((net[rare] == 0).sum()),
               "cold_worse": int((net[rare] < 0).sum()),
               "bootstrap_change_pp_ci95": paired_bootstrap(truth, old, new, rare)}
    return comparison, transitions, summary


def run(args):
    started = perf_counter()
    val_ids, truth, counts, scores, coefficients = read_inputs(args)
    rare = np.lexsort((CLASSES, counts))[:10]
    reference = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id")
    log_prior = np.log(counts / counts.sum())
    conditions = {}
    rows = []
    for key, raw_scores in scores.items():
        for tau in (0., TAU):
            pred = (raw_scores - tau * log_prior).argmax(axis=1)
            if tau == 0 and prediction_hash(val_ids, truth, pred) != reference.loc[MODELS[key], "prediction_sha256"]:
                raise ValueError("Zero offset differs from original per-paper prediction fingerprint")
            conditions[key, tau] = pred
            metrics, detail = classification_metrics(truth, pred, len(CLASSES))
            rows.append({"model": key, "tau": tau, "correct": (pred == truth).sum(), "accuracy": metrics["accuracy"],
                         "macro_f1": metrics["macro_f1"], "cold_macro_recall": detail.loc[rare, "recall"].mean(),
                         "cold_macro_precision": detail.loc[rare, "precision"].mean(),
                         "cold_correct": np.isin(truth[pred == truth], rare).sum()})
    audits = [("training_weight", ("W0", 0.), ("W_SQRT", 0.)),
              ("post_offset", ("W_SQRT", 0.), ("W_SQRT", TAU))]
    tables, groups, pairs = [], [], {}
    for name, baseline, candidate in audits:
        table, group_counts, measures = paired_changes(conditions[baseline], conditions[candidate],
                                                        truth, counts, rare, name)
        tables.append(table)
        groups.append(group_counts)
        pairs[name] = measures
    # Each pair of multiclass scores has normal w_i - w_j. Adding class constants
    # keeps all these directions fixed. Retraining can rotate them.
    i, j = np.triu_indices(len(CLASSES), 1)
    d0 = coefficients["W0"][i] - coefficients["W0"][j]
    d1 = coefficients["W_SQRT"][i] - coefficients["W_SQRT"][j]
    cosine = np.sum(d0 * d1, axis=1) / (np.linalg.norm(d0, axis=1) * np.linalg.norm(d1, axis=1))
    degrees = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    changed = conditions["W_SQRT", 0.] != conditions["W_SQRT", TAU]
    if (counts[conditions["W_SQRT", TAU][changed]] >= counts[conditions["W_SQRT", 0.][changed]]).any():
        raise ValueError("A positive prior offset shifted a label toward an equally or more frequent class")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "four_conditions.csv", index=False)
    pd.concat(tables).to_csv(out / "per_class_changes.csv", index=False)
    pd.concat(groups).to_csv(out / "changed_prediction_directions.csv", index=False)
    summary = {"utc": datetime.now(timezone.utc).isoformat(), "script_sha256": file_hash(__file__),
               "input": "original step18" if args.step18 else "portable tuning run", "validation_rows": len(truth),
               "train_rows": counts.sum(), "training_fits": 0, "outer_test_evaluated": False,
               "historical_zero_offset_fingerprints_match": True, "cold_labels": rare,
               "cold_validation_support": np.isin(truth, rare).sum(), "paired_comparisons": pairs,
               "four_conditions": rows, "training_pairwise_normal_angles_degrees": {
                   "pairs": len(degrees), "min": degrees.min(), "median": np.median(degrees), "max": degrees.max()},
               "stratified_paired_bootstrap": {"replicates": 5000, "seed": 42, "unit": "paper within true class",
                   "scope": "Percentile intervals for fixed predictions on the previously used validation split; exclude tuning and retraining uncertainty. A singleton stratum cannot vary within this bootstrap."},
               "elapsed_seconds_before_output": perf_counter() - started}
    write_json(out / "summary.json", summary)
    print(pd.DataFrame(rows).to_string(index=False))
    paired = pairs["post_offset"]
    print(f"28K train / 7K validation / no new fits / no outer-test evaluation")
    print(f"SQRT + tau=.02: labels changed={paired['changed_labels']}, fixed={paired['fixed']}, lost={paired['lost']}")
    print(f"Net correct by true group: cold10 {paired['cold_net']:+}, other30 {paired['other_net']:+}")
    print(f"Rare recall delta 95% paired interval (pp): {paired['bootstrap_change_pp_ci95']['cold_macro_recall']}")
    print(f"Accuracy delta 95% paired interval (pp): {paired['bootstrap_change_pp_ci95']['accuracy']}")
    print(f"Median change in pairwise normal direction after training with weights: {np.median(degrees):.3f} deg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--step18", type=Path, help="Historical step18 directory (also supply --data-dir)")
    source.add_argument("--tuning-run", type=Path, help="Completed 'cpu_arxiv run --profile tuning' directory")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
