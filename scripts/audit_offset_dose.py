"""Check signed class movements and match movement counts on the original validation set."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from diagnose_prior_offset import (CLASSES, MODELS, REPO, TAU, classification_metrics, file_hash,
                                   np, paired_bootstrap, pd, prediction_hash, read_inputs,
                                   read_json, write_json)


def first_switch(scores, log_prior):
    """Return the first crossing of each winning score with any strictly rarer competitor."""
    winners = scores.argmax(axis=1)
    gaps = scores[np.arange(len(scores)), winners, None] - scores
    prior_diff = log_prior[winners, None] - log_prior[None, :]
    crossings = np.full_like(scores, np.inf)
    np.divide(gaps, prior_diff, where=prior_diff > 0, out=crossings)
    return crossings.min(axis=1)


def match_movement_count(scores, log_prior, thresholds, target):
    # Counts between consecutive crossings are constant. A tied block of
    # crossings can have an intermediate count exactly at its boundary.
    ordered = np.sort(thresholds[np.isfinite(thresholds)])
    if not len(ordered) or target == 0:
        return 0., 0, [0., float(ordered[0]) if len(ordered) else None]
    distinct = np.unique(ordered)
    pivot = ordered[min(target, len(ordered)) - 1]
    k = np.searchsorted(distinct, pivot)
    left = distinct[k - 1] if k else 0.
    right = distinct[k + 1] if k + 1 < len(distinct) else None
    after = (pivot + right) / 2 if right is not None else pivot + max(1., abs(pivot))
    candidates = [((pivot + left) / 2, [left, pivot]), (after, [pivot, right]),
                  (pivot, [pivot, pivot])]
    winners = scores.argmax(axis=1)
    options = []
    for tau, interval in candidates:
        changed = int(np.count_nonzero((scores - tau * log_prior).argmax(axis=1) != winners))
        # Prefer an interior point over an exact tie for the same difference;
        # then the smaller dose if two movement counts are equally close.
        options.append((abs(changed - target), interval[0] == interval[1], tau, changed, interval))
    _, _, tau, changed, interval = min(options)
    return float(tau), changed, interval


def weights_used(args, counts):
    params = {}
    for name, trial in MODELS.items():
        if args.step18:
            record = read_json(args.step18 / name / "result.json")["parameters"]
        else:
            record = read_json(args.tuning_run / "trials" / trial / "result.json")["resolved_parameters"]
        params[name] = record
    if params["W0"]["class_weight"] is not None:
        raise ValueError("A must be the original unweighted model")
    weights = np.array([params["W_SQRT"]["class_weight"][str(c)] for c in CLASSES])
    expected = np.sqrt(counts.sum() / (len(counts) * counts))
    expected /= np.average(expected, weights=counts)
    np.testing.assert_allclose(weights, expected, rtol=1e-13, atol=0)
    if params["W_SQRT"]["C"] != params["W0"]["C"]:
        raise ValueError("The compared C values differ")
    return {"same_C": params["W0"]["C"], "sample_weighted_mean": np.average(weights, weights=counts),
            "unweighted_class_mean": weights.mean(), "min": weights.min(), "max": weights.max(),
            "sourced_from": "saved fitted estimator parameter records"}


def run(args):
    start = perf_counter()
    ids, y, counts, scores, _ = read_inputs(args)
    log_prior = np.log(counts / counts.sum())
    rare = np.lexsort((CLASSES, counts))[:10]
    reference = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id")
    baseline = {k: s.argmax(axis=1) for k, s in scores.items()}
    thresholds = {k: first_switch(s, log_prior) for k, s in scores.items()}
    for k in MODELS:
        if prediction_hash(ids, y, baseline[k]) != reference.loc[MODELS[k], "prediction_sha256"]:
            raise ValueError(f"{k} zero-offset SHA differs from the historical run")
    b_pred = (scores["W_SQRT"] - TAU * log_prior).argmax(axis=1)
    target = int(np.count_nonzero(b_pred != baseline["W_SQRT"]))
    tau_a, matched, interval = match_movement_count(scores["W0"], log_prior, thresholds["W0"], target)
    margins, intervals, rows, predictions = {}, {}, [], {}
    for k, raw in scores.items():
        ordered = np.partition(raw, -2, axis=1)[:, -2:]
        gap = ordered[:, 1] - ordered[:, 0]
        margins[k] = {f"p{q}": float(np.percentile(gap, q)) for q in (10, 25, 50, 75, 90)}
        margins[k].update({"zero_margin_rows": int((gap == 0).sum()),
                           "infinite_first_switch_rows": int(np.isinf(thresholds[k]).sum())})
    for label, k, tau in [("A0", "W0", 0.), ("B0", "W_SQRT", 0.), ("A_fixed", "W0", TAU),
                          ("B_fixed", "W_SQRT", TAU), ("A_matched", "W0", tau_a)]:
        pred = (scores[k] - tau * log_prior).argmax(axis=1)
        predictions[label] = pred
        old = baseline[k]
        changed = pred != old
        crosses = tau > thresholds[k]
        # Equality can keep or switch the old class according to index order.
        close = np.isclose(thresholds[k], tau, rtol=1e-12, atol=1e-14)
        if ((crosses != changed) & ~close).any():
            raise ValueError("A first-crossing threshold disagrees away from floating-point ties")
        if (changed & (counts[pred] >= counts[old])).any():
            raise ValueError("Positive offset switched a label in the wrong prior direction")
        baseline_ok, ok = old == y, pred == y
        _, detail = classification_metrics(y, pred, len(counts))
        extreme = {f"{group}_recall": detail.loc[CLASSES[counts == n], "recall"].mean()
                   for group, n in [("rarest", counts.min()), ("most_frequent", counts.max())]}
        row = {"condition": label, "tau": tau, "correct": int(ok.sum()), "accuracy": ok.mean(),
               "macro_f1": detail.f1.mean(), "cold_macro_recall": detail.loc[rare, "recall"].mean(),
               "cold_macro_precision": detail.loc[rare, "precision"].mean(),
               "moved": changed.sum(), "moved_fraction": changed.mean(),
               "to_rarer": (changed & (counts[pred] < counts[old])).sum(),
               "to_more_frequent": (changed & (counts[pred] > counts[old])).sum(),
               "fixed": (~baseline_ok & ok).sum(), "lost": (baseline_ok & ~ok).sum(),
               "both_wrong_changed": (changed & ~baseline_ok & ~ok).sum(),
               "threshold_near_equal": close.sum(),
               "threshold_equality_changed": (close & changed).sum(), **extreme}
        if tau:
            intervals[label] = paired_bootstrap(y, old, pred, rare)
        rows.append(row)
    if rows[-1]["moved"] != matched:
        raise ValueError("Movement-rate matching failed its replay")
    a_matched = predictions["A_matched"]
    b0 = predictions["B0"]
    a_only_correct = int(((a_matched == y) & (b0 != y)).sum())
    b_only_correct = int(((a_matched != y) & (b0 == y)).sum())
    head_to_head = {
        "A_matched_only_correct": a_only_correct, "B0_only_correct": b_only_correct,
        "A_matched_minus_B0_correct": a_only_correct - b_only_correct,
        "changed_both_wrong": int(((a_matched != b0) & (a_matched != y) & (b0 != y)).sum()),
        "A_matched_minus_B0_change_pp_ci95": paired_bootstrap(y, b0, a_matched, rare),
    }
    rare_extrema = {group: [{"class_id": c, "training": counts[c], "validation": (y == c).sum()}
                            for c in CLASSES[counts == n]]
                    for group, n in [("rarest", counts.min()), ("most_frequent", counts.max())]}
    summary = {"utc": datetime.now(timezone.utc).isoformat(), "script_sha256": file_hash(__file__),
               "validation_size": len(y), "new_fits": 0, "outer_test_evaluated": False,
               "input_mode": "step18" if args.step18 else "tuning_run",
               "validation_prediction_sha256": {name: prediction_hash(ids, y, pred)
                                                for name, pred in predictions.items()},
               "match_target_B_changed": target, "matched_A_changed": matched, "A_matched_tau": tau_a,
               "A_tau_plateau_bounds": interval, "matching_used_validation_labels": False,
               "top1_minus_top2_gap": margins, "B_weight_audit": weights_used(args, counts),
               "tie_policy": "smallest class index for exact argmax ties; no rarer competitor yields infinity",
               "rare_extrema": rare_extrema, "bootstrap_change_pp_ci95_within_same_model": intervals,
               "A_matched_vs_B0": head_to_head,
               "bootstrap_scope": "5000 paired true-class stratified draws; conditional on this used validation set",
               "elapsed_seconds_before_write": perf_counter() - start}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "models.csv", index=False)
    write_json(args.output_dir / "summary.json", summary)
    print(pd.DataFrame(rows)[["condition", "tau", "moved", "fixed", "lost", "correct", "cold_macro_recall", "macro_f1"]].to_string(index=False))
    print(f"matched movement count: A={matched} B={target}; outer test evaluated=False")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--step18", type=Path)
    source.add_argument("--tuning-run", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
