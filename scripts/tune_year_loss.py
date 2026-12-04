"""Compare two training losses for year regression on the fixed course split."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import configure_environment

configure_environment(1, 4)
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.metrics import regression_metrics
from cpu_arxiv.runtime import check_versions, native_thread_status


BASE_TRIAL = "10_03_T4_s42"
LOSSES = ("squared_error", "absolute_error")


def fit_one(params, loss, train_x, train_y, eval_x, eval_y, fit_log):
    model = HistGradientBoostingRegressor(**{**params, "loss": loss})
    with fit_log.open("w", encoding="utf-8") as fp, redirect_stdout(fp):
        start = perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = perf_counter() - start
    times = []
    for i in range(5):
        start = perf_counter()
        current = model.predict(eval_x)
        times.append(perf_counter() - start)
        if i == 0:
            prediction = current
        else:
            np.testing.assert_array_equal(current, prediction)
    metrics = regression_metrics(eval_y, prediction)
    metrics.update(rmse=float(np.sqrt(np.mean((prediction - eval_y) ** 2))),
                   n_iter=model.n_iter_, fit_seconds=fit_seconds,
                   predict_seconds=float(np.median(times)))
    return prediction, metrics, times


def year_table(truth, predictions):
    rows = []
    for year in np.unique(truth):
        keep = truth == year
        row = {"year": int(year), "support": int(keep.sum())}
        for loss, prediction in predictions.items():
            residual = prediction[keep] - year
            row[f"mae_{loss}"] = np.abs(residual).mean()
            row[f"bias_{loss}"] = residual.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def run(args):
    out = args.output_dir
    config = read_json(REPO / "configs/course.json")
    prep = args.run_dir / "prepared"
    spec = next(t for s in config["stages"] for t in s["trials"] if t["id"] == BASE_TRIAL)
    assert spec["parameters"]["loss"] == LOSSES[0]
    protocol = {"written_utc": datetime.now(timezone.utc).isoformat(),
                "baseline": BASE_TRIAL, "course_parameters": spec["parameters"],
                "single_factor": "loss", "levels": LOSSES, "seed": spec["seed"],
                "inner_split": "course 28000 tuning_train / 7000 validation",
                "selection": "Lowest unrounded validation MAE; exact ties retain squared_error.",
                "outer_split": "course 35000 outer_train / 15000 historical outer_test",
                "final_plan": "Evaluate the two prespecified models regardless of validation winner; no retuning.",
                "inputs": "Same 128 raw float32 features, continuous year target, no scaling and no rounding.",
                "early_stopping": "Native 10% of current training rows, seed 42, score=loss, patience 20. "
                                  "Each loss uses its own validation loss scale; the stopping iteration may change.",
                "timing": "Wall-clock seconds: fit once, predict five times on all evaluation rows; "
                          "median per fit, then arithmetic mean across outer repeats. Metrics, load and export excluded.",
                "outer_order": [LOSSES, LOSSES[::-1], LOSSES],
                "years": "Every observed true test year, with support, MAE and signed bias (predicted minus true).",
                "versions": check_versions(config["versions"]),
                "threads": native_thread_status(spec["blas_threads"], spec["openmp_threads"]),
                "source_sha256": file_hash(__file__)}
    write_json(out / "protocol.json", protocol)
    meta = read_json(prep / "summary.json")
    if meta["split_sha256"] != config["expected_split_sha256"] or meta["raw_sha256"] != config["raw_sha256"]:
        raise ValueError("Prepared inputs are not from the course release and split.")
    for name in ("split_ids.npz", "X.npy", "years.npy"):
        if file_hash(prep / name) != meta["artifacts"][name]:
            raise ValueError(f"Unexpected prepared artifact: {name}")
    features = np.load(prep / "X.npy", mmap_mode="r")
    years = np.load(prep / "years.npy", mmap_mode="r")
    data = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id")
    records, batch_times = [], []
    with np.load(prep / "split_ids.npz") as ids, (out / "run.log").open("w", encoding="utf-8") as logfile:
        def log(message):
            print(message, flush=True)
            print(message, file=logfile, flush=True)

        for stage, tr_name, ev_name in [("validation", "tuning_train", "validation"), ("test", "outer_train", "outer_test")]:
            train, evaluation = ids[tr_name], ids[ev_name]
            expect = (28000, 7000) if stage == "validation" else (35000, 15000)
            if (len(train), len(evaluation)) != expect or np.intersect1d(train, evaluation).size:
                raise ValueError("Training and evaluation membership mismatch.")
            train_x, eval_x = features[train], features[evaluation]
            train_y, truth = years[train], years[evaluation]
            predictions = {}
            orders = [LOSSES] if stage == "validation" else protocol["outer_order"]
            for repeat, order in enumerate(orders, 1):
                for position, loss in enumerate(order, 1):
                    tag = f"{stage}_{repeat}_{loss}"
                    pred, metrics, times = fit_one(spec["parameters"], loss, train_x, train_y, eval_x, truth,
                                                   out / f"{tag}_fit.log")
                    if loss in predictions:
                        np.testing.assert_array_equal(predictions[loss], pred)
                    else:
                        predictions[loss] = pred
                    records.append({"stage": stage, "repeat": repeat, "position": position, "loss": loss, **metrics})
                    batch_times.extend({"stage": stage, "repeat": repeat, "loss": loss, "call": i,
                                        "predict_seconds": v} for i, v in enumerate(times, 1))
                    pd.DataFrame(records).to_csv(out / "runs.csv", index=False)
                    log(f"{tag}: n={len(truth)}, rounds={metrics['n_iter']}, MAE={metrics['mae']:.6f} years, "
                        f"RMSE={metrics['rmse']:.6f} years, R2={metrics['r2']:.6f}, fit={metrics['fit_seconds']:.3f}s, "
                        f"predict={metrics['predict_seconds']:.4f}s")
            np.savez_compressed(out / f"{stage}_predictions.npz", node_id=evaluation, truth=truth, **predictions)
            if stage == "validation":
                selected = min(records, key=lambda row: row["mae"])["loss"]
                write_json(out / "selection.json", {"selected_by_validation_mae": selected, "validation_rows": len(truth),
                                                   "decided_utc": datetime.now(timezone.utc).isoformat()})
                log(f"Validation MAE decision: {selected}. Both predeclared rules now enter final evaluation.")
            else:
                summary = pd.DataFrame(records).query("stage=='test'").groupby("loss")[
                    ["mae", "rmse", "r2", "n_iter", "fit_seconds", "predict_seconds"]].mean()
                np.testing.assert_allclose(summary.loc[LOSSES[0], ["mae", "r2"]],
                                           data.loc[BASE_TRIAL, ["mae", "r2"]].astype(float), rtol=0, atol=1e-10)
                historical = {"baseline_course_aggregate_match": True}
                if args.historical_predictions:
                    old = pd.read_csv(args.historical_predictions, float_precision="round_trip").set_index(
                        "node_id", verify_integrity=True).loc[evaluation]
                    np.testing.assert_array_equal(old.true_year, truth)
                    diff = np.max(np.abs(old.predicted_year.to_numpy() - predictions[LOSSES[0]]))
                    if diff > 1e-10:
                        raise ValueError(f"Historical predictions differ by {diff} years.")
                    historical.update(rows_checked=len(truth), max_absolute_prediction_difference_years=diff,
                                      historical_file_sha256=file_hash(args.historical_predictions))
                year_table(truth, predictions).to_csv(out / "by_year.csv", index=False)
                summary.to_csv(out / "test_means.csv")
                result = {"status": "complete", "validation_selection": selected, "new_fits": len(records),
                          "split_sha256": meta["split_sha256"], "historical": historical,
                          "test_means": summary.to_dict(orient="index")}
                write_json(out / "summary.json", result)
                log(f"Final results saved. MAE-based choice from validation: {selected}.")
    pd.DataFrame(batch_times).to_csv(out / "batch_times.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Course run containing the prepared/ directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--historical-predictions", type=Path, help="Optional original Step10 four-thread CSV")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a new or empty output directory.")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    run(args)
