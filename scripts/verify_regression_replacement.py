"""复核课堂四路 CPU 的两个年份回归器，运行时不训练模型或生成逐篇输出。"""

import argparse
import csv
import json
import math
from pathlib import Path


RF = "outputs/step09_rf_regression_baseline/20261102T164252071873Z"
HGB = "outputs/step10_hgbr_baseline/20261102T165714195789Z"
SPLIT = "outputs/step04_preprocessing/20261102T155449747985Z/summary.json"
BANDS = ((1993, 2009), (2010, 2014), (2015, 2017), (2018, 2020))


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def get_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def score(years, predictions):
    errors = [prediction - year for year, prediction in zip(years, predictions)]
    if not errors or not all(math.isfinite(error) for error in errors):
        raise ValueError("Empty group or non-finite prediction")
    mean_year = math.fsum(years) / len(years)
    sst = math.fsum((year - mean_year) ** 2 for year in years)
    sse = math.fsum(error ** 2 for error in errors)
    return {
        "n": len(years),
        "mae_years": math.fsum(abs(error) for error in errors) / len(years),
        "rmse_years": math.sqrt(sse / len(years)),
        "r2_within_group": 1 - sse / sst if sst else None,
        "mean_prediction_minus_true_years": math.fsum(errors) / len(years),
    }


def read_model(root, run, prediction_file, parallel_key):
    folder = root / run
    summary = get_json(folder / "summary.json")
    measures = [r for r in get_rows(folder / "metrics.csv") if r[parallel_key] == "4"]
    if len(measures) != 1 or measures[0]["seed"] != "42":
        raise ValueError(f"Missing unique four-way result for seed 42 in {folder}")
    rows = get_rows(folder / prediction_file)
    year_values = [float(r["true_year"]) for r in rows]
    if not all(value.is_integer() for value in year_values):
        raise ValueError(f"Non-integral true publication year in {prediction_file}")
    return {
        "summary": summary,
        "historical": measures[0],
        "ids": [int(r["node_id"]) for r in rows],
        "years": [int(value) for value in year_values],
        "predictions": [float(r["predicted_year"]) for r in rows],
        "file": f"{run}/{prediction_file}",
        "metrics_file": f"{run}/metrics.csv",
    }


def audit(root):
    rf = read_model(root, RF, "test_predictions_njobs4.csv", "n_jobs")
    hgb = read_model(root, HGB, "test_predictions_threads4.csv", "openmp_threads")
    index_hash = get_json(root / SPLIT)["split_indices_sha256"]
    for model in (rf, hgb):
        source = model["summary"]
        if (source["split_indices_sha256"], source["train_rows"], source["test_rows"],
                source["feature_count"]) != (index_hash, 35000, 15000, 128):
            raise ValueError("Stored split or feature metadata do not match")
    if rf["summary"]["source_sha256"] != hgb["summary"]["source_sha256"]:
        raise ValueError("The two runs have different input source hashes")
    if rf["ids"] != hgb["ids"] or len(set(rf["ids"])) != 15000 or len(rf["ids"]) != 15000:
        raise ValueError("Paper IDs are duplicated, reordered, missing or different")
    if rf["years"] != hgb["years"] or len(rf["years"]) != len(rf["ids"]):
        raise ValueError("True years differ between the two runs")
    years = rf["years"]
    groups = {"all": list(range(len(years)))}
    for start, end in BANDS:
        groups[f"{start}-{end}"] = [i for i, year in enumerate(years) if start <= year <= end]
    if sum(len(v) for k, v in groups.items() if k != "all") != len(years):
        raise ValueError("Year bands do not partition the test set")
    rows = []
    for name, indices in groups.items():
        actual = [years[i] for i in indices]
        for label, model in (("RandomForestRegressor", rf), ("HistGradientBoostingRegressor", hgb)):
            metrics = score(actual, [model["predictions"][i] for i in indices])
            timings = {"archived_fit_seconds": None, "archived_predict_seconds": None}
            if name == "all":
                old = model["historical"]
                for new_key, old_key in (("mae_years", "mae_years"), ("r2_within_group", "r2")):
                    if not math.isclose(metrics[new_key], float(old[old_key]), rel_tol=0, abs_tol=1e-9):
                        raise ValueError(f"Recomputed {new_key} disagrees with {model['metrics_file']}")
                timings = {"archived_fit_seconds": float(old["model_fit_seconds"]),
                           "archived_predict_seconds": float(old["predict_seconds"])}
            rows.append({"year_band": name, "model": label, **metrics, **timings})
    # A tiny tolerance avoids treating floating-point round-off as a win.
    ties = closer_hgb = closer_rf = 0
    for year, first, second in zip(years, rf["predictions"], hgb["predictions"]):
        diff = abs(second - year) - abs(first - year)
        if abs(diff) <= 1e-9:
            ties += 1
        elif diff < 0:
            closer_hgb += 1
        else:
            closer_rf += 1
    baseline, replacement = rows[:2]
    record = {
        "scope": "Archived four-way CPU settings; same outer inputs, model-specific fitting and parallel implementations.",
        "status": "verified",
        "split_summary": SPLIT,
        "split_indices_sha256": index_hash,
        "rowwise_node_id_and_true_year_match": True,
        "distinct_test_papers": len(set(rf["ids"])),
        "common_input_features": "128 raw float32 paper features; year excluded",
        "outer_train_papers": 35000,
        "model_seed": 42,
        "rf_parallelism": "n_jobs=4; native thread limit=1",
        "hgb_parallelism": "OpenMP=4; BLAS=1",
        "rf_training": "35,000 available for bootstrapping individual trees",
        "hgb_training": "31,500 for tree fitting; 3,500 for native early stopping",
        "timing": "Single original fit and prediction per four-way setting; no retraining or new timings.",
        "prediction_paths": [rf["file"], hgb["file"]],
        "historical_metric_paths": [rf["metrics_file"], hgb["metrics_file"]],
        "overall_metrics": rows[:2],
        "hgb_minus_rf": {k: replacement[k] - baseline[k] for k in
                         ("mae_years", "rmse_years", "r2_within_group", "archived_fit_seconds",
                          "archived_predict_seconds")},
        "paired_absolute_error_comparison": {
            "hgb_closer": closer_hgb, "rf_closer": closer_rf,
            "ties_within_1e_minus_9_years": ties,
        },
        "by_year_group": rows[2:],
    }
    return rows, record


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=here.parents[2])
    parser.add_argument("--output-dir", type=Path, default=here)
    args = parser.parse_args()
    rows, record = audit(args.experiment_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "verification.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Verified {record['distinct_test_papers']} matched papers; {len(rows)} summary rows.")


if __name__ == "__main__":
    main()
