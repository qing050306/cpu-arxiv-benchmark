"""Check saved predictions, artifacts and optional historical reference metrics."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .io import read_json, write_json, verify_artifacts, object_hash
from .metrics import classification_metrics, regression_metrics, prediction_hash


def verify(run_dir, reference_path=None):
    root = Path(run_dir)
    plan = read_json(root / "run_plan.json")
    config = read_json(root / "config.json")
    manifest = read_json(root / "manifest.json")
    checks = []
    def check(name, passed, detail=None):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
    check("configuration fingerprint", object_hash(config) == manifest["config_sha256"])
    check("plan fingerprint", object_hash(plan) == manifest["plan_sha256"])
    prep = read_json(root / "prepared/summary.json")
    check("prepared artifact hashes", verify_artifacts(root / "prepared", prep))
    if config.get("expected_split_sha256"):
        check("course split", prep["split_sha256"] == config["expected_split_sha256"])
    refs = {}
    if reference_path:
        reference = read_json(reference_path)
        rows = reference["metrics"] if isinstance(reference, dict) else reference
        refs = {r["trial_id"]: r for r in rows}
    for spec in plan:
        directory = root / "trials" / spec["id"]
        path = directory / "result.json"
        check(spec["id"] + " completed", path.exists())
        if not path.exists():
            continue
        result = read_json(path)
        check(spec["id"] + " specification", result["spec_sha256"] == object_hash(spec))
        check(spec["id"] + " artifact hashes", verify_artifacts(directory, result))
        if spec["task"] != "graph":
            predictions = pd.read_csv(directory / "predictions.csv")
            scope = {"outer": "outer_test", "full": "full_test", "tuning": "validation"}[spec["split"]]
            with np.load(root / "prepared/split_ids.npz", allow_pickle=False) as ids:
                check(spec["id"] + " evaluation rows", np.array_equal(predictions.node_id, ids[scope]))
            if spec["task"] == "classification":
                values, _ = classification_metrics(predictions.true_label, predictions.predicted_label, config["expected_shape"]["classes"])
                digest = prediction_hash(predictions.node_id, predictions.true_label, predictions.predicted_label)
                check(spec["id"] + " prediction fingerprint", digest == result["prediction_sha256"])
            else:
                values = regression_metrics(predictions.true_year, predictions.predicted_year)
            for name, value in values.items():
                check(spec["id"] + " recomputed " + name, math.isclose(value, result[name], rel_tol=1e-11, abs_tol=1e-11))
        if reference_path:
            check(spec["id"] + " historical entry", spec["id"] in refs)
            if spec["id"] not in refs:
                continue
            reference = refs[spec["id"]]
            for name in ("accuracy", "macro_f1", "weighted_f1", "r2", "mae", "modularity", "community_count", "n_iter"):
                if reference.get(name) is not None:
                    check(spec["id"] + " reference " + name, name in result and math.isclose(float(reference[name]), float(result[name]), abs_tol=1e-10, rel_tol=1e-10),
                          {"reference": reference[name], "actual": result.get(name)})
            if reference.get("prediction_sha256"):
                check(spec["id"] + " reference predictions", reference["prediction_sha256"] == result.get("prediction_sha256"))
    report = {"passed": all(c["passed"] for c in checks), "checks_passed": sum(c["passed"] for c in checks),
              "checks_total": len(checks), "planned_trials": len(plan), "compared_historical_reference": bool(reference_path),
              "timing_policy": "Measured timing is retained; it is not required to equal a historical run.", "checks": checks}
    write_json(root / "verification.json", report)
    return report
