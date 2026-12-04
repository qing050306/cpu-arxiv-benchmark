"""Validate the experiment plan; select phases without changing model settings."""
from copy import deepcopy
from .io import read_json

FAMILIES = {"rf_classifier", "rf_regressor", "mlp", "lr", "svc", "hgbr", "louvain"}
PROFILES = {"full": {"baseline", "validation", "final"}, "baselines": {"baseline"},
            "tuning": {"validation"}, "final": {"final"}, "smoke": {"baseline", "validation", "final"}}


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema.")
    if not 0 < config["test_fraction"] < 1 or not 0 < config["validation_fraction"] < 1:
        raise ValueError("Split fractions must lie strictly between zero and one.")
    if config["sample_size"] > config["expected_shape"]["rows"]:
        raise ValueError("Sample exceeds dataset size.")
    seen, stage_ids = set(), set()
    for stage in config["stages"]:
        if stage["id"] in stage_ids:
            raise ValueError("Duplicate stage ID.")
        stage_ids.add(stage["id"])
        if stage["phase"] not in {"baseline", "validation", "final"} or stage["split"] not in {"outer", "tuning", "full"}:
            raise ValueError("Unknown phase or split.")
        if not stage["trials"]:
            raise ValueError("Empty stage.")
        for trial in stage["trials"]:
            if trial["id"] in seen or "/" in trial["id"] or "\\" in trial["id"] or ".." in trial["id"]:
                raise ValueError("Trial IDs must be unique simple names.")
            seen.add(trial["id"])
            if trial["family"] not in FAMILIES or trial["weight_mode"] not in {"none", "sqrt", "balanced"}:
                raise ValueError("Unknown model or weighting mode.")
            if trial["blas_threads"] < 1 or trial["openmp_threads"] < 1:
                raise ValueError("Thread limits must be positive.")
            if trial["weight_mode"] != "none" and trial["parameters"].get("class_weight") is not None:
                raise ValueError("Weights must be computed from current training labels.")
    return config


def load_config(path):
    return validate_config(read_json(path))


def trials_for(config, profile):
    if profile not in PROFILES:
        raise ValueError("Unknown profile: " + profile)
    result = []
    for stage in config["stages"]:
        if stage["phase"] not in PROFILES[profile]:
            continue
        for trial in stage["trials"]:
            result.append({**deepcopy(trial), "stage": stage["id"], "stage_name": stage["name"],
                           "task": stage["task"], "split": stage["split"], "phase": stage["phase"],
                           "reference_variant": stage["reference_variant"]})
    return result


def smoke_config(config):
    """Small synthetic integration exercise; never masquerades as course results."""
    c = deepcopy(config)
    c.update(name="synthetic-smoke", dataset="synthetic", sample_size=1000, graph_sample_size=400,
             expected_shape={"rows": 1400, "features": 16, "classes": 4, "edges": 4000},
             raw_sha256={}, expected_split_sha256=None, expected_graph_sha256=None)
    # Cover every estimator and all three weighting modes, without a full search.
    wanted = {"06", "07", "08", "09", "10", "12", "18"}
    c["stages"] = [s for s in c["stages"] if s["id"] in wanted]
    for stage in c["stages"]:
        if stage["id"] != "18":
            stage["trials"] = stage["trials"][:1]
        for trial in stage["trials"]:
            p = trial["parameters"]
            trial["blas_threads"] = trial["openmp_threads"] = 1
            if "n_jobs" in p:
                p["n_jobs"] = 1
            if "n_estimators" in p:
                p["n_estimators"] = 5
            if trial["family"] == "mlp":
                p.update(hidden_layer_sizes=[16], max_iter=8, n_iter_no_change=3, verbose=False)
            if trial["family"] == "hgbr":
                p.update(max_iter=10, min_samples_leaf=10, verbose=0)
            if trial["family"] == "lr":
                p["max_iter"] = 100
    return validate_config(c)

