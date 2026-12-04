"""One independently initialized CPU trial per subprocess."""
from pathlib import Path
import hashlib
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from .io import read_json, write_json, file_hash, object_hash, code_hash
from .metrics import class_weights, classification_metrics, regression_metrics, prediction_hash
from .runtime import native_thread_status, check_versions

MODELS = {"rf_classifier": RandomForestClassifier, "rf_regressor": RandomForestRegressor,
          "mlp": MLPClassifier, "lr": LogisticRegression, "svc": LinearSVC, "hgbr": HistGradientBoostingRegressor}


def graph_trial(run_dir, output, config, spec):
    import networkx as nx
    start = time.perf_counter()
    edges = np.load(run_dir / "prepared/edges.npy", mmap_mode="r", allow_pickle=False)
    n = config["expected_shape"]["rows"]
    rng = np.random.RandomState(config["seed"])
    first = rng.choice(n, config["sample_size"], replace=False)
    with np.load(run_dir / "prepared/split_positions.npz", allow_pickle=False) as saved:
        if not np.array_equal(first, saved["sample_node_ids"]):
            raise ValueError("Graph sampling must follow the classification sample draw.")
    selected = rng.choice(n, config["graph_sample_size"], replace=False)
    mask = np.isin(edges[:, 0], selected) & np.isin(edges[:, 1], selected)
    filtered = edges[mask]
    graph = nx.Graph()
    graph.add_edges_from(filtered.tolist())
    nodes = np.asarray(list(graph.nodes()), dtype=np.int64)
    graph_edges = np.asarray(list(graph.edges()), dtype=np.int64).reshape(-1, 2)
    arrays = {"selected_node_ids": selected, "selected_raw_edge_row_ids": np.flatnonzero(mask),
              "filtered_directed_edges": filtered, "graph_node_order": nodes, "graph_edge_order": graph_edges,
              "excluded_isolate_node_ids": np.setdiff1d(selected, nodes)}
    h = hashlib.sha256()
    for name, array in arrays.items():
        array = np.asarray(array, dtype="<i8")
        h.update(name.encode("ascii"))
        h.update(np.asarray([array.ndim, *array.shape], dtype="<i8").tobytes())
        h.update(array.tobytes())
    if config.get("expected_graph_sha256") and h.hexdigest() != config["expected_graph_sha256"]:
        raise ValueError("Graph order or sampling differs from the configured experiment.")
    preparation_seconds = time.perf_counter() - start
    fit_start = time.perf_counter()
    communities = nx.community.louvain_communities(graph, **spec["parameters"])
    fit_seconds = time.perf_counter() - fit_start
    t = time.perf_counter()
    modularity = nx.community.modularity(graph, communities)
    evaluate_seconds = time.perf_counter() - t
    membership = [(int(node), cid) for cid, group in enumerate(communities) for node in sorted(group)]
    pd.DataFrame(membership, columns=["node_id", "community_id"]).to_csv(output / "community_membership.csv", index=False)
    pd.DataFrame({"community_id": range(len(communities)), "node_count": [len(c) for c in communities]}).to_csv(output / "community_sizes.csv", index=False)
    component_sizes = sorted([len(c) for c in nx.connected_components(graph)], reverse=True)
    return {"community_count": len(communities), "modularity": modularity, "fit_seconds": fit_seconds,
            "predict_seconds": evaluate_seconds, "preprocessing_seconds": preparation_seconds,
            "graph_nodes": graph.number_of_nodes(), "graph_edges": graph.number_of_edges(),
            "selected_nodes": len(selected), "excluded_selected_isolates": len(arrays["excluded_isolate_node_ids"]),
            "connected_components": len(component_sizes), "largest_component_nodes": component_sizes[0],
            "graph_sha256": h.hexdigest(), "evaluation_split": "graph"}


def supervised_trial(run_dir, output, config, spec):
    started = time.perf_counter()
    prep = run_dir / "prepared"
    X = np.load(prep / "X.npy", mmap_mode="r", allow_pickle=False)
    target_file = "years.npy" if spec["task"] == "regression" else "y.npy"
    targets = np.load(prep / target_file, mmap_mode="r", allow_pickle=False)
    keys = {"outer": ("outer_train", "outer_test"), "tuning": ("tuning_train", "validation"),
            "full": ("full_train", "full_test")}
    with np.load(prep / "split_ids.npz", allow_pickle=False) as indices:
        train_id, eval_id = [indices[key].copy() for key in keys[spec["split"]]]
    X_train, X_eval = X[train_id], X[eval_id]
    y_train, y_eval = targets[train_id], targets[eval_id]
    load_seconds = time.perf_counter() - started
    scaling_seconds = 0.0
    if spec["family"] in {"mlp", "lr", "svc"}:
        start = time.perf_counter()
        # The course pipeline scales outer training before MLP's native holdout.
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train.astype(np.float64))
        X_eval = scaler.transform(X_eval.astype(np.float64))
        scaling_seconds = time.perf_counter() - start
        np.savez_compressed(output / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_, n_seen=scaler.n_samples_seen_)
    params = dict(spec["parameters"])
    if spec["weight_mode"] != "none":
        params["class_weight"] = class_weights(y_train, spec["weight_mode"])
        pd.DataFrame({"label": sorted(params["class_weight"]), "weight": [params["class_weight"][k] for k in sorted(params["class_weight"])]}).to_csv(output / "class_weights.csv", index=False)
    estimator = MODELS[spec["family"]](**params)
    print(f"Training {spec['id']}: {len(y_train)} rows -> {len(y_eval)} evaluation rows", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        cpu_start = time.process_time()
        estimator.fit(X_train, y_train)
        cpu_seconds = time.process_time() - cpu_start
        fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predicted = estimator.predict(X_eval)
    predict_seconds = time.perf_counter() - start
    record = {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds, "fit_cpu_seconds": cpu_seconds,
              "load_seconds": load_seconds, "preprocessing_seconds": scaling_seconds,
              "fit_plus_predict_seconds": fit_seconds + predict_seconds, "train_rows": len(y_train), "eval_rows": len(y_eval),
              "evaluation_split": "validation" if spec["split"] == "tuning" else "test",
              "convergence_warning_count": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
              "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
              "resolved_parameters": estimator.get_params()}
    n_iter = getattr(estimator, "n_iter_", None)
    if n_iter is not None:
        record["n_iter"] = int(np.max(n_iter))
    if spec["task"] == "classification":
        metrics, per_class = classification_metrics(y_eval, predicted, config["expected_shape"]["classes"])
        record.update(metrics)
        record["prediction_sha256"] = prediction_hash(eval_id, y_eval, predicted)
        per_class.to_csv(output / "per_class.csv", index=False)
        labels, counts = np.unique(y_train, return_counts=True)
        rare = labels[np.lexsort((labels, counts))[:min(10, len(labels))]]
        record["rarest10_recall"] = float(per_class.set_index("label").loc[rare, "recall"].mean())
        record["rarest10_macro_f1"] = float(per_class.set_index("label").loc[rare, "f1"].mean())
        pd.DataFrame(confusion_matrix(y_eval, predicted, labels=np.arange(config["expected_shape"]["classes"]))).to_csv(output / "confusion_matrix.csv", index=False)
        pd.DataFrame({"node_id": eval_id, "true_label": y_eval, "predicted_label": predicted}).to_csv(output / "predictions.csv", index=False)
    else:
        record.update(regression_metrics(y_eval, predicted))
        pd.DataFrame({"node_id": eval_id, "true_year": y_eval, "predicted_year": predicted}).to_csv(output / "predictions.csv", index=False)
    # Diagnostics run after timed evaluation and do not participate in selection.
    t = time.perf_counter()
    training_predictions = estimator.predict(X_train)
    record["training_predict_seconds"] = time.perf_counter() - t
    if spec["task"] == "classification":
        train_metrics, _ = classification_metrics(y_train, training_predictions, config["expected_shape"]["classes"])
        record.update({"training_" + k: v for k, v in train_metrics.items()})
    else:
        record.update({"training_" + k: v for k, v in regression_metrics(y_train, training_predictions).items()})
    pd.DataFrame({"node_id": train_id, "truth": y_train, "prediction": training_predictions}).to_csv(output / "training_predictions.csv", index=False)
    if spec["family"] in {"rf_classifier", "rf_regressor"}:
        trees = pd.DataFrame([{"tree_index": i, "seed": t.random_state, "nodes": t.tree_.node_count,
                               "depth": t.tree_.max_depth, "leaves": t.get_n_leaves()} for i, t in enumerate(estimator.estimators_)])
        trees.to_csv(output / "tree_statistics.csv", index=False)
        record.update({"mean_tree_nodes": float(trees.nodes.mean()), "mean_tree_depth": float(trees.depth.mean())})
    if spec["family"] == "mlp":
        pd.DataFrame({"iteration": range(1, len(estimator.loss_curve_) + 1), "loss": estimator.loss_curve_,
                      "internal_validation_accuracy": estimator.validation_scores_}).to_csv(output / "learning_curve.csv", index=False)
        record["best_internal_validation_accuracy"] = estimator.best_validation_score_
        record["best_internal_validation_epoch"] = int(np.argmax(estimator.validation_scores_) + 1)
        arrays = {**{f"coef_{i}": a for i, a in enumerate(estimator.coefs_)}, **{f"intercept_{i}": a for i, a in enumerate(estimator.intercepts_)}}
        np.savez_compressed(output / "parameters.npz", **arrays)
        record["parameter_sha256"] = hashlib.sha256(b"".join(np.asarray(v, dtype="<f8").tobytes() for v in arrays.values())).hexdigest()
    if spec["family"] == "hgbr":
        pd.DataFrame({"iteration": range(len(estimator.train_score_)), "negative_training_loss": estimator.train_score_,
                      "negative_validation_loss": estimator.validation_score_}).to_csv(output / "learning_curve.csv", index=False)
    if spec["family"] in {"lr", "svc"}:
        np.savez_compressed(output / "parameters.npz", coef=estimator.coef_, intercept=estimator.intercept_, classes=estimator.classes_)
    return record


def run_trial(run_dir, trial_id):
    run_dir = Path(run_dir)
    output = run_dir / "trials" / trial_id
    spec = read_json(output / "trial_spec.json")
    config = read_json(run_dir / "config.json")
    manifest = read_json(run_dir / "manifest.json")
    if manifest["code_sha256"] != code_hash():
        raise RuntimeError("Code changed after run creation. Start a new output directory.")
    start = time.perf_counter()
    versions = check_versions(config["versions"])
    threads = native_thread_status(spec["blas_threads"], spec["openmp_threads"])
    result = graph_trial(run_dir, output, config, spec) if spec["task"] == "graph" else supervised_trial(run_dir, output, config, spec)
    after_threads = native_thread_status(spec["blas_threads"], spec["openmp_threads"])
    record = {"status": "complete", "trial_id": trial_id, "stage": spec["stage"], "variant": spec["variant"],
              "family": spec["family"], "phase": spec["phase"], "task": spec["task"], "seed": spec["seed"],
              "repeat": spec["repeat"], "spec_sha256": object_hash(spec), "environment": versions,
              "threads_before": threads, "threads_after": after_threads, **result,
              "trial_wall_seconds": time.perf_counter() - start}
    record["artifacts"] = {p.name: file_hash(p) for p in output.iterdir()
                           if p.is_file() and p.name not in {"result.json", "failure.json", "stdout.log"} and not p.name.endswith(".tmp")}
    write_json(output / "result.json", record)
    print(f"Completed {trial_id}: fit={record['fit_seconds']:.3f}s", flush=True)
    return record
