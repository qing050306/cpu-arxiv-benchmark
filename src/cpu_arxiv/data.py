"""Prepare every experiment input from raw CSV files, without historical outputs."""
from pathlib import Path
import hashlib
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .io import file_hash, write_json

RAW_FILES = ("node-feat.csv.gz", "node-label.csv.gz", "node_year.csv.gz", "edge.csv.gz", "num-node-list.csv.gz", "num-edge-list.csv.gz")
INDEX_NAMES = ("sample_node_ids", "baseline_train", "test", "tuning_train", "validation")


def check_raw(data_dir, config):
    raw = Path(data_dir) / "raw"
    missing = [name for name in RAW_FILES if not (raw / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing data/arxiv/raw files: " + ", ".join(missing))
    hashes = {name: file_hash(raw / name) for name in RAW_FILES}
    expected = config.get("raw_sha256", {})
    if expected and hashes != expected:
        raise ValueError("Raw file SHA256 values differ from the configured ogbn-arxiv release.")
    return hashes


def make_splits(y, config):
    seed = config["seed"]
    sample = np.random.RandomState(seed).choice(len(y), config["sample_size"], replace=False)
    train, test = train_test_split(np.arange(len(sample)), test_size=config["test_fraction"], stratify=y[sample], random_state=seed)
    tuning, validation = train_test_split(train, test_size=config["validation_fraction"], stratify=y[sample][train], random_state=seed)
    positions = dict(zip(INDEX_NAMES, [sample, train, test, tuning, validation]))
    h = hashlib.sha256()
    for name in INDEX_NAMES:
        h.update(name.encode("ascii"))
        h.update(np.asarray(positions[name], dtype="<i8").tobytes())
    full_train, full_test = train_test_split(np.arange(len(y)), test_size=config["full_test_fraction"], stratify=y, random_state=seed)
    ids = {"outer_train": sample[train], "outer_test": sample[test], "tuning_train": sample[tuning],
           "validation": sample[validation], "full_train": full_train, "full_test": full_test}
    if np.intersect1d(ids["tuning_train"], ids["validation"]).size or np.intersect1d(ids["outer_train"], ids["outer_test"]).size:
        raise AssertionError("Overlapping splits.")
    if not np.array_equal(np.sort(np.r_[ids["tuning_train"], ids["validation"]]), np.sort(ids["outer_train"])):
        raise AssertionError("Inner partitions must exhaust outer training rows.")
    if config.get("expected_split_sha256") and h.hexdigest() != config["expected_split_sha256"]:
        raise ValueError("Generated split differs from the course experiment.")
    return positions, ids, h.hexdigest()


def prepare(data_dir, run_dir, config):
    started = time.perf_counter()
    output = Path(run_dir) / "prepared"
    output.mkdir(exist_ok=False)
    hashes = check_raw(data_dir, config)
    raw = Path(data_dir) / "raw"
    X = pd.read_csv(raw / "node-feat.csv.gz", header=None, dtype=np.float32).to_numpy()
    y = pd.read_csv(raw / "node-label.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
    years = pd.read_csv(raw / "node_year.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
    edges = pd.read_csv(raw / "edge.csv.gz", header=None, dtype=np.int64).to_numpy()
    shape = config["expected_shape"]
    if X.shape != (shape["rows"], shape["features"]) or y.shape != (len(X),) or years.shape != y.shape:
        raise ValueError("Unexpected feature, label or year dimensions.")
    if edges.shape != (shape["edges"], 2) or not np.isfinite(X).all() or edges.min() < 0 or edges.max() >= len(X):
        raise ValueError("Invalid features or graph endpoints.")
    if not np.array_equal(np.unique(y), np.arange(shape["classes"])):
        raise ValueError("Unexpected label set.")
    if int(pd.read_csv(raw / "num-node-list.csv.gz", header=None).iloc[0, 0]) != len(X) or int(pd.read_csv(raw / "num-edge-list.csv.gz", header=None).iloc[0, 0]) != len(edges):
        raise ValueError("Declared node/edge counts differ from the data.")
    positions, ids, digest = make_splits(y, config)
    for name, array in [("X", X), ("y", y), ("years", years), ("edges", edges)]:
        np.save(output / (name + ".npy"), array, allow_pickle=False)
    np.savez_compressed(output / "split_positions.npz", **positions)
    np.savez_compressed(output / "split_ids.npz", **ids)
    counts = pd.DataFrame({"label": np.arange(shape["classes"]), "full_dataset": np.bincount(y, minlength=shape["classes"])})
    for name, index in ids.items():
        counts[name] = np.bincount(y[index], minlength=shape["classes"])
        if (counts[name] == 0).any():
            raise ValueError(f"Split {name} lacks classes; use the specified data release and seed.")
    counts.to_csv(output / "class_counts.csv", index=False)
    summary = {"status": "complete", "raw_sha256": hashes, "split_sha256": digest, "shape": shape,
               "sizes": {key: len(value) for key, value in ids.items()}, "preparation_seconds": time.perf_counter() - started,
               "artifacts": {p.name: file_hash(p) for p in output.iterdir() if p.is_file()}}
    write_json(output / "summary.json", summary)
    return summary


def make_demo(data_dir, config):
    from sklearn.datasets import make_classification
    raw = Path(data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    shape = config["expected_shape"]
    X, y = make_classification(n_samples=shape["rows"], n_features=shape["features"], n_informative=10,
                              n_classes=shape["classes"], n_clusters_per_class=1, random_state=config["seed"])
    rng = np.random.RandomState(config["seed"])
    arrays = {"node-feat.csv.gz": X.astype(np.float32), "node-label.csv.gz": y,
              "node_year.csv.gz": rng.randint(1990, 2021, len(X)),
              "edge.csv.gz": rng.randint(0, len(X), (shape["edges"], 2)),
              "num-node-list.csv.gz": [len(X)], "num-edge-list.csv.gz": [shape["edges"]]}
    for name, array in arrays.items():
        pd.DataFrame(array).to_csv(raw / name, header=False, index=False, compression="gzip")

