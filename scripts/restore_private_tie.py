"""Recover an exact forest tie from local measurements and whole-batch digests."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from cpu_arxiv.io import read_json
from cpu_arxiv.metrics import prediction_hash


def exact_maxima(model, point):
    totals = [Fraction(0) for _ in model.classes_]
    trees = []
    for index, tree in enumerate(model.estimators_):
        leaf = int(tree.apply(point)[0])
        size = int(tree.tree_.weighted_n_node_samples[leaf])
        counts = np.rint(tree.tree_.value[leaf, 0] * size).astype(int).tolist()
        if size <= 0 or sum(counts) != size:
            raise ValueError("Invalid integer leaf counts.")
        trees.append(dict(tree_index=index, leaf_index=leaf, weighted_samples=size, class_counts=counts))
        for label, count in enumerate(counts):
            if count:
                totals[label] += Fraction(count, size)
    highest = max(totals)
    tied = [int(c) for c, total in zip(model.classes_, totals) if total == highest]
    return tied, str(highest / len(trees)), trees


def restore_if_needed(run, public):
    if not public.get("local_reconstruction"):
        return public
    run = Path(run)
    trial = run / "trials" / public["trial_id"]
    frame = pd.read_csv(trial / "predictions.csv")
    nodes = frame.node_id.to_numpy()
    truth = frame.true_label.to_numpy()
    predicted = frame.predicted_label.to_numpy()
    historical = public["historical_prediction_sha256"]
    known = {historical, public["alternate_prediction_sha256"]}
    if prediction_hash(nodes, truth, predicted) not in known:
        raise ValueError("The full evaluation vector differs from both known outcomes.")
    features = np.load(run / "prepared/X.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(run / "prepared/y.npy", mmap_mode="r", allow_pickle=False)
    with np.load(run / "prepared/split_ids.npz", allow_pickle=False) as ids:
        train, test = ids["outer_train"], ids["outer_test"]
    if (len(np.unique(nodes)) != len(nodes) or not np.array_equal(np.sort(test), np.sort(nodes))
            or not np.array_equal(labels[nodes], truth)):
        raise ValueError("Local references and evaluated rows differ.")
    model = RandomForestClassifier(**read_json(trial / "trial_spec.json")["parameters"])
    model.fit(features[train], labels[train])
    probabilities = np.sort(model.predict_proba(features[nodes]), axis=1)
    # Shortlist rounding-scale gaps. Only an exact rational maximum can pass below.
    candidates = np.flatnonzero(probabilities[:, -1] - probabilities[:, -2] <= 1e-12)
    matches = []
    for position in candidates:
        node = int(nodes[position])
        tied, probability, trees = exact_maxima(model, features[node:node+1])
        if len(tied) < 2 or predicted[position] not in tied:
            continue
        alternative = predicted.copy()
        digests = {}
        for candidate in tied:
            alternative[position] = candidate
            digests[prediction_hash(nodes, truth, alternative)] = candidate
        if known.issubset(digests):
            matches.append(dict(public, trees=trees, node_id=node, true_label=int(truth[position]),
                                historical_label=digests[historical], tied_labels=tied,
                                exact_max_probability=probability))
    if len(matches) != 1:
        raise ValueError("Local reconstruction did not identify a unique exact tie for the two batch hashes.")
    return matches[0]
