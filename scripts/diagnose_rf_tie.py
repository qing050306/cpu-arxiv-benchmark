"""Independently retrain the documented RF configuration and inspect its tied node.

This optional diagnostic does not modify a completed experiment or select a rerun.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from cpu_arxiv.io import read_json, write_json, object_hash
from cpu_arxiv.runtime import check_versions, native_thread_status
from compare_reference import validate_tie


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--tie-evidence', type=Path, default=Path('results/reference/rf_tie_evidence.json'))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    run = args.run_dir.resolve()
    if run == args.output.resolve() or run in args.output.resolve().parents:
        parser.error('Write diagnostic output outside the completed run directory.')
    from restore_private_tie import restore_if_needed
    evidence = restore_if_needed(run, read_json(args.tie_evidence))
    validate_tie(evidence)
    config, manifest = read_json(run / 'config.json'), read_json(run / 'manifest.json')
    trial = run / 'trials' / evidence['trial_id']
    spec = read_json(trial / 'trial_spec.json')
    if (object_hash(spec) != evidence['spec_sha256'] or manifest['config_sha256'] != evidence['config_sha256']
            or manifest['split_sha256'] != evidence['split_sha256']):
        raise ValueError('The supplied run does not match the documented experiment.')
    check_versions(config['versions'])
    native_thread_status(1, 1)
    X = np.load(run / 'prepared/X.npy', mmap_mode='r', allow_pickle=False)
    y = np.load(run / 'prepared/y.npy', mmap_mode='r', allow_pickle=False)
    with np.load(run / 'prepared/split_ids.npz', allow_pickle=False) as ids:
        train_ids, eval_ids = ids['outer_train'], ids['outer_test']
    print('Retraining the fixed 75-tree RF, seed=43, on the same 35K rows.', flush=True)
    started = perf_counter()
    model = RandomForestClassifier(**spec['parameters']).fit(X[train_ids], y[train_ids])
    fit_seconds = perf_counter() - started
    tree_stats = np.asarray([[i, t.random_state, t.tree_.node_count, t.tree_.max_depth, t.get_n_leaves()]
                             for i, t in enumerate(model.estimators_)])
    if not np.array_equal(tree_stats, pd.read_csv(trial / 'tree_statistics.csv').to_numpy()):
        raise ValueError('Retrained tree statistics differ from the completed run.')
    point = X[evidence['node_id']:evidence['node_id']+1]
    exact = [Fraction(0) for _ in model.classes_]
    for i, tree in enumerate(model.estimators_):
        leaf = tree.apply(point)[0]
        total = int(round(tree.tree_.weighted_n_node_samples[leaf]))
        counts = np.rint(tree.tree_.value[leaf, 0] * total).astype(int)
        expected = evidence['trees'][i]
        if (int(leaf) != expected['leaf_index'] or total != expected['weighted_samples']
                or counts.tolist() != expected['class_counts']):
            raise ValueError(f'Tree {i} leaf counts differ from the evidence.')
        for label, count in enumerate(counts):
            exact[label] += Fraction(int(count), total) / len(model.estimators_)
    top = [int(model.classes_[i]) for i, value in enumerate(exact) if value == max(exact)]
    if top != evidence['tied_labels']:
        raise ValueError('The expected exact tie was not reproduced.')
    position = int(np.flatnonzero(eval_ids == evidence['node_id'])[0])
    observed = []
    for repeat in range(args.repeats):
        values = model.predict_proba(X[eval_ids])[position]
        observed.append({'repeat': repeat + 1, 'predicted_label': int(model.classes_[values.argmax()]),
                         'tied_class_probabilities': {str(i): float(values[i]) for i in top}})
    output = {'passed': True, 'trial_id': spec['id'], 'node_id': evidence['node_id'],
              'fit_seconds': fit_seconds, 'trees_and_leaf_counts_match': True,
              'exact_top_labels': top, 'exact_top_probability': str(max(exact)),
              'prediction_counts': dict(Counter(str(r['predicted_label']) for r in observed)),
              'repeats': observed}
    write_json(args.output, output)
    print(f"Exact top labels: {top}; probability: {max(exact)}; predictions: {output['prediction_counts']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
