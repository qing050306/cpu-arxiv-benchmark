"""Compare an actual run with history, including a documented exact RF tie.

The training package and its strict ``verify --reference`` command are unchanged.
This comparator never modifies predictions or recorded metrics. A tie is accepted
only when replacing its documented node label restores the historical SHA256.
"""
import argparse
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cpu_arxiv.io import read_json, write_json, file_hash, object_hash
from cpu_arxiv.metrics import classification_metrics, prediction_hash
from cpu_arxiv.verify import verify


def validate_tie(certificate):
    """Check the exact rational class probabilities from all 75 leaf counts."""
    n_classes = certificate['class_count']
    trees = certificate['trees']
    if len(trees) != certificate['n_estimators'] or not trees:
        raise ValueError('Incomplete per-tree evidence.')
    if [t['tree_index'] for t in trees] != list(range(len(trees))):
        raise ValueError('Tree indices are incomplete or repeated.')
    sums = [Fraction(0) for _ in range(n_classes)]
    for tree in trees:
        counts, total = tree['class_counts'], tree['weighted_samples']
        if (len(counts) != n_classes or type(total) is not int or total <= 0
                or any(type(v) is not int or v < 0 for v in counts) or sum(counts) != total):
            raise ValueError('Invalid integer leaf counts.')
        for i, count in enumerate(counts):
            sums[i] += Fraction(count, total)
    means = [v / len(trees) for v in sums]
    top = [i for i, v in enumerate(means) if v == max(means)]
    if len(top) < 2 or top != certificate['tied_labels']:
        raise ValueError('The documented labels are not exactly tied at the maximum.')
    if str(max(means)) != certificate['exact_max_probability']:
        raise ValueError('The documented probability differs from the leaf counts.')
    if certificate['historical_label'] not in top:
        raise ValueError('Historical prediction is not in the exact tie.')
    return means


def normalize_tied_prediction(predictions, certificate, expected_hash):
    """Return a comparison-only copy; reject every undocumented row change."""
    validate_tie(certificate)
    frame = predictions.copy()
    selected = frame.node_id == certificate['node_id']
    if selected.sum() != 1:
        raise ValueError('The documented node must occur exactly once.')
    row = frame.loc[selected].iloc[0]
    if int(row.true_label) != certificate['true_label'] or int(row.predicted_label) not in certificate['tied_labels']:
        raise ValueError('Observed prediction does not match the documented tie.')
    frame.loc[selected, 'predicted_label'] = certificate['historical_label']
    normalized = prediction_hash(frame.node_id, frame.true_label, frame.predicted_label)
    if normalized != expected_hash:
        raise ValueError('A prediction outside the documented tie differs from history.')
    return frame


def compare(run_dir, reference_path, certificate_path):
    root = Path(run_dir)
    integrity = verify(root)
    manifest, config = read_json(root / 'manifest.json'), read_json(root / 'config.json')
    references = {r['trial_id']: r for r in read_json(reference_path)['metrics']}
    from restore_private_tie import restore_if_needed
    certificate = restore_if_needed(root, read_json(certificate_path))
    validate_tie(certificate)
    results = []
    scalar_names = ('accuracy', 'macro_f1', 'weighted_f1', 'r2', 'mae', 'modularity', 'community_count', 'n_iter')
    for spec in read_json(root / 'run_plan.json'):
        directory = root / 'trials' / spec['id']
        entry = {'trial_id': spec['id'], 'passed': False, 'match': 'unmatched'}
        try:
            actual = read_json(directory / 'result.json')
            reference = references[spec['id']]
            comparison = dict(actual)
            match = 'exact_with_numeric_tolerance'
            if reference.get('prediction_sha256'):
                if actual['prediction_sha256'] == reference['prediction_sha256']:
                    match = 'exact_predictions'
                else:
                    if (spec['id'] != certificate['trial_id']
                            or object_hash(spec) != certificate['spec_sha256']
                            or manifest['config_sha256'] != certificate['config_sha256']
                            or manifest['split_sha256'] != certificate['split_sha256']
                            or reference['prediction_sha256'] != certificate['historical_prediction_sha256']
                            or file_hash(directory / 'tree_statistics.csv') != certificate['tree_statistics_sha256']):
                        raise ValueError('No matching tie evidence for this run and trial.')
                    predictions = pd.read_csv(directory / 'predictions.csv')
                    normalized = normalize_tied_prediction(predictions, certificate, reference['prediction_sha256'])
                    values, _ = classification_metrics(normalized.true_label, normalized.predicted_label,
                                                       config['expected_shape']['classes'])
                    comparison.update(values)
                    match = 'documented_exact_probability_tie'
                    entry['tie'] = {key: certificate[key] for key in
                                    ('node_id', 'true_label', 'historical_label', 'tied_labels', 'exact_max_probability')}
                    entry['tie']['observed_label'] = int(predictions.loc[predictions.node_id == certificate['node_id'], 'predicted_label'].iloc[0])
                    entry['actual_metrics'] = {k: actual[k] for k in ('accuracy', 'macro_f1', 'weighted_f1')}
                    entry['historical_metrics'] = {k: reference[k] for k in ('accuracy', 'macro_f1', 'weighted_f1')}
            mismatches = []
            for name in scalar_names:
                if reference.get(name) is not None:
                    if name not in comparison or not math.isclose(float(reference[name]), float(comparison[name]), rel_tol=1e-10, abs_tol=1e-10):
                        mismatches.append(name)
            if mismatches:
                raise ValueError('Metric or iteration mismatch: ' + ', '.join(mismatches))
            entry.update(passed=True, match=match)
        except (ValueError, KeyError, OSError) as exc:
            entry['error'] = str(exc)
        results.append(entry)
    report = {
        'passed': bool(integrity['passed'] and all(r['passed'] for r in results)),
        'integrity_checks_passed': integrity['checks_passed'], 'integrity_checks_total': integrity['checks_total'],
        'trials_passed': sum(r['passed'] for r in results), 'trials_total': len(results),
        'trials_with_exact_predictions': sum(r['match'] == 'exact_predictions' for r in results),
        'trials_with_documented_tie': sum(r['match'] == 'documented_exact_probability_tie' for r in results),
        'policy': 'Exact classification predictions except the supplied rational-probability tie; all other rows must restore the historical hash. No timing matching and no score-only relaxation.',
        'trials': results,
    }
    write_json(root / 'reference_comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('results/reference/metrics.json'))
    parser.add_argument('--tie-evidence', type=Path, default=Path('results/reference/rf_tie_evidence.json'))
    args = parser.parse_args()
    report = compare(args.run_dir, args.reference, args.tie_evidence)
    print(f"Integrity: {report['integrity_checks_passed']}/{report['integrity_checks_total']}; "
          f"reference trials: {report['trials_passed']}/{report['trials_total']}; "
          f"documented exact ties: {report['trials_with_documented_tie']}")
    for trial in report['trials']:
        if not trial['passed']:
            print('FAIL:', trial['trial_id'], trial.get('error'))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
