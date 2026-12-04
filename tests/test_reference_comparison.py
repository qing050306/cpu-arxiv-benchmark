"""A documented tie must not hide an unrelated prediction change."""
import copy
import importlib.util
from pathlib import Path
import unittest

import pandas as pd

from cpu_arxiv.metrics import prediction_hash

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reference_comparison', ROOT / 'scripts/compare_reference.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class TieComparisonTests(unittest.TestCase):
    def setUp(self):
        self.certificate = {
            'class_count': 3, 'n_estimators': 2, 'node_id': 10, 'true_label': 1,
            'historical_label': 0, 'tied_labels': [0, 1], 'exact_max_probability': '1/2',
            'trees': [{'tree_index': 0, 'weighted_samples': 3, 'class_counts': [1, 2, 0]},
                      {'tree_index': 1, 'weighted_samples': 3, 'class_counts': [2, 1, 0]}],
        }
        self.historical = pd.DataFrame({'node_id': [10, 20], 'true_label': [1, 2], 'predicted_label': [0, 2]})
        self.expected = prediction_hash(self.historical.node_id, self.historical.true_label, self.historical.predicted_label)

    def test_exact_rational_tie_and_no_mutation(self):
        actual = self.historical.copy()
        actual.loc[0, 'predicted_label'] = 1
        result = comparison.normalize_tied_prediction(actual, self.certificate, self.expected)
        pd.testing.assert_frame_equal(result, self.historical)
        self.assertEqual(actual.loc[0, 'predicted_label'], 1)

    def test_unrelated_prediction_change_is_rejected(self):
        actual = self.historical.copy()
        actual.loc[0, 'predicted_label'] = 1
        actual.loc[1, 'predicted_label'] = 0
        with self.assertRaisesRegex(ValueError, 'outside the documented tie'):
            comparison.normalize_tied_prediction(actual, self.certificate, self.expected)

    def test_non_tied_observed_class_is_rejected(self):
        actual = self.historical.copy()
        actual.loc[0, 'predicted_label'] = 2
        with self.assertRaisesRegex(ValueError, 'documented tie'):
            comparison.normalize_tied_prediction(actual, self.certificate, self.expected)

    def test_leaf_evidence_tampering_is_rejected(self):
        modified = copy.deepcopy(self.certificate)
        modified['trees'][0]['class_counts'] = [0, 3, 0]
        with self.assertRaisesRegex(ValueError, 'exactly tied'):
            comparison.validate_tie(modified)

    def test_invalid_bootstrap_counts_are_rejected(self):
        modified = copy.deepcopy(self.certificate)
        modified['trees'][0]['weighted_samples'] = 4
        with self.assertRaisesRegex(ValueError, 'integer leaf counts'):
            comparison.validate_tie(modified)

    def test_duplicate_node_is_rejected(self):
        actual = pd.concat([self.historical, self.historical.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            comparison.normalize_tied_prediction(actual, self.certificate, self.expected)


if __name__ == '__main__':
    unittest.main()
