"""Tests for split isolation, weighting, artifact integrity and safe extraction."""
import copy
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
from cpu_arxiv.config import load_config, smoke_config, trials_for, validate_config
from cpu_arxiv.data import make_splits
from cpu_arxiv.download import extract_raw
from cpu_arxiv.io import file_hash, verify_artifacts, write_json, read_json
from cpu_arxiv.metrics import class_weights, prediction_hash

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = smoke_config(load_config(ROOT / "configs/course.json"))

    def test_course_plan_counts(self):
        c = load_config(ROOT / "configs/course.json")
        plan = trials_for(c, "full")
        self.assertEqual(len(plan), 102)
        self.assertEqual(sum(s["task"] != "graph" for s in plan), 101)
        self.assertEqual(len(trials_for(c, "final")), 33)
        self.assertEqual(len(trials_for(c, "tuning")), 56)

    def test_split_isolation_and_repeatability(self):
        y = np.tile(np.arange(4), 350)
        _, ids, digest = make_splits(y, self.config)
        _, again, digest2 = make_splits(y, self.config)
        self.assertEqual(digest, digest2)
        for key in ids:
            np.testing.assert_array_equal(ids[key], again[key])
        self.assertFalse(set(ids["outer_test"]) & set(ids["tuning_train"]))
        self.assertFalse(set(ids["outer_test"]) & set(ids["validation"]))
        self.assertEqual(set(ids["outer_train"]), set(ids["tuning_train"]) | set(ids["validation"]))

    def test_sqrt_weights_normalized_and_less_extreme(self):
        y = np.array([0] * 100 + [1] * 25 + [2] * 4)
        weights = class_weights(y, "sqrt")
        self.assertAlmostEqual(np.mean([weights[int(label)] for label in y]), 1.0, places=14)
        self.assertAlmostEqual(weights[2] / weights[0], 5.0)
        self.assertAlmostEqual(class_weights(y, "balanced")[2] / class_weights(y, "balanced")[0], 25.0)
        self.assertNotEqual(weights, class_weights(np.array([0] * 80 + [1] * 40 + [2] * 9), "sqrt"))

    def test_prediction_hash_ignores_row_order_but_not_pairing(self):
        ids, y, pred = np.array([7, 2, 5]), np.array([1, 0, 2]), np.array([1, 1, 2])
        digest = prediction_hash(ids, y, pred)
        self.assertEqual(digest, prediction_hash(ids[::-1], y[::-1], pred[::-1]))
        self.assertNotEqual(digest, prediction_hash(ids, y, y))

    def test_completed_artifact_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            p = root / "predictions.csv"
            p.write_text("id,y\n1,2\n")
            record = {"artifacts": {p.name: file_hash(p)}}
            self.assertTrue(verify_artifacts(root, record))
            p.write_text("id,y\n1,3\n")
            self.assertFalse(verify_artifacts(root, record))

    def test_config_rejects_saved_weights_and_path_ids(self):
        c = copy.deepcopy(self.config)
        c["stages"][0]["trials"][0]["id"] = "../outside"
        with self.assertRaises(ValueError):
            validate_config(c)
        c = copy.deepcopy(self.config)
        trial = c["stages"][-1]["trials"][-1]
        trial["weight_mode"] = "sqrt"
        trial["parameters"]["class_weight"] = {"0": 1}
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_download_checks_checksum_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.gz"
            source.write_bytes(b"test payload")
            digest = file_hash(source)
            archive = root / "arxiv.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.write(source, "arxiv/raw/node-feat.csv.gz")
            target = extract_raw(archive, root / "good", {"node-feat.csv.gz": digest})
            self.assertEqual(file_hash(target / "raw/node-feat.csv.gz"), digest)
            with self.assertRaises(ValueError):
                extract_raw(archive, root / "bad", {"node-feat.csv.gz": "0" * 64})
            self.assertFalse((root / "bad").exists())
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escaped", "bad")
            with self.assertRaises(ValueError):
                extract_raw(archive, root / "escape", {"node-feat.csv.gz": digest})
            self.assertFalse((root / "escaped").exists())

    def test_atomic_json_is_valid_and_replaces_previous_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.json"
            write_json(path, {"status": "running"})
            write_json(path, {"status": "complete", "score": np.float64(0.5)})
            self.assertEqual(read_json(path), {"status": "complete", "score": 0.5})
            self.assertFalse(path.with_name("state.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
