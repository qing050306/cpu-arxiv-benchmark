"""Check the three ABC experiments against the shared course split and per-paper predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify(run_dir, results_dir):
    prepared = run_dir / "prepared"
    with np.load(prepared / "split_ids.npz") as split:
        train, test = split["outer_train"], split["outer_test"]
    y = np.load(prepared / "y.npy", mmap_mode="r")
    truth = y[test]
    counts = np.bincount(y[train], minlength=40)
    cold = np.argsort(counts, kind="stable")[:10]
    verified = []

    def check_predictions(name, ids, actual_truth, predictions, row, rare_col=None):
        np.testing.assert_array_equal(ids, test)
        np.testing.assert_array_equal(actual_truth, truth)
        confusion = np.bincount(truth * 40 + predictions, minlength=1600).reshape(40, 40)
        tp, support = confusion.diagonal(), confusion.sum(axis=1)
        macro_f1 = (2 * tp / (support + confusion.sum(axis=0))).mean()
        np.testing.assert_allclose([row["correct"], row["accuracy"], row["macro_f1"]],
                                   [tp.sum(), tp.sum() / len(test), macro_f1], atol=1e-12, rtol=0)
        if rare_col:
            np.testing.assert_allclose(row[rare_col], (tp[cold] / support[cold]).mean(), atol=1e-12, rtol=0)
        verified.append(name)

    a, b, c = [results_dir / name for name in ("A_隐藏层", "B_单树", "C_主成分")]
    rows_a = pd.read_csv(a / "trials.csv").set_index(["seed", "depth"], verify_integrity=True)
    rows_b = pd.read_csv(b / "runs.csv").set_index(["seed", "model"], verify_integrity=True)
    b_pred = pd.read_csv(b / "test_predictions.csv")
    for seed in [42, 43, 44]:
        with np.load(a / f"internal_s{seed}.npz") as internal:
            assert (len(internal["train"]), len(internal["holdout"])) == (31500, 3500)
            np.testing.assert_array_equal(np.sort(np.r_[internal["train"], internal["holdout"]]), np.sort(train))
        assert rows_a.loc[seed].holdout_ids_sha256.nunique() == rows_a.loc[seed].update_ids_sha256.nunique() == 1
        for depth in (1, 2):
            tag = f"s{seed}_depth{depth}"
            row = rows_a.loc[(seed, depth)]
            layers = (128,) * (depth + 1) + (40,)
            assert row.parameters == sum((i + 1) * j for i, j in zip(layers, layers[1:]))
            assert row.epochs == len(pd.read_csv(a / f"{tag}_curve.csv"))
            with np.load(a / f"{tag}_predictions.npz") as pred:
                check_predictions("MLP_" + tag, pred["node"], pred["truth"], pred["predicted"], row)
        for family in ("forest", "tree"):
            check_predictions(f"{family}_s{seed}", b_pred.node_id, b_pred.truth, b_pred[f"{family}_s{seed}"],
                              rows_b.loc[(seed, family)], "rare_recall")

    rows_c = pd.read_csv(c / "trials.csv")
    for dim in (128, 64):
        with np.load(c / f"predictions_{dim}.npz") as pred:
            for _, row in rows_c[rows_c.dimension == dim].iterrows():
                check_predictions(f"LinearSVC_{dim}D_round{int(row['repeat'])}", pred["node_id"],
                                  pred["truth"], pred["prediction"], row, "cold_recall")
                np.testing.assert_allclose(row["total_pipeline_s"], row["train_preprocess_s"] + row["classifier_fit_s"]
                                           + row["test_preprocess_s"] + row["classifier_predict_s"], atol=1e-10)
    variance = pd.read_csv(c / "pca_variance.csv")
    assert len(variance) == 64 and len(verified) == 18
    np.testing.assert_allclose(variance.variance_ratio.cumsum(), variance.cumulative_ratio, atol=1e-12)
    np.testing.assert_allclose(rows_c.loc[rows_c.dimension == 64, "pca_cumulative_variance"],
                               variance.cumulative_ratio.iloc[-1], atol=1e-12)
    return {"status": "complete", "training_papers": len(train), "test_papers": len(test),
            "class_count": len(counts), "cold_class_ids": cold.tolist(), "fits_verified": len(verified),
            "checks": ["shared ordered test IDs and true labels", "correct count, accuracy and 40-class macro-F1",
                       "B and C cold-class macro recall", "A counts of weights, epochs and paired holdout IDs",
                       "C timing sums and cumulative PCA variance"], "verified_fits": verified}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    record = verify(args.run_dir, args.results_dir)
    (args.results_dir / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {record['fits_verified']} fits on the same {record['test_papers']} test papers.")
