"""Experiment A: compare two fixed MLP depths using the course's paired seeds."""
import argparse
from contextlib import redirect_stdout
import hashlib
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cpu_arxiv.runtime import configure_environment, check_versions, native_thread_status

configure_environment(4, 4)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.metrics import classification_metrics, prediction_hash


class PairedMLP(MLPClassifier):
    """Keep architecture-specific initial weights and align split and shuffle RNG.

    In pinned sklearn 1.6.1 the same RNG initializes all weights, draws the
    internal holdout, then shuffles each epoch. Changing depth changes the
    number of draws before the holdout. Restore the shallow model's state
    immediately after initialization, prior to the native stochastic fit.
    """
    def _initialize(self, y, layer_units, dtype):
        super()._initialize(y, layer_units, dtype)
        self._random_state.set_state(self.shallow_post_init_state)


def node_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def compare(args):
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    config = read_json(REPO / "configs/course.json")
    env = check_versions(config["versions"])
    threads = native_thread_status(4, 4)
    prep = args.run_dir / "prepared"
    metadata = read_json(prep / "summary.json")
    if metadata["split_sha256"] != config["expected_split_sha256"]:
        raise ValueError("Prepared split differs from course split.")
    stage = next(s for s in config["stages"] if s["id"] == "21")
    specs = [s for s in stage["trials"] if s["variant"] == "A100P10"]
    seeds = [s["seed"] for s in specs]
    if seeds != [42, 43, 44]:
        raise ValueError("Expected the three course MLP seeds.")
    refs = pd.read_csv(REPO / "results/reference/metrics.csv").set_index("trial_id")
    with np.load(prep / "split_ids.npz") as split:
        train, test = split["outer_train"], split["outer_test"]
    if (len(train), len(test), len(np.unique(np.r_[train, test]))) != (35000, 15000, 50000):
        raise ValueError("Unexpected course outer training and evaluation rows.")
    X = np.load(prep / "X.npy", mmap_mode="r")
    y = np.load(prep / "y.npy", mmap_mode="r")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train].astype(np.float64))
    X_test = scaler.transform(X[test].astype(np.float64))
    y_train, y_test = y[train], y[test]
    schedule = {42: [1, 2], 43: [2, 1], 44: [1, 2]}
    write_json(out / "protocol.json", {
        "stage": "21", "baseline_variant": "A100P10", "reference_specs": specs,
        "depth_schedule": schedule, "hidden_width": 128, "test_rows": len(test),
        "train_rows": len(train), "scaler_fit": "all outer training rows before native holdout",
        "internal_split": "pinned sklearn native holdout with shared shallow post-initialization RNG state",
        "purpose": "Evaluate two fixed architectures, no reselection on historical test data",
        "timing": "perf_counter wall seconds; fit only and seven same-batch predictions (report median). Metrics use first prediction.",
        "train_node_sha256": node_hash(train), "test_node_sha256": node_hash(test),
        "source_sha256": file_hash(__file__), "runtime": env, "threads": threads,
    })
    metrics = []
    with (out / "run.log").open("w", encoding="utf-8", buffering=1) as run_log:
        def log(message):
            print(message, flush=True)
            print(message, file=run_log, flush=True)

        for spec in specs:
            seed, params = spec["seed"], spec["parameters"]
            # _init_coef in sklearn 1.6.1 makes one uniform draw per weight/bias.
            sizes = [X_train.shape[1], *params["hidden_layer_sizes"], len(np.unique(y_train))]
            parameter_count = sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))
            rng = np.random.RandomState(seed)
            rng.random_sample(parameter_count)
            split_state = rng.get_state()
            previous_split = None
            for depth in schedule[seed]:
                start = perf_counter()
                tag = f"s{seed}_depth{depth}"
                model = PairedMLP(**{**params, "hidden_layer_sizes": (128,) * depth})
                model.shallow_post_init_state = split_state
                assigned = {}

                def trace_native_split(X_arg, y_arg, **kwargs):
                    # Appending positions observes sklearn's actual returned rows
                    # in order. All arrays share its one permutation of indices.
                    sliced = train_test_split(X_arg, y_arg, np.arange(len(X_arg)), **kwargs)
                    assigned["train"], assigned["holdout"] = sliced[-2:]
                    return sliced[:4]

                log(f"Fitting {tag} on 35000 outer training rows, 4 native threads.")
                with (out / f"{tag}_epochs.log").open("w", encoding="utf-8") as epoch_log:
                    with patch("sklearn.neural_network._multilayer_perceptron.train_test_split",
                               side_effect=trace_native_split), redirect_stdout(epoch_log):
                        t = perf_counter()
                        model.fit(X_train, y_train)
                        fit_s = perf_counter() - t
                tr, hold = train[assigned["train"]], train[assigned["holdout"]]
                actual_split = (node_hash(tr), node_hash(hold))
                if len(tr) != 31500 or len(hold) != 3500 or (
                        previous_split is not None and previous_split != actual_split):
                    raise ValueError("Native holdout mismatch between paired architectures.")
                previous_split = actual_split
                np.savez_compressed(out / f"internal_s{seed}.npz", train=tr, holdout=hold)
                durations = []
                for rep in range(7):
                    t = perf_counter()
                    predicted = model.predict(X_test)
                    durations.append(perf_counter() - t)
                    if rep == 0:
                        first = predicted
                    elif not np.array_equal(predicted, first):
                        raise ValueError("Prediction changed without refitting.")
                fingerprint = prediction_hash(test, y_test, first)
                if depth == 1 and fingerprint != refs.at[spec["id"], "prediction_sha256"]:
                    raise ValueError(f"Shallow predictions differ from original reference {spec['id']}.")
                scores, _ = classification_metrics(y_test, first, sizes[-1])
                count = sum(a.size for a in model.coefs_ + model.intercepts_)
                row = {"seed": seed, "depth": depth, "parameters": count, "epochs": model.n_iter_,
                       "best_epoch": int(np.argmax(model.validation_scores_) + 1), "fit_s": fit_s,
                       "predict_s": float(np.median(durations)), "first_predict_s": durations[0],
                       "correct": int(np.sum(first == y_test)), **scores,
                       "update_ids_sha256": actual_split[0], "holdout_ids_sha256": actual_split[1],
                       "prediction_sha256": fingerprint}
                write_json(out / f"{tag}.json", {**row, "predict_trials_s": durations,
                           "weight_shapes": [list(a.shape) for a in model.coefs_],
                           "bias_shapes": [list(a.shape) for a in model.intercepts_]})
                np.savez_compressed(out / f"{tag}_predictions.npz", node=test, predicted=first, truth=y_test)
                pd.DataFrame({"epoch": range(1, model.n_iter_ + 1), "loss": model.loss_curve_,
                              "internal_accuracy": model.validation_scores_}).to_csv(
                    out / f"{tag}_curve.csv", index=False)
                metrics.append(row)
                log(f"{tag}: parameters={count} epochs={model.n_iter_} accuracy={scores['accuracy']:.6f} "
                    f"macro_F1={scores['macro_f1']:.6f} fit_s={fit_s:.4f} "
                    f"predict_median_s={row['predict_s']:.4f} wall_s={perf_counter()-start:.4f}")
        frame = pd.DataFrame(metrics).sort_values(["seed", "depth"])
        frame.to_csv(out / "trials.csv", index=False)
        columns = ["accuracy", "macro_f1", "correct", "parameters", "epochs", "fit_s", "predict_s"]
        groups = frame.groupby("depth")[columns].agg(["mean", "std"])
        groups.columns = ["_".join(name) for name in groups.columns]
        groups.to_csv(out / "summary.csv")
        indexed = frame.set_index(["depth", "seed"])[columns]
        change = indexed.loc[2] - indexed.loc[1]
        change.to_csv(out / "paired_depth2_minus_depth1.csv")
        log(groups.to_string(float_format=lambda x: f"{x:.6f}"))
        log("All three shallow prediction fingerprints match the course archive.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="course run containing prepared/")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Select a fresh output directory to preserve preceding runs.")
    compare(args)
