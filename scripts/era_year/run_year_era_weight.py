"""Reproduce the matched year-regression experiment on local course data."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import os
import platform
from time import perf_counter
from unittest.mock import patch

os.environ["OMP_NUM_THREADS"] = "4"
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble._hist_gradient_boosting import gradient_boosting
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
from threadpoolctl import threadpool_info

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
        return h.hexdigest()


def ids_hash(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def calc(truth, pred):
    error = pred-truth
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                bias=float(error.mean()), r2=float(r2_score(truth, pred)))


def evaluation(protocol, truth, pred):
    by_group = []
    for group, name in enumerate(protocol["groups"]):
        mask = np.searchsorted(protocol["year_breaks"], truth, side="right") == group
        if not mask.any():
            raise ValueError(f"Missing evaluation group {name}")
        by_group.append(dict(era=name, support=int(mask.sum()), **calc(truth[mask], pred[mask])))
    overall = dict(**calc(truth, pred), macro_era_mae=float(np.mean([x["mae"] for x in by_group])))
    return overall, by_group


def split_inside(train, model):
    # Exact seed and order consumed by sklearn 1.6.1 HGBR (new, non-warm estimator).
    rng = np.random.RandomState(model["random_state"])
    hgb_seed = int(rng.randint(np.iinfo(np.uint32).max, dtype="u8"))
    grow, stop = train_test_split(np.arange(len(train)), test_size=model["validation_fraction"],
                                  random_state=hgb_seed, shuffle=True, stratify=None)
    return grow, stop, hgb_seed


def weighting(years, grow, protocol):
    labels = np.searchsorted(protocol["year_breaks"], years, side="right")
    counts = np.bincount(labels[grow], minlength=len(protocol["groups"]))
    if not np.all(counts > 0):
        raise ValueError("All prespecified eras must be present among actual tree-growing rows.")
    raw = 1.0 / np.sqrt(counts)
    values = raw / np.average(raw, weights=counts)
    weights = values[labels]
    np.testing.assert_allclose(weights[grow].mean(), 1.0, atol=1e-14)
    return weights, labels, counts, values


def fit_one(proto, condition, train_x, train_y, eval_x, grow, stop, hgb_seed, logfile):
    start = perf_counter()
    weights = weighting(train_y, grow, proto)[0] if condition == "era_sqrt" else None
    weight_seconds = perf_counter()-start
    model = HistGradientBoostingRegressor(**proto["model"])
    observed = []
    def audit_split(*arrays, **kwargs):
        # Native function shuffles once for all arrays. The appended row-ID audit
        # vector allows direct confirmation of membership without changing input data.
        split = train_test_split(*arrays, np.arange(len(arrays[0])), **kwargs)
        observed.append((split[-2], split[-1]))
        return split[:-2]

    with logfile.open("w", encoding="utf-8") as fp, redirect_stdout(fp), \
            patch.object(gradient_boosting, "train_test_split", audit_split):
        start = perf_counter()
        model.fit(train_x, train_y, sample_weight=weights)
        fit_seconds = perf_counter()-start
    if len(observed) != 1 or int(model._random_seed) != hgb_seed:
        raise AssertionError("Unexpected native early-stopping protocol.")
    np.testing.assert_array_equal(observed[0][0], grow)
    np.testing.assert_array_equal(observed[0][1], stop)
    times = []
    for i in range(5):
        start = perf_counter()
        prediction = model.predict(eval_x)
        times.append(perf_counter()-start)
        if i == 0:
            first = prediction
        else:
            np.testing.assert_array_equal(prediction, first)
    predict_seconds = float(np.median(times))
    return first, dict(n_iter=int(model.n_iter_), weight_seconds=weight_seconds, fit_seconds=fit_seconds,
                       predict_seconds=predict_seconds, total_seconds=weight_seconds+fit_seconds+predict_seconds), times


def old_models(rf_dir, hgb_dir, eval_ids, truth, current, proto, out):
    rows, group_rows, checks = [], [], []
    config = [("RF", rf_dir, "n_jobs", "njobs"), ("HGBR", hgb_dir, "openmp_threads", "threads")]
    for name, folder, field, prefix in config:
        summary = read(folder/"summary.json")
        if (summary["split_indices_sha256"] != proto["split_sha256"] or
                (summary["train_rows"],summary["test_rows"],summary["feature_count"]) != (35000,15000,128)):
            raise AssertionError(f"Unexpected historical protocol for {name}.")
        hist = pd.read_csv(folder/"metrics.csv").set_index(field)
        for threads in (1,2,4):
            file = folder/f"test_predictions_{prefix}{threads}.csv"
            old = pd.read_csv(file, float_precision="round_trip").set_index("node_id", verify_integrity=True)
            assert len(old) == len(eval_ids)
            old = old.loc[eval_ids]
            np.testing.assert_array_equal(old.true_year, truth)
            pred = old.predicted_year.to_numpy()
            score, by_group = evaluation(proto, truth, pred)
            old_scores = hist.loc[threads,["mae_years","r2"]].to_numpy(dtype=float)
            np.testing.assert_allclose([score["mae"],score["r2"]], old_scores, atol=1e-12,rtol=0)
            rows.append(dict(model=name, threads_or_jobs=threads, test_count=len(truth), **score,
                             old_fit_seconds=hist.at[threads,"model_fit_seconds"], old_predict_seconds=hist.at[threads,"predict_seconds"]))
            if threads == 4:
                group_rows.extend(dict(model=name, **row) for row in by_group)
            record = dict(model=name, thread_or_jobs=threads, validated_ids_and_years=len(truth), prediction_csv_sha256=digest(file),
                          split_sha256=summary["split_indices_sha256"], mean_absolute_error_recomputed=score["mae"])
            if name=="HGBR" and threads==4:
                record["largest_old_vs_new_prediction_difference"] = float(np.max(np.abs(pred-current)))
                np.testing.assert_array_equal(pred, current)
            checks.append(record)
    pd.DataFrame(rows).to_csv(out/"legacy_model_comparison.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out/"legacy_by_era_four_threads.csv", index=False)
    write(out/"legacy_audit.json", checks)


def run(args):
    protocol = read(PROTOCOL)
    if sklearn.__version__ != protocol["sklearn_version"] or _openmp_effective_n_threads()!=4:
        raise RuntimeError(f"Expected sklearn 1.6.1 and OpenMP4. Actual {sklearn.__version__}/{_openmp_effective_n_threads()}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a new or empty output directory.")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    out=args.output_dir
    metadata=read(args.prepared/"summary.json")
    if metadata["split_sha256"]!=protocol["split_sha256"]:
        raise ValueError("Wrong course split")
    for filename, expected in protocol["prepared_files"].items():
        if digest(args.prepared/filename)!=expected:
            raise ValueError(f"Course input differs: {filename}")
    write(out/"started.json", dict(started_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=digest(PROTOCOL),
                                  script_sha256=digest(Path(__file__)), python=platform.python_version(), sklearn=sklearn.__version__,
                                  numpy=np.__version__, pandas=pd.__version__, native_pools=threadpool_info(),
                                  env_threads={k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS")}))
    features=np.load(args.prepared/"X.npy",mmap_mode="r")
    year=np.load(args.prepared/"years.npy",mmap_mode="r")
    records, groups, training_weights, batches, paired=[],[],[],[],[]
    with np.load(args.prepared/"split_ids.npz") as ids, (out/"run.log").open("w",encoding="utf8",buffering=1) as log:
        def record(msg):
            print(msg,flush=True)
            print(msg,file=log)
        stages=[("validation","tuning_train","validation",28000,7000),("test","outer_train","outer_test",35000,15000)]
        for stage, train_key, test_key, n_train, n_eval in stages:
            train, evaluate=ids[train_key],ids[test_key]
            assert (len(train),len(evaluate))==(n_train,n_eval)
            assert np.intersect1d(train,evaluate).size==0
            tx,ty,ex,ey=features[train],year[train],features[evaluate],year[evaluate]
            grow,stop,seed=split_inside(train,protocol["model"])
            _, labels, counts, weights=weighting(ty,grow,protocol)
            for i,name in enumerate(protocol["groups"]):
                training_weights.append(dict(stage=stage,era=name,grow_support=int(counts[i]),stop_support=int(np.count_nonzero(labels[stop]==i)),
                                             train_input_support=int(np.sum(labels==i)),weight=float(weights[i]),
                                             grow_ids_sha256=ids_hash(train[grow]),stop_ids_sha256=ids_hash(train[stop])))
            predictions={}
            for repeat,schedule in enumerate(protocol["order"][stage],1):
                for pos,condition in enumerate(schedule,1):
                    tag=f"{stage}_{repeat}_{condition}"
                    pred, timing, times=fit_one(protocol,condition,tx,ty,ex,grow,stop,seed,out/(tag+"_fit.log"))
                    if condition in predictions:
                        np.testing.assert_array_equal(pred,predictions[condition])
                    predictions[condition]=pred
                    metrics, grouped=evaluation(protocol,ey,pred)
                    key=dict(stage=stage,repeat=repeat,order=pos,condition=condition)
                    records.append(dict(**key,support=len(ey),**metrics,**timing))
                    groups.extend(dict(**key,**row) for row in grouped)
                    batches.extend(dict(**key,call=i,seconds=t) for i,t in enumerate(times,1))
                    record(f"{tag} eval={len(ey)} grow={len(grow)} stop={len(stop)} iter={timing['n_iter']} "
                           f"MAE={metrics['mae']:.6f} RMSE={metrics['rmse']:.6f} macro_era_MAE={metrics['macro_era_mae']:.6f} "
                           f"fit={timing['fit_seconds']:.4f}s predict={timing['predict_seconds']:.4f}s")
            np.savez_compressed(out/(stage+"_predictions.npz"),node_id=evaluate,truth=ey,**predictions)
            ae0, ae1=np.abs(predictions["none"]-ey),np.abs(predictions["era_sqrt"]-ey)
            memberships=np.searchsorted(protocol["year_breaks"],ey,side="right")
            for i, name in enumerate(["all"]+protocol["groups"]):
                mask=np.ones(len(ey),dtype=bool) if i==0 else memberships==i-1
                diff=(ae1-ae0)[mask]
                paired.append(dict(stage=stage,era=name,support=int(mask.sum()),closer=int((diff<0).sum()),
                                   farther=int((diff>0).sum()),tied=int((diff==0).sum()),delta_mae=diff.mean()))
            if stage=="validation":
                val=pd.DataFrame(records).set_index("condition")
                selection={f"lowest_{metric}":val[metric].idxmin() for metric in ("macro_era_mae","mae")}
                write(out/"selection_before_outer.json",dict(locked_utc=datetime.now(timezone.utc).isoformat(),**selection))
                record(f"Decision before historical outer comparison: {selection}")
    all_runs=pd.DataFrame(records)
    by_era=pd.DataFrame(groups)
    all_runs.to_csv(out/"runs.csv",index=False)
    by_era.to_csv(out/"by_era_runs.csv",index=False)
    values=["support","mae","rmse","r2","bias","macro_era_mae","n_iter","weight_seconds","fit_seconds","predict_seconds","total_seconds"]
    all_runs.groupby(["stage","condition"],sort=False)[values].mean().to_csv(out/"summary.csv")
    by_era.groupby(["stage","condition","era"],sort=False)[["support","mae","rmse","bias","r2"]].mean().to_csv(out/"by_era_summary.csv")
    pd.DataFrame(training_weights).to_csv(out/"training_era_weights.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(batches).to_csv(out/"prediction_timing.csv",index=False)
    with np.load(out/"test_predictions.npz") as test:
        old_models(args.rf_dir, args.hgb_dir, test["node_id"], test["truth"], test["none"], protocol, out)
    write(out/"completed.json",dict(complete=True,fits=len(records),actual_native_split_matches_all_fits=True,
                                    repeat_predictions_identical=True,legacy_models_aligned=True,finished_utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,required=True,help="Directory containing course prepared arrays and summary.json.")
    parser.add_argument("--rf-dir",type=Path,required=True,help="Original Step09 regression run.")
    parser.add_argument("--hgb-dir",type=Path,required=True,help="Original Step10 regression run.")
    parser.add_argument("--output-dir",type=Path,required=True,help="Empty output location.")
    run(parser.parse_args())

