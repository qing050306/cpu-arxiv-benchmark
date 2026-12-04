"""Evaluate a frozen, two-parameter OOF calibration on the historical 7K validation set."""
import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "4"
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
from threadpoolctl import threadpool_info


HERE = Path(__file__).resolve().parent
GROUPS = ("all", "<=2009", "2010-2014", "2015-2017", ">=2018")
METRICS = ("mae", "rmse", "bias", "absolute_bias")


def get_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def put_json(p, payload):
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def put_csv(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def linear(pred, truth):
    center_y, center_p = float(np.mean(truth)), float(np.mean(pred))
    x = pred - center_p
    denominator = x @ x
    if denominator <= 0:
        raise ValueError("Constant OOF predictions; no identifiable slope")
    slope = float(x @ (truth - center_y) / denominator)
    return center_y - slope * center_p, slope


def affine(pair, predictions):
    return pair[0] + pair[1] * predictions


def masks_for(y):
    groups = np.searchsorted([2010, 2015, 2018], y, side="right")
    return [np.ones(len(y), dtype=bool)] + [groups == g for g in range(4)]


def evaluation(y, pred):
    errors = pred - y
    def one(mask):
        e = errors[mask]
        if not len(e):
            raise ValueError("Empty fixed year group.")
        return [np.abs(e).mean(), np.sqrt(np.mean(e**2)), e.mean(), abs(e.mean())]
    return np.array([one(mask) for mask in masks_for(y)])


def score_intervals(y, before, after, samples, seed):
    initial, calibrated = evaluation(y, before), evaluation(y, after)
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, len(GROUPS),len(METRICS)))
    for i in range(samples):
        take = rng.integers(len(y), size=len(y))
        draws[i] = evaluation(y[take], after[take]) - evaluation(y[take], before[take])
    ci = np.quantile(draws, [.025,.975], axis=0)
    rows = []
    for group_index, (group, mask) in enumerate(zip(GROUPS, masks_for(y))):
        for metric_index, metric in enumerate(METRICS):
            a,b=initial[group_index,metric_index],calibrated[group_index,metric_index]
            rows.append(dict(group=group, n=int(mask.sum()), metric=metric, before=float(a),
                             calibrated=float(b), delta=float(b-a), lower95=float(ci[0,group_index,metric_index]),
                             upper95=float(ci[1,group_index,metric_index])))
    # Sum over the four absolute group-wise signed biases, keeping their membership paired in every bootstrap.
    for multiplier,label in [(1, "sum_of_absolute_group_biases"), (.25, "mean_absolute_group_bias")]:
        a,b=multiplier*initial[1:,3].sum(),multiplier*calibrated[1:,3].sum()
        low,high=np.quantile(multiplier*draws[:,1:,3].sum(axis=1),[.025,.975])
        rows.append(dict(group="four_eras", n=len(y),metric=label, before=float(a),calibrated=float(b),
                         delta=float(b-a),lower95=float(low),upper95=float(high)))
    return rows


def remove_oldest(y, ids):
    eligible = np.ones(len(y), dtype=bool)
    # Actual publication years are tied. The paper ID only breaks ties for an exact one-percent trim.
    eligible[np.lexsort((ids,y))[:int(math.ceil(.01*len(y)))]]=False
    return eligible


def fit_and_predict(params, X, y, evaluation_x, logfile):
    estimator=HistGradientBoostingRegressor(**params)
    with logfile.open("w",encoding="utf-8") as f, redirect_stdout(f):
        start=perf_counter()
        estimator.fit(X,y)
        fit_duration=perf_counter()-start
    start=perf_counter()
    pred=estimator.predict(evaluation_x)
    predict_duration=perf_counter()-start
    return pred, dict(rounds=int(estimator.n_iter_),fit_seconds=fit_duration,
                      held_out_predict_seconds=predict_duration)


def bounded_slope_ci(x,y,repetitions,seed):
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(repetitions):
        take=rng.integers(len(y),size=len(y))
        values.append(linear(x[take],y[take])[1])
    return [float(t) for t in np.quantile(values,[.025,.975])]


def run(run_dir, history, out):
    proto = get_json(HERE/"protocol.json")
    historical_predictions = history/"validation_predictions.npz"
    historical_params = get_json(history/"protocol.json")["course_parameters"]
    prep = run_dir/"prepared"
    model_params = dict(historical_params)
    if (sklearn.__version__,model_params["loss"],model_params["random_state"]) != ("1.6.1","squared_error",42):
        raise ValueError("Unexpected sklearn version or historical HGBR configuration")
    pools = threadpool_info()
    if _openmp_effective_n_threads()!=4 or any(r["num_threads"]!=1 for r in pools if r["user_api"]=="blas"):
        raise ValueError(f"Unexpected CPU thread configuration: {pools}")
    if get_json(prep/"summary.json")["split_sha256"]!=proto["split_sha256"]:
        raise ValueError("Unexpected historical split")
    if digest(historical_predictions)!=proto["history_validation_npz_sha256"]:
        raise ValueError("Unexpected archived validation predictions")
    with np.load(prep/"split_ids.npz",allow_pickle=False) as ix:
        train_idx,valid_idx=ix["tuning_train"],ix["validation"]
    if len(train_idx)!=28000 or len(valid_idx)!=7000 or len(np.unique(np.r_[train_idx,valid_idx]))!=35000:
        raise ValueError("Incorrect training or validation membership")
    X=np.load(prep/"X.npy",mmap_mode="r",allow_pickle=False)
    year=np.load(prep/"years.npy",mmap_mode="r",allow_pickle=False)
    x,y=X[train_idx],year[train_idx]
    xv,yv=X[valid_idx],year[valid_idx]
    with np.load(historical_predictions,allow_pickle=False) as ref:
        np.testing.assert_array_equal(valid_idx,ref["node_id"])
        np.testing.assert_array_equal(yv,ref["truth"])
        gold=ref["squared_error"]
    if x.shape!=(28000,128) or xv.shape!=(7000,128) or x.dtype!=np.float32:
        raise ValueError("Unexpected local feature shape or dtype")
    out.mkdir(parents=True,exist_ok=True)
    # Exclusive creation rejects competing or accidental repeat runs in the same result directory.
    with (out/"started.json").open("x",encoding="utf-8") as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=digest(HERE/"protocol.json"),
                       script_sha256=digest(Path(__file__)), sklearn=sklearn.__version__, numpy=np.__version__,
                       training_id_hash=id_hash(train_idx),validation_id_hash=id_hash(valid_idx),
                       historical_model=model_params,threadpools=pools),f,indent=2)
    with (out/"run.log").open("x",encoding="utf-8",buffering=1) as log:
        def announce(msg):
            print(msg,flush=True);print(msg,file=log,flush=True)
        announce("Fixed split: 28,000 tuning-train / 7,000 historical validation, 128 input features.")
        oof=np.full(len(y),np.nan); fold=np.full(len(y),-1,dtype=int); fold_rows=[];split=KFold(5,shuffle=True,random_state=42)
        t0=perf_counter()
        for k,(tr,ev) in enumerate(split.split(x),start=1):
            if (len(tr),len(ev))!=(22400,5600) or np.any(fold[ev]!=-1) or np.intersect1d(tr,ev).size:
                raise AssertionError("Overlapping OOF prediction assignments")
            ph,t=fit_and_predict(model_params,x[tr],y[tr],x[ev],out/f"fold{k}_fit.log")
            fold[ev]=k; oof[ev]=ph
            fold_rows.append(dict(fold=k,train_rows=len(tr),held_out_rows=len(ev),train_ids_sha256=id_hash(train_idx[tr]),
                                  held_out_ids_sha256=id_hash(train_idx[ev]),**t))
            announce(f"OOF fold {k}: {len(tr)} train, {len(ev)} held out, rounds={t['rounds']}, fit={t['fit_seconds']:.3f}s")
        oof_seconds=perf_counter()-t0
        if not np.isfinite(oof).all() or not np.all(fold>=1):
            raise ValueError("OOF coverage incomplete")
        t=perf_counter(); line=linear(oof,y); ols_seconds=perf_counter()-t
        slope_positive=line[1]>0
        diagnostic_line=line if slope_positive else (0.0,1.0)
        for row in fold_rows:
            take=fold==row["fold"]
            row["fold_intercept"],row["fold_slope"]=linear(oof[take],y[take])
        put_csv(out/"folds.csv",fold_rows)
        validation0,baseline_time=fit_and_predict(model_params,x,y,xv,out/"full_28k_fit.log")
        base_diff=float(abs(validation0-gold).max())
        np.testing.assert_allclose(validation0,gold,rtol=0,atol=1e-10)
        t=perf_counter(); validation1=affine(diagnostic_line,validation0); single_transform=perf_counter()-t
        durations=[]
        for _ in range(100):
            t=perf_counter(); repeated=affine(diagnostic_line,validation0); durations.append(perf_counter()-t)
        np.testing.assert_array_equal(repeated,validation1)
        np.savez_compressed(out/"training_oof.npz",node_id=train_idx,year=y,fold=fold,prediction=oof)
        np.savez_compressed(out/"validation_only.npz",node_id=valid_idx,year=yv,before=validation0,after=validation1)
        # All choices above are frozen; information below is for diagnosis.
        t=perf_counter(); bs=proto["resampling"]
        slope_ci=bounded_slope_ci(oof,y,bs["bootstrap_replicates"],bs["conditional_slope_seed"])
        scores=score_intervals(yv,validation0,validation1,bs["bootstrap_replicates"],bs["validation_seed"])
        bootstrap_seconds=perf_counter()-t
        put_csv(out/"paired_metrics.csv",scores)
        keep=remove_oldest(y,train_idx)
        trimmed=linear(oof[keep],y[keep])
        qcuts=np.quantile(oof,[.2,.4,.6,.8])
        qindex=np.searchsorted(qcuts,oof,side="right")
        bins=[]
        for g in range(5):
            m=qindex==g
            bins.append(dict(prediction_bin=g+1,n=int(m.sum()),mean_truth=float(y[m].mean()),
                             mean_prediction=float(oof[m].mean()),mean_prediction_minus_truth=float((oof[m]-y[m]).mean())))
        put_csv(out/"oof_prediction_bins.csv",bins)
        oof0,oof1=evaluation(y,oof),evaluation(y,affine(diagnostic_line,oof))
        by={(r["group"],r["metric"]):r for r in scores}
        age=by[("<=2009","bias")]; late=by[(">=2018","bias")]; mae=by[("all","mae")]; rmse=by[("all","rmse")]
        tail_y=int(y[~keep].max())
        result=dict(protocol_sha256=digest(HERE/"protocol.json"),completed_utc=datetime.now(timezone.utc).isoformat(),
                    calibration=dict(intercept=line[0],slope=line[1],positive=slope_positive,slope_conditional_ci95=slope_ci,
                                     fold_slopes=[r["fold_slope"] for r in fold_rows],
                                     winsorization_used=False,oldest_removed=int((~keep).sum()),oldest_cutoff_year=tail_y,
                                     cutoff_ties_removed=int(((~keep)&(y==tail_y)).sum()),all_cutoff_ties=int((y==tail_y).sum()),
                                     trimmed_intercept=trimmed[0],trimmed_slope=trimmed[1]),
                    train_oof_metrics=dict(before_mae=float(oof0[0,0]),after_mae=float(oof1[0,0]),
                                           before_rmse=float(oof0[0,1]),after_rmse=float(oof1[0,1])),
                    validation=dict(rows=len(yv),historical_square_max_difference_years=base_diff,baseline_rounds=baseline_time["rounds"],
                                    overall_mae=mae,overall_rmse=rmse,early_bias=age,late_bias=late,
                                    grouped_absolute_bias_sum=by[("four_eras","sum_of_absolute_group_biases")]),
                    diagnostics=dict(slope_ci_contains_one=slope_ci[0]<=1<=slope_ci[1],slope_within_0p02_of_one=abs(line[1]-1)<.02,
                                     trimmed_slope_within_0p02_of_one=abs(trimmed[1]-1)<.02,
                                     number_fold_slopes_above_one=sum(1 for r in fold_rows if r["fold_slope"]>1),
                                     validation_mae_reaches_2p2951=mae["calibrated"]<=2.2951,
                                     validation_mae_difference_ci_contains_zero=mae["lower95"]<=0<=mae["upper95"],
                                     validation_rmse_at_or_above_3p374=rmse["calibrated"]>=3.3740),
                    timing=dict(folds_fit_seconds_sum=sum(r["fit_seconds"] for r in fold_rows),
                                folds_predict_seconds_sum=sum(r["held_out_predict_seconds"] for r in fold_rows),
                                oof_loop_seconds=oof_seconds,calibration_fit_seconds=ols_seconds,
                                extra_training_seconds=oof_seconds+ols_seconds,main_fit_seconds=baseline_time["fit_seconds"],
                                validation_prediction_seconds=baseline_time["held_out_predict_seconds"],
                                validation_transform_seconds=single_transform,
                                validation_transform_seconds_median_100=float(np.median(durations)),bootstrap_seconds=bootstrap_seconds))
        put_json(out/"summary.json",result)
        announce(f"b={line[1]:.6f} [{slope_ci[0]:.6f}, {slope_ci[1]:.6f}]; raw validation reproduces archive (max diff {base_diff:g} years).")
        for key in ("mae","rmse"):
            r=by[("all",key)]
            announce(f"Validation {key}: {r['before']:.6f} to {r['calibrated']:.6f}; paired delta {r['delta']:+.6f} [{r['lower95']:+.6f}, {r['upper95']:+.6f}]")
        announce(f"Extra training wall time={oof_seconds+ols_seconds:.4f}s. Bootstrap time reported separately. No outer test evaluation.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir",type=Path,required=True)
    cli.add_argument("--history-dir",type=Path,required=True)
    cli.add_argument("--output",type=Path,default=HERE/"实测结果")
    a=cli.parse_args()
    run(a.run_dir,a.history_dir,a.output)


