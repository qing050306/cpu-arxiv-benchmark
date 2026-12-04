"""Independent verification of saved validation predictions, calibration, fold membership and CIs."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from sklearn.model_selection import KFold


HERE = Path(__file__).resolve().parent


def sha_array(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def close(a, b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)


def verify(run_dir, history, output):
    p=json.loads((HERE/"protocol.json").read_text(encoding="utf-8"))
    s=json.loads((output/"summary.json").read_text(encoding="utf-8"))
    seed=p["resampling"]
    with np.load(output/"training_oof.npz",allow_pickle=False) as o, np.load(output/"validation_only.npz",allow_pickle=False) as v:
        ids, year, pred, fold = o["node_id"],o["year"],o["prediction"],o["fold"]
        vi,vy,before,after=v["node_id"],v["year"],v["before"],v["after"]
    with np.load(history/"validation_predictions.npz",allow_pickle=False) as old:
        assert np.array_equal(vi,old["node_id"]) and np.array_equal(vy,old["truth"])
        assert np.array_equal(before,old["squared_error"])
    with np.load(run_dir/"prepared/split_ids.npz",allow_pickle=False) as frozen:
        assert np.array_equal(ids,frozen["tuning_train"]) and np.array_equal(vi,frozen["validation"])
    assert len(np.unique(np.r_[ids,vi]))==35000
    def fit(x,y):
        # A centered design and an SVD-based least-squares solve, independently of the closed form in the runner.
        centered=x-x.mean()
        intercept_at_mean,b=np.linalg.lstsq(np.column_stack([np.ones(len(x)),centered]),y,rcond=None)[0]
        return np.array([intercept_at_mean-b*x.mean(),b])
    coeff=fit(pred,year)
    close(coeff,[s["calibration"]["intercept"],s["calibration"]["slope"]])
    close(after,coeff[0]+coeff[1]*before)
    order=np.lexsort((ids,year))[280:]
    close(fit(pred[order],year[order]),[s["calibration"]["trimmed_intercept"],s["calibration"]["trimmed_slope"]])
    meta=read_csv(output/"folds.csv")
    for k,(tr,ev) in enumerate(KFold(5,shuffle=True,random_state=42).split(ids)):
        r=meta[k]
        assert np.array_equal(np.flatnonzero(fold==k+1),ev)
        assert sha_array(ids[tr])==r["train_ids_sha256"] and sha_array(ids[ev])==r["held_out_ids_sha256"]
        close(fit(pred[ev],year[ev]),[float(r["fold_intercept"]),float(r["fold_slope"])])
    # Independent frequency-weighted implementation of the same paired percentile bootstrap.
    count=seed["bootstrap_replicates"]
    choices=["all","<=2009","2010-2014","2015-2017",">=2018"]
    names=["mae","rmse","bias","absolute_bias"]
    era=np.digitize(vy,[2010,2015,2018])
    gates=[np.ones(len(vy),dtype=bool)]+[era==j for j in range(4)]
    weights=np.array(gates,dtype=float)
    err=np.array([before-vy,after-vy])
    def statistics(occurrences):
        n=weights@occurrences
        means=[]
        for z in err:
            bias=(weights@(occurrences*z))/n
            mae=(weights@(occurrences*np.abs(z)))/n
            rmse=np.sqrt((weights@(occurrences*z*z))/n)
            means.append(np.column_stack([mae,rmse,bias,np.abs(bias)]))
        return np.array(means)
    all_metrics=statistics(np.ones(len(vy)))
    rng=np.random.default_rng(seed["validation_seed"])
    bootstrap=np.empty((count,5,4))
    for i in range(count):
        counts=np.bincount(rng.integers(len(vy),size=len(vy)),minlength=len(vy))
        raw,cal=statistics(counts);bootstrap[i]=cal-raw
    low,hi=np.percentile(bootstrap,[2.5,97.5],axis=0)
    written=read_csv(output/"paired_metrics.csv")
    for row in written:
        label,name=row["group"],row["metric"]
        if label=="four_eras":
            factor=.25 if name.startswith("mean_") else 1
            vals=all_metrics[:,1:,3].sum(axis=1)*factor
            limits=np.percentile(bootstrap[:,1:,3].sum(axis=1)*factor,[2.5,97.5])
        else:
            j,k=choices.index(label),names.index(name)
            assert int(row["n"])==int(gates[j].sum())
            vals=all_metrics[:,j,k]; limits=[low[j,k],hi[j,k]]
        close([float(row[k]) for k in ["before","calibrated","delta","lower95","upper95"]],
              [vals[0],vals[1],vals[1]-vals[0],*limits])
    rng=np.random.default_rng(seed["conditional_slope_seed"])
    x=pred-pred.mean(); y=year-year.mean()
    sl=[]
    for _ in range(count):
        draw=np.bincount(rng.integers(len(x),size=len(x)),minlength=len(x))
        sx,sy=draw@x,draw@y
        sl.append((draw@(x*y)-sx*sy/len(x))/(draw@(x*x)-sx*sx/len(x)))
    close(np.percentile(sl,[2.5,97.5]),s["calibration"]["slope_conditional_ci95"])
    assert s["timing"]["extra_training_seconds"]==s["timing"]["oof_loop_seconds"]+s["timing"]["calibration_fit_seconds"]
    result={"verified":True,"oof_unique_rows":len(ids),"historical_validation_rows_reproduced_exactly":len(vy),
            "fold_complements_verified":5,"metric_rows_verified":len(written),"bootstrap_replicates_per_check":count,
            "conditional_slope_ci_verified":True,"validation_metric_ci_verified":True,
            "checks":"Independent centered least-squares and multiplicity-weighted resampling; no model training or outer test input."}
    (output/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--history-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=HERE/"实测结果")
    args=parser.parse_args()
    verify(args.run_dir,args.history_dir,args.output)

