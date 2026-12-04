"""Independently recompute year-error tables and draw the report figure."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ERA = ["≤2009","2010—2014","2015—2017","≥2018"]


def validate(folder):
    scores = pd.read_csv(folder/"runs.csv")
    grouped = pd.read_csv(folder/"by_era_runs.csv")
    means = pd.read_csv(folder/"summary.csv").set_index(["stage","condition"])
    pair = pd.read_csv(folder/"paired.csv").set_index(["stage","era"])
    counts = pd.read_csv(folder/"training_era_weights.csv")
    timing = pd.read_csv(folder/"prediction_timing.csv")
    compared = []
    max_delta = 0.0
    for stage in ("validation", "test"):
        weights=counts[counts.stage==stage]
        np.testing.assert_allclose(np.average(weights.weight, weights=weights.grow_support),1,rtol=0,atol=1e-13)
        expected=1/np.sqrt(weights.grow_support)
        np.testing.assert_allclose(weights.weight,expected/np.average(expected,weights=weights.grow_support),rtol=0,atol=1e-13)
        with np.load(folder/(stage+"_predictions.npz")) as pred:
            y=pred["truth"]
            assert len(np.unique(pred["node_id"])) == len(y)
            masks=[y<=2009,(y>=2010)&(y<=2014),(y>=2015)&(y<=2017),y>=2018]
            assert all(np.sum(masks,axis=0)==1)
            for cond in ("none","era_sqrt"):
                z=pred[cond]
                check = {"mae":mean_absolute_error(y,z), "rmse":np.sqrt(mean_squared_error(y,z)),
                         "r2":r2_score(y,z), "bias":np.average(z-y), "macro_era_mae":np.mean([mean_absolute_error(y[m],z[m]) for m in masks])}
                sv=scores[(scores.stage==stage)&(scores.condition==cond)]
                for key,value in check.items():
                    max_delta=max(max_delta,np.abs(sv[key].to_numpy()-value).max())
                    np.testing.assert_allclose(sv[key],value,rtol=0,atol=1e-12)
                    np.testing.assert_allclose(means.loc[(stage,cond),key],value,rtol=0,atol=1e-12)
                for _,row in sv.iterrows():
                    iteration = row["repeat"]
                    t=timing[(timing.stage==stage)&(timing.condition==cond)&(timing["repeat"]==iteration)]
                    assert len(t)==5
                    np.testing.assert_allclose(row.predict_seconds,t.seconds.median(),atol=1e-12,rtol=0)
                    np.testing.assert_allclose(row.total_seconds,row.weight_seconds+row.fit_seconds+row.predict_seconds,atol=1e-12,rtol=0)
                for key in ("weight_seconds","fit_seconds","predict_seconds","total_seconds"):
                    np.testing.assert_allclose(means.loc[(stage,cond),key],sv[key].mean(),rtol=0,atol=1e-12)
                for era,m in zip(ERA,masks):
                    tab=grouped[(grouped.stage==stage)&(grouped.condition==cond)&(grouped.era==era)]
                    assert (tab.support==m.sum()).all()
                    for key,v in [("mae",mean_absolute_error(y[m],z[m])),("rmse",np.sqrt(mean_squared_error(y[m],z[m]))),("bias",(z[m]-y[m]).mean())]:
                        np.testing.assert_allclose(tab[key],v,atol=1e-12,rtol=0)
                compared.append(dict(stage=stage,condition=cond,papers=len(y)))
            delta=np.abs(pred["era_sqrt"]-y)-np.abs(pred["none"]-y)
            for era,m in zip(["all"]+ERA,[np.ones(len(y),dtype=bool)]+masks):
                row=pair.loc[(stage,era)]
                assert (row.support,row.closer,row.farther,row.tied)==(m.sum(),(delta[m]<0).sum(),(delta[m]>0).sum(),(delta[m]==0).sum())
    checks=dict(compared=compared,single_fit_rows_checked=len(scores),era_run_rows_checked=len(grouped),
                raw_prediction_time_calls_checked=len(timing),maximum_overall_metric_difference=float(max_delta),passed=True)
    (folder/"independent_check.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding="utf8")


def plot(folder, target=None):
    plt.rcParams["font.family"]=next(f for f in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","DejaVu Sans")
                                     if f in {x.name for x in font_manager.fontManager.ttflist})
    plt.rcParams["axes.unicode_minus"]=False
    data=pd.read_csv(folder/"by_era_summary.csv").query("stage=='test'")
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    pos=np.arange(4)
    supports=data[data.condition=="none"].set_index("era").loc[ERA,"support"]
    for ax,metric,title in zip(axes,["mae","bias"],["平均错估多少年","平均估早或估晚多少年"]):
        for j,(mode,label,color) in enumerate([("none","各论文等权","#47718A"),("era_sqrt","年代分组加权","#B16337")]):
            values=data[data.condition==mode].set_index("era").loc[ERA,metric]
            ax.bar(pos+(j-.5)*.32,values,width=.31,color=color,label=label,zorder=2)
        ax.set_xticks(pos,labels=["≤2009\n817篇","2010–14\n2,789篇","2015–17\n4,416篇","≥2018\n6,978篇"])
        ax.set_ylabel("MAE（年）" if metric=="mae" else "预测减实际（年）")
        ax.set_title(title,loc="left",fontsize=12)
        ax.axhline(0,color="#343a40",linewidth=.85)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    np.testing.assert_array_equal(supports.to_numpy(),[817,2789,4416,6978])
    axes[0].legend(frameon=False,fontsize=9,loc="upper right")
    target = target or (folder/"年份分组加权_测试误差与方向.png")
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=220)
    plt.close(fig)


def write_replay(folder):
    log = folder / "run.log"
    raw = log.read_bytes()
    digest = sha256(raw).hexdigest()
    rows = raw.decode("utf8").splitlines()
    content = "\n".join(f"<li>{escape(line)}</li>" for line in rows)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>年份回归年代加权 · 本机运行日志</title>
<style>body{{margin:28px 34px;color:#192d39;font-family:'Microsoft YaHei',sans-serif}}h1{{font-size:25px}}
p,footer{{font-size:15px}}ol{{padding:0;list-style:none}}li{{font:15px/1.45 Consolas,monospace;
color:#173843;background:#f1f5f5;border-bottom:1px solid #cbd9d9;padding:7px 9px;overflow-wrap:anywhere}}
footer{{color:#536671}}a{{color:#245a70}}</style><h1>发表年份回归 · 年代加权的 CPU 运行日志</h1>
<p>本页在运行结束后逐行回放本机标准输出。none 为等权训练，era_sqrt 为按年代加权。</p>
<ol>{content}</ol><footer><a href="run.log">打开原始 run.log</a>　文件 SHA-256　{digest}</footer></html>"""
    (folder/"运行日志回放.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result_dir",type=Path)
    parser.add_argument("--plot-only",action="store_true")
    parser.add_argument("--plot-output",type=Path)
    args=parser.parse_args()
    if not args.plot_only:
        validate(args.result_dir)
        write_replay(args.result_dir)
    plot(args.result_dir,args.plot_output)

