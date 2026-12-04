"""Replot the fixed OOF calibration diagnostics from the two released aggregate CSV files."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND","Agg")
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def plot(results, target):
    for family in ["Microsoft YaHei","Noto Sans CJK SC","SimHei"]:
        if any(f.name==family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"]=[family];break
    plt.rcParams["axes.unicode_minus"]=False
    plt.rcParams["svg.fonttype"]="none"
    bins=rows(results/"oof_prediction_bins.csv")
    groups=[r for r in rows(results/"paired_metrics.csv") if r["metric"]=="bias" and r["group"]!="all"]
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.8),layout="constrained")
    a,c=axes
    a.axhline(0,color="#666",linewidth=.8)
    a.plot([float(r["mean_prediction"]) for r in bins],[float(r["mean_prediction_minus_truth"]) for r in bins],
           marker="o",color="#12656d",linewidth=1.5)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5))
    a.set(xlabel="按折外预测分组的平均预测年份",ylabel="平均预测年份 − 真实年份（年）",
          title="按预测年份排序的五组折外残差")
    c.axvline(0,color="#666",linewidth=.8)
    for i,r in enumerate(groups):
        d,l,h=[float(r[k]) for k in ("delta","lower95","upper95")]
        c.errorbar(d,i,xerr=[[d-l],[h-d]],fmt="o",color="#9f4a24",linewidth=1.6,capsize=3)
    labels=["≤2009","2010–2014","2015–2017","≥2018"]
    c.set_yticks(range(4),[f"{g}（{r['n']}篇）" for g,r in zip(labels,groups)])
    c.invert_yaxis()
    c.set(xlabel="重标定后减去重标定前的有符号偏差（年）",title="验证论文的年代偏差变化与95%区间")
    for ax in axes:
        ax.grid(axis="y",alpha=.17)
        for side in ("top","right"):ax.spines[side].set_visible(False)
    target.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(target,dpi=210,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"实测结果")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"图表"/"折外残差与验证年代偏差.png")
    arg=parser.parse_args();plot(arg.results,arg.output)

