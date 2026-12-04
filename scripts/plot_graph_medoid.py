"""Plot representative-run centralities and five independent-seed comparisons."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd


def draw(folder, output):
    central = pd.read_csv(folder/"formation_centrality.csv").sort_values("rank_mu")
    held = pd.read_csv(folder/"heldout_ari.csv").sort_values("probe_seed")
    selected = json.loads((folder/"selection.json").read_text(encoding="utf-8"))
    medoid = selected["candidate_seed"]
    if len(central)!=20 or set(held.probe_seed)!=set(range(100,105)) or central.iloc[0].seed!=medoid:
        raise ValueError("Unexpected formation or holdout records.")
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC"] if n in installed),None)
    if not font:
        raise RuntimeError("Install a Chinese font for the figure.")
    with plt.rc_context({"font.family":"sans-serif","font.sans-serif":[font,"DejaVu Sans"],"font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"svg.fonttype":"none"}):
        fig,(left,right)=plt.subplots(1,2,figsize=(9.7,3.9),layout="constrained")
        left.scatter(central.rank_mu,central.mu,s=21,color="#aab1b4",zorder=2)
        for seed,color,label in [(42,"#b06030","原方案 42"),(medoid,"#216581",f"候选 {medoid}")]:
            row=central.loc[central.seed==seed].iloc[0]
            left.scatter([row.rank_mu],[row.mu],s=52,color=color,label=label,zorder=4)
        left.axhline(central.mu.median(),color="#59666b",ls="--",lw=1,label="20 次中心性的中位数")
        left.set_title("（a）形成集内的代表性",loc="left")
        left.set_xlabel("按平均 ARI 排名（1 为最高）")
        left.set_ylabel("与其余 19 次分区的平均 ARI")
        left.set_xticks([1,5,10,15,20]);left.set_xlim(0,21)
        left.margins(y=.16);left.grid(axis="y",alpha=.18);left.set_axisbelow(True)
        left.legend(frameon=False,fontsize=8,loc="lower left")
        y=np.arange(len(held))
        right.hlines(y,held.ari_to_42,held.ari_to_medoid,color="#acb2b5",lw=1.5,zorder=1)
        right.scatter(held.ari_to_42,y,s=44,marker="o",facecolor="white",edgecolor="#b06030",lw=1.5,
                      label="与原方案 42",zorder=3)
        right.scatter(held.ari_to_medoid,y,s=32,marker="D",color="#216581",label=f"与候选 {medoid}",zorder=4)
        right.set_yticks(y,[str(s) for s in held.probe_seed]);right.set_ylim(5.7,-.55)
        right.set_xlabel("与留出分区的 ARI");right.set_ylabel("留出种子")
        right.set_title("（b）未参与选择的五次运行",loc="left")
        right.margins(x=.16);right.grid(axis="x",alpha=.18);right.set_axisbelow(True)
        right.legend(frameon=False,fontsize=8,loc="lower right")
        output.parent.mkdir(parents=True,exist_ok=True)
        for suffix in [".png",".svg"]:
            fig.savefig(output.with_suffix(suffix),dpi=300,facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="Figure stem (PNG and SVG will be written)")
    args=parser.parse_args()
    draw(args.results_dir,args.output)
