"""Rebuild former classroom file interfaces locally from the portable benchmark."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import networkx as nx
import numpy as np

RF = Path("outputs/step09_rf_regression_baseline/20261102T164252071873Z")
HGB = Path("outputs/step10_hgbr_baseline/20261102T165714195789Z")
SPLIT = Path("outputs/step04_preprocessing/20261102T155449747985Z")
GRAPH_HASH = "6e129aa1767c947b2708ef046b08118d0b82bea1cf128255ad48a077c04ff69f"


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def put(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")


def legacy_inputs(run, dest):
    summary=get(run/"prepared/summary.json")
    if summary["sizes"]["outer_train"]!=35000 or summary["sizes"]["outer_test"]!=15000:
        raise ValueError("Expected the course full-size run.")
    common=dict(split_indices_sha256=summary["split_sha256"],train_rows=35000,test_rows=15000,
                feature_count=128,source_sha256=summary["raw_sha256"],
                provenance="Rebuilt from the local portable benchmark. Timing is for this local run.")
    put(dest/SPLIT/"summary.json",common)
    for directory, prefix, column, ids in [(RF,"njobs","n_jobs",["09_01_J1_s42","09_02_J2_s42","09_03_J4_s42"]),
                                          (HGB,"threads","openmp_threads",["10_01_T1_s42","10_02_T2_s42","10_03_T4_s42"])]:
        folder=dest/directory
        put(folder/"summary.json",common)
        rows=[]
        for parallel,trial_id in zip((1,2,4),ids):
            trial=run/"trials"/trial_id
            actual=get(trial/"result.json")
            assert (actual["trial_id"], actual["train_rows"], actual["eval_rows"])==(trial_id,35000,15000)
            source=trial/"predictions.csv"
            if hashlib.sha256(source.read_bytes()).hexdigest()!=actual["artifacts"][source.name]:
                raise ValueError(f"Damaged predictions for {trial_id}")
            shutil.copyfile(source,folder/f"test_predictions_{prefix}{parallel}.csv")
            rows.append({column:parallel,"seed":actual["seed"],"mae_years":actual["mae"],"r2":actual["r2"],
                         "model_fit_seconds":actual["fit_seconds"],"predict_seconds":actual["predict_seconds"]})
        with (folder/"metrics.csv").open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    edges=np.load(run/"prepared/edges.npy",mmap_mode="r",allow_pickle=False)
    rng=np.random.RandomState(42)
    rng.choice(169343,50000,replace=False)
    selected=rng.choice(169343,30000,replace=False).astype("<i4")
    mask=np.isin(edges[:,0],selected)&np.isin(edges[:,1],selected)
    filtered=np.asarray(edges[mask],dtype="<i8")
    graph=nx.Graph()
    graph.add_edges_from(filtered.tolist())
    nodes=np.array(list(graph),dtype="<i8")
    file=dest/"graph_input.npz"
    np.savez_compressed(file,selected_node_ids=selected,selected_raw_edge_row_ids=np.asarray(np.flatnonzero(mask),dtype="<i8"),
                        filtered_directed_edges=filtered,graph_node_order=nodes,
                        graph_edge_order=np.asarray(graph.edges,dtype="<i8"),excluded_isolate_node_ids=np.setdiff1d(selected,nodes))
    if hashlib.sha256(file.read_bytes()).hexdigest()!=GRAPH_HASH:
        raise ValueError("The rebuilt Step12 snapshot differs from the exact course fingerprint.")
    print(f"Regenerated six prediction interfaces and verified graph snapshot in {dest}.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    ns=parser.parse_args()
    if ns.output_dir.exists() and any(ns.output_dir.iterdir()):
        parser.error("Use a new or empty output location.")
    legacy_inputs(ns.run_dir,ns.output_dir)

