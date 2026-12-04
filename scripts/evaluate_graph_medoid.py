"""Evaluate Tianyan's representative single Louvain run, keeping new seeds separate."""
import argparse
from datetime import datetime, timezone
from itertools import combinations
from math import fsum
from pathlib import Path
import sys
from time import perf_counter

FORMATION = [42, *range(19)]
HOLDOUT = [100, 101, 102, 103, 104]
BASELINE_SHA = "7379ed38549a5660754986884ab264508492f1eb67e61d58fc42e2a969df2aea"
RULE = {
    "formation_seeds": FORMATION, "local_extra_validation_seeds": HOLDOUT,
    "methods": "NetworkX 3.2.1, original graph order, unit weights, gamma=1, threshold 1e-7; full original graph for Q, sorted nodes of original largest connected component for ARI.",
    "candidate": "Maximize mean ARI to the other 19 formation runs, computed without the diagonal. Exact ties prefer larger full-graph Q, then smaller seed.",
    "strict_adoption": "All required: mu(42) strictly below median formation centrality, candidate mu strictly higher than mu(42), ARI(candidate,42)<0.90, Q(candidate)>=Q(42). If any fails, keep 42. Prioritize the explicit retention table over the later optional 1-SD relaxation.",
    "q_spread": "100*(max Q - min Q)/abs(Q42); compare against 0.30 percent. Platform did not quantify 'low ARI' or 'large jumps in k', so report ARI and both community count distributions without inventing numeric gates. Q standard deviation reported only descriptively.",
    "percentile": "Weak empirical percentile = 100*count(mu<=mu42)/20; also report descending rank and below/equal counts.",
    "new_seed_check": "Freeze seed, Q and decision before running five additional local seeds. Report each held-out partition's ARI to candidate and to 42 on the giant and their paired difference. These additional seeds assess algorithm randomness on the fixed graph and never participate in selection.",
    "node_stability": "For each giant-component node, compare its community under candidate with its community in every other formation partition using intersection/union of node sets. Average its 19 Jaccards. Exclude candidate self-comparison. Report distribution and fixed descriptive intervals [0,.5),[.5,.75),[.75,.9),[.9,1]; local per-node records only.",
    "timing": "Single-thread sequential wall time. Report baseline fit+score/check, 19 extra fits and accompanying scores, 190 formation ARIs, selection, 5 held-out fits and scores, 10 held-out ARI calls, node Jaccard analysis and overall elapsed separately.",
}


def node_jaccard(a, b, np):
    _, ia, na = np.unique(a, return_inverse=True, return_counts=True)
    _, ib, nb = np.unique(b, return_inverse=True, return_counts=True)
    _, joint, totals = np.unique(ia * len(nb) + ib, return_inverse=True, return_counts=True)
    intersection = totals[joint]
    return intersection / (na[ia] + nb[ib] - intersection)


def run(data_dir, bench, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new or empty output directory.")
    out.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bench / "src"))
    sys.path.insert(0, str(bench / "scripts"))
    from tune_louvain_resolution import make_graph, evaluate
    from cpu_arxiv.io import file_hash, read_json, write_json
    from cpu_arxiv.runtime import check_versions, native_thread_status
    import numpy as np
    import networkx as nx
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score

    course = read_json(bench / "configs/course.json")
    params = next(t["parameters"] for s in course["stages"] for t in s["trials"] if t["id"] == "12_01_LOUVAIN_s42")
    if params != {"resolution": 1, "seed": 42, "threshold": 1e-7, "weight": "weight"}:
        raise ValueError("Classroom baseline parameters changed.")
    write_json(out / "protocol.json", {**RULE, "frozen_utc_before_runs": datetime.now(timezone.utc).isoformat(),
               "params": params, "python_versions": check_versions(course["versions"]), "thread_status": native_thread_status(1,1),
               "baseline_sha256_expected": BASELINE_SHA, "runner_sha256": file_hash(__file__),
               "graph_and_Q_source_sha256": file_hash(bench / "scripts/tune_louvain_resolution.py")})
    start_all = perf_counter()
    graph, graph_info, nodes, giant, edges = make_graph(data_dir, course)
    edge_pos = np.searchsorted(nodes, edges)
    degrees = np.array([graph.degree[u] for u in nodes])
    times = {"shared_graph_s": perf_counter()-start_all}
    labels, sub, runs = {}, {}, []
    with (out / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        def note(line):
            print(line, flush=True)
            print(line, file=log)

        def one(seed, stage):
            start = perf_counter()
            groups = nx.community.louvain_communities(graph, **{**params, "seed": seed})
            fit = perf_counter()-start
            start = perf_counter()
            part, metrics = evaluate(graph,groups,nodes,giant,edge_pos,degrees,1.0)
            if seed == 42 and (metrics["partition_sha256"] != BASELINE_SHA or metrics["community_count"] != 1624
                               or abs(metrics["q_common_1"]-0.7949586414567565)>1e-12):
                raise ValueError("Seed 42 failed node-by-node reproduction of the archived partition.")
            labels[seed], sub[seed] = part, part[giant]
            score = perf_counter()-start
            row = {"stage":stage,"seed":seed,"q_all":metrics["q_common_1"],"groups_all":metrics["community_count"],
                   "groups_giant":metrics["giant_community_count"],"largest_nodes":metrics["largest_community_nodes"],
                   "partition_sha256":metrics["partition_sha256"],"fit_s":fit,"score_and_check_s":score}
            runs.append(row)
            note(f"{stage} seed={seed}: Q={row['q_all']:.7f}, k={row['groups_all']}, giant_k={row['groups_giant']}, fit={fit:.4f}s")

        note(f"Fixed graph: nodes={len(nodes)}, edges={len(edges)}, giant={giant.sum()}; forming={FORMATION}, held-out={HOLDOUT}")
        for seed in FORMATION:
            one(seed,"formation")
        formation = pd.DataFrame(runs).set_index("seed")
        times.update(baseline_fit_s=formation.at[42,"fit_s"],baseline_score_and_archive_check_s=formation.at[42,"score_and_check_s"],
                     extra_19_fit_s=formation.drop(42).fit_s.sum(),extra_19_score_s=formation.drop(42).score_and_check_s.sum())
        start = perf_counter()
        pairs = {(a,b):adjusted_rand_score(sub[a],sub[b]) for a,b in combinations(FORMATION,2)}
        times["formation_190_ari_s"] = perf_counter()-start
        start = perf_counter()
        values = {s:fsum(x for k,x in pairs.items() if s in k)/19 for s in FORMATION}
        rank = sorted(FORMATION,key=lambda s:(-values[s],-formation.at[s,"q_all"],s))
        medoid = rank[0]
        mu = np.array([values[s] for s in FORMATION])
        ari_42 = pairs.get((42,medoid),1.0)
        q42 = formation.at[42,"q_all"]
        qgap = formation.q_all.max()-formation.q_all.min()
        flags = {"mu42_below_median":bool(values[42] < np.median(mu)),
                 "mu_candidate_gt_mu42":bool(values[medoid] > values[42]),
                 "ari_candidate_42_lt_0_9":bool(ari_42 < .9),
                 "q_candidate_ge_q42":bool(formation.at[medoid,"q_all"] >= q42)}
        selected = medoid if all(flags.values()) else 42
        worst = min(pairs,key=pairs.get)
        decision = {"candidate_seed":medoid,"adopted_seed":selected,"checks":flags, "mu42":values[42],"mu_medoid":values[medoid],
                    "mu_median":float(np.median(mu)),"mu42_rank_descending":rank.index(42)+1,
                    "mu42_weak_percentile":100*np.count_nonzero(mu<=values[42])/len(mu),
                    "count_mu_below_42":int(np.count_nonzero(mu<values[42])),"count_mu_equal_42":int(np.count_nonzero(mu==values[42])),
                    "candidate_vs_42_ari":ari_42,"q_42":q42,"q_medoid":formation.at[medoid,"q_all"],
                    "pair_ari_mean":fsum(pairs.values())/len(pairs),"pair_ari_min":pairs[worst],"worst_seed_pair":worst,
                    "q_range":qgap,"q_range_pct_of_abs_q42":100*qgap/abs(q42),"q_range_below_0_3pct":bool(100*qgap/abs(q42)<.3),
                    "formation_spreads":formation[["q_all","groups_all","groups_giant"]].describe().to_dict(),
                    "frozen_before_extra_seeds_utc":datetime.now(timezone.utc).isoformat()}
        times["selection_stat_s"] = perf_counter()-start
        write_json(out/"selection.json",decision)
        selection_hash = file_hash(out/"selection.json")
        pd.DataFrame([{"seed_a":a,"seed_b":b,"ari_giant":score} for (a,b),score in pairs.items()]).to_csv(out/"formation_190_ari.csv",index=False)
        formation["mu"] = pd.Series(values)
        formation["rank_mu"] = [rank.index(s)+1 for s in formation.index]
        formation.sort_values("rank_mu").to_csv(out/"formation_centrality.csv")
        note(f"Candidate seed={medoid}, mu={values[medoid]:.6f}, 42 mu={values[42]:.6f}, median={np.median(mu):.6f}; adopted={selected} before new seeds")
        for seed in HOLDOUT:
            one(seed,"local_holdout")
        start = perf_counter()
        held_rows = []
        for seed in HOLDOUT:
            a = adjusted_rand_score(sub[seed],sub[42])
            b = adjusted_rand_score(sub[seed],sub[medoid])
            held_rows.append({"probe_seed":seed,"ari_to_42":a,"ari_to_medoid":b,"difference_medoid_minus_42":b-a})
        times["holdout_10_ari_s"] = perf_counter()-start
        hold = pd.DataFrame(held_rows)
        hold.to_csv(out/"heldout_ari.csv",index=False)
        frame = pd.DataFrame(runs)
        frame.to_csv(out/"runs.csv",index=False)
        probes = frame.loc[frame.stage=="local_holdout"]
        times["holdout_5_fit_s"] = probes.fit_s.sum()
        times["holdout_5_score_s"] = probes.score_and_check_s.sum()
        start = perf_counter()
        jaccard = np.mean([node_jaccard(sub[medoid],sub[s],np) for s in FORMATION if s!=medoid],axis=0)
        counts, _ = np.histogram(jaccard,[0,.5,.75,.9,1.0])
        assert counts.sum()==giant.sum()
        boundary = {"giant_nodes":int(giant.sum()),"reference_seed":medoid,"comparison_seeds":19,
                    "average":jaccard.mean(),"quantiles":{str(p):np.quantile(jaccard,p) for p in [0,.1,.25,.5,.75,.9,1]},
                    "counts_by_mean_jaccard":dict(zip(["[0,0.5)","[0.5,0.75)","[0.75,0.9)","[0.9,1]"],counts))}
        times["node_jaccard_s"] = perf_counter()-start
        write_json(out/"boundary_summary.json",boundary)
        np.savez_compressed(out/"local_memberships.npz",node_id=nodes,in_giant=giant,giant_jaccard=jaccard,**{f"seed_{s}":v for s,v in labels.items()})
        if file_hash(out/"selection.json")!=selection_hash:
            raise ValueError("Frozen selection changed during holdout checks.")
        times["selection_extra_s_excluding_ref_replay_and_shared_graph"] = sum(times[k] for k in ["extra_19_fit_s","extra_19_score_s","formation_190_ari_s","selection_stat_s"])
        times["local_holdout_total_s"] = sum(times[k] for k in ["holdout_5_fit_s","holdout_5_score_s","holdout_10_ari_s"])
        times["wall_s_including_data_and_outputs_to_this_point"] = perf_counter()-start_all
        write_json(out/"timing.json",times)
        summary={"graph":graph_info,"selection_sha256":selection_hash,"selected_seed":selected,"candidate_seed":medoid,
                 "holdout_mean_ari_to_42":hold.ari_to_42.mean(),"holdout_mean_ari_to_medoid":hold.ari_to_medoid.mean(),
                 "holdout_mean_difference":hold.difference_medoid_minus_42.mean(),"holdout_candidate_better_count":int((hold.difference_medoid_minus_42>0).sum()),
                 "archived_seed42_reproduced":True,"formation_pairs":len(pairs),"holdout_pairs":2*len(hold)}
        write_json(out/"summary.json",summary)
        note(f"Held-out mean ARI to seed42={summary['holdout_mean_ari_to_42']:.6f}, candidate={summary['holdout_mean_ari_to_medoid']:.6f}, delta={summary['holdout_mean_difference']:+.6f}.")
        note(f"19 extra fits={times['extra_19_fit_s']:.4f}s, 190 ARIs={times['formation_190_ari_s']:.4f}s, 5 extra holdout fits={times['holdout_5_fit_s']:.4f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.benchmark_dir.resolve(), args.output_dir)
