"""Compare label propagation and a fixed topology weighting on the course citation graph."""
import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

BASE = "louvain_base"
PROP = "label_propagation"
WEIGHT = "louvain_triangle"
DESIGN = {
    "conditions": {
        BASE: "Original NetworkX Louvain, unit weights, gamma=1, threshold=1e-7.",
        PROP: "NetworkX asynchronous label propagation on the same unweighted graph, weight=None; exhaust generator.",
        WEIGHT: "Same Louvain as baseline; training edge attribute changes to normalized triangle_weight.",
    },
    "schedule": {"42": [BASE, PROP, WEIGHT], "43": [PROP, WEIGHT, BASE], "44": [WEIGHT, BASE, PROP]},
    "edge_score": "For each existing edge, common neighbors divided by min(deg(u)-1,deg(v)-1), or zero if denominator zero. Before normalization weight=1+0.5*score. Divide by actual edge mean. Never alter adjacency.",
    "selection": "Use the highest of the three mean unweighted full-graph Q(gamma=1) values as a structural preference among the observed settings. Retain baseline on an exact tie. Report tradeoffs with group sizes, stability, runtime and edge retention. No prediction/subject labels used.",
    "stability": "For a single method compare seeds (42,43),(42,44),(43,44), all nodes and largest component. Separately compare each candidate with baseline for the same seed. Shared partitions are not independent replicates.",
    "timing": "One CPU experiment at a time. Time common loading and graph verification once. In every weighted trial rebuild edge weights from adjacency and write edge attributes. Per-condition pipeline time = feature preparation + complete partitioning. An end-to-end value additionally charges the one-time common load. Post-fit scoring and I/O are excluded and scoring is timed separately.",
    "original_baseline_sha256": {
        "42": "7379ed38549a5660754986884ab264508492f1eb67e61d58fc42e2a969df2aea",
        "43": "d402e01fa7ad77753bdd2b51a48818e8f2af1b10564acea6ffd6abb04ebee295",
        "44": "9c279bfe350607eabca5c6f001b438e7070dcda23f88948a97b75198b94ab72f",
    },
}


def add_triangle_weights(graph, ordered_edges, np):
    neighbors = {u: set(graph[u]) for u in graph}
    common = np.empty(len(ordered_edges), dtype=np.int64)
    overlap = np.empty(len(ordered_edges), dtype=float)
    for i, (u, v) in enumerate(ordered_edges):
        left, right = neighbors[u], neighbors[v]
        shared = len(left & right)
        possible = min(len(left), len(right)) - 1
        common[i] = shared
        overlap[i] = shared / possible if possible else 0.0
    weights = 1.0 + 0.5 * overlap
    weights /= weights.mean()
    for (u, v), weight in zip(ordered_edges, weights):
        graph[u][v]["triangle_weight"] = float(weight)
    return common, overlap, weights


def q_from_edges(labels, edge_pos, degrees, np):
    _, codes = np.unique(labels, return_inverse=True)
    internal = np.count_nonzero(codes[edge_pos[:, 0]] == codes[edge_pos[:, 1]])
    expected = np.square(np.bincount(codes, weights=degrees) / (2 * len(edge_pos))).sum()
    return float(internal / len(edge_pos) - expected)


def ari_pair(a, b, giant, adjusted_rand_score):
    return {"ari_all": adjusted_rand_score(a, b), "ari_giant": adjusted_rand_score(a[giant], b[giant])}


def run(data_dir, bench, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new or empty output directory.")
    out.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bench / "src"))
    sys.path.insert(0, str(bench / "scripts"))
    from tune_louvain_resolution import make_graph, evaluate
    from cpu_arxiv.runtime import check_versions, native_thread_status
    from cpu_arxiv.io import file_hash, read_json, write_json
    import networkx as nx
    import numpy as np
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score

    course = read_json(bench / "configs/course.json")
    params = next(t["parameters"] for s in course["stages"] for t in s["trials"] if t["id"] == "12_01_LOUVAIN_s42")
    if params != {"resolution": 1, "seed": 42, "threshold": 1e-7, "weight": "weight"}:
        raise ValueError("Unexpected course baseline parameters.")
    write_json(out / "protocol.json", {**DESIGN, "recorded_before_graph_and_fits_utc": datetime.now(timezone.utc).isoformat(),
               "versions": check_versions(course["versions"]), "threads": native_thread_status(1, 1),
               "script_sha256": file_hash(__file__), "classroom_graph_helper_sha256": file_hash(bench / "scripts/tune_louvain_resolution.py"),
               "course_config_sha256": file_hash(bench / "configs/course.json")})
    run_start = perf_counter()
    graph, graph_info, nodes, giant, edges = make_graph(data_dir, course)
    graph_info["common_load_seconds"] = perf_counter() - run_start
    edge_pos = np.searchsorted(nodes, edges)
    edge_list = list(graph.edges)
    if not np.array_equal(np.asarray(edge_list), edges):
        raise ValueError("Edge order changed before fitting.")
    degrees = np.asarray([graph.degree[node] for node in nodes], dtype=float)
    giant_edges = giant[edge_pos[:, 0]]
    if not np.array_equal(giant_edges, giant[edge_pos[:, 1]]):
        raise ValueError("An edge crosses connected components.")
    giant_lookup = np.cumsum(giant) - 1
    giant_edge_pos = giant_lookup[edge_pos[giant_edges]]
    giant_graph = graph.subgraph(nodes[giant])
    graph_info["giant_edges"] = int(giant_edges.sum())
    write_json(out / "graph.json", graph_info)
    assignments, rows = {}, []
    reference_weights = None
    with (out / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        def note(message):
            print(message, flush=True)
            print(message, file=log)

        note(f"Graph {graph_info['nodes']} nodes / {graph_info['edges']} edges; giant {giant.sum()} nodes / {giant_edges.sum()} edges")
        for seed_key, schedule in DESIGN["schedule"].items():
            seed = int(seed_key)
            for order, condition in enumerate(schedule, 1):
                prep = 0.0
                if condition == WEIGHT:
                    start = perf_counter()
                    common, overlap, weights = add_triangle_weights(graph, edge_list, np)
                    prep = perf_counter() - start
                    if reference_weights is not None:
                        np.testing.assert_array_equal(weights, reference_weights)
                    reference_weights = weights
                start = perf_counter()
                if condition == PROP:
                    groups = list(nx.community.asyn_lpa_communities(graph, weight=None, seed=seed))
                else:
                    options = {**params, "seed": seed, "weight": "triangle_weight" if condition == WEIGHT else "weight"}
                    groups = nx.community.louvain_communities(graph, **options)
                fit = perf_counter() - start
                start = perf_counter()
                labels, metrics = evaluate(graph, groups, nodes, giant, edge_pos, degrees, 1.0)
                q = metrics.pop("q_at_resolution")
                np.testing.assert_allclose(q, q_from_edges(labels, edge_pos, degrees, np), rtol=0, atol=2e-12)
                giant_groups = [group for group in groups if next(iter(group)) in giant_graph]
                q_giant = nx.community.modularity(giant_graph, giant_groups, weight=None, resolution=1.0)
                np.testing.assert_allclose(q_giant, q_from_edges(labels[giant], giant_edge_pos, degrees[giant], np), rtol=0, atol=2e-12)
                if condition == BASE and metrics["partition_sha256"] != DESIGN["original_baseline_sha256"][seed_key]:
                    raise ValueError(f"Baseline node memberships differ from historical run for seed {seed}.")
                sizes = np.unique(labels, return_counts=True)[1]
                pipeline = prep + fit
                rows.append({"condition": condition, "seed": seed, "order": order, **metrics,
                             "q_giant_unweighted": q_giant, "clusters_at_most_2": int((sizes <= 2).sum()),
                             "clusters_over_1000": int((sizes > 1000).sum()),
                             "prep_s": prep, "fit_s": fit, "pipeline_s": pipeline,
                             "pipeline_including_common_load_s": pipeline + graph_info["common_load_seconds"],
                             "score_s": perf_counter() - start})
                assignments[condition, seed] = labels
                note(f"{condition} seed={seed}: Q1={q:.6f}, giant_Q1={q_giant:.6f}, communities={len(sizes)}, giant_groups={metrics['giant_community_count']}, prep_s={prep:.4f}, fit_s={fit:.4f}, pipeline_s={pipeline:.4f}")
        closed = common > 0
        if not (0 < closed.sum() < len(closed)) or common.sum() % 3:
            raise ValueError("Unexpected triangle evidence on this graph.")
        np.testing.assert_allclose(weights.mean(), 1, atol=1e-12, rtol=0)
        if (weights.max() / weights.min() > 1.5 + 1e-12 or list(graph.edges) != edge_list
                or not np.array_equal(degrees, [graph.degree[node] for node in nodes])
                or any("weight" in attrs for _, _, attrs in graph.edges(data=True))):
            raise ValueError("Edge support, unit-weight baseline attributes or weight bounds changed.")
        for row in rows:
            labels = assignments[row["condition"], row["seed"]]
            internal = labels[edge_pos[:, 0]] == labels[edge_pos[:, 1]]
            row["within_closed_fraction"] = float(internal[closed].mean())
            row["within_open_fraction"] = float(internal[~closed].mean())
        quantile_levels = [0, .25, .5, .75, .9, .95, .99, 1]
        weight_info = {"triangles": int(common.sum() // 3), "closed_edges": int(closed.sum()),
                       "closed_fraction": float(closed.mean()), "giant_closed_edges": int((closed & giant_edges).sum()),
                       "giant_closed_fraction": float(closed[giant_edges].mean()),
                       "raw_overlap_nonzero_median": float(np.median(overlap[closed])),
                       "max_common_neighbors": int(common.max()), "normalized_weight_mean": float(weights.mean()),
                       "weight_quantiles": {str(p): float(np.quantile(weights,p)) for p in quantile_levels},
                       "weight_ge_1_10_fraction": float((weights >= 1.1).mean()),
                       "weight_ge_1_25_fraction": float((weights >= 1.25).mean())}
        write_json(out / "weights.json", weight_info)
        note(f"Triangle-backed edges={closed.sum()}/{len(edges)}; triangles={common.sum()//3}; mean weight={weights.mean():.12f}")
        same, across = [], []
        seeds = sorted(map(int, DESIGN["schedule"]))
        for condition in DESIGN["conditions"]:
            for a, b in combinations(seeds, 2):
                same.append({"condition": condition, "seed_a": a, "seed_b": b,
                             **ari_pair(assignments[condition, a], assignments[condition, b], giant, adjusted_rand_score)})
            if condition != BASE:
                for seed in seeds:
                    across.append({"baseline": BASE, "candidate": condition, "seed": seed,
                                   **ari_pair(assignments[BASE, seed], assignments[condition, seed], giant, adjusted_rand_score)})
        same_df = pd.DataFrame(same)
        same_df.to_csv(out / "within_method_seed_pairs.csv", index=False)
        pd.DataFrame(across).to_csv(out / "between_methods_same_seed.csv", index=False)
        runs = pd.DataFrame(rows)
        runs.to_csv(out / "runs.csv", index=False)
        fields = list(runs.drop(columns=["condition", "order", "seed", "partition_sha256"]).columns)
        summary = runs.groupby("condition")[fields].agg(["mean","std"])
        summary.columns = ["_".join(parts) for parts in summary.columns]
        summary = summary.join(same_df.groupby("condition")[["ari_all","ari_giant"]].mean().add_prefix("within_").add_suffix("_mean"))
        summary.loc[[BASE, PROP, WEIGHT]].to_csv(out / "summary.csv")
        np.savez_compressed(out / "memberships.npz", node_id=nodes, in_giant=giant,
                            **{f"{condition}_s{seed}": labels for (condition, seed), labels in assignments.items()})
        selected = max([BASE, PROP, WEIGHT], key=lambda m: summary.at[m, "q_common_1_mean"])
        write_json(out / "verification.json", {"completed": len(rows), "original_baselines_replayed": len(seeds),
                   "common_q_checks_per_scale": len(rows), "within_method_pairs": len(same), "between_method_pairs": len(across),
                   "highest_mean_common_q": selected, "run_wall_s": perf_counter() - run_start,
                   "local_memberships_sha256": file_hash(out / "memberships.npz")})
        note(f"Completed 9 partitions; highest mean original-graph Q1={selected}; all 3 historical baselines replayed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Original ogbn-arxiv folder with raw/edge.csv.gz")
    parser.add_argument("--benchmark-dir", type=Path, default=Path(__file__).resolve().parents[1], help="Root of the course cpu-arxiv-benchmark source tree")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.benchmark_dir.resolve(), args.output_dir)
