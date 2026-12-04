"""Change Louvain resolution on the original fixed course citation graph."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpu_arxiv.runtime import configure_environment

configure_environment(1, 1)
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from cpu_arxiv.io import file_hash, read_json, write_json
from cpu_arxiv.runtime import check_versions, native_thread_status


def make_graph(data_dir, course):
    edge_file = data_dir / "raw" / "edge.csv.gz"
    if file_hash(edge_file) != course["raw_sha256"][edge_file.name]:
        raise ValueError("Input edge table differs from the original course release.")
    edges = pd.read_csv(edge_file, header=None, dtype=np.int64).to_numpy()
    rng = np.random.RandomState(course["seed"])
    node_count = course["expected_shape"]["rows"]
    rng.choice(node_count, course["sample_size"], replace=False)
    chosen = rng.choice(node_count, course["graph_sample_size"], replace=False)
    keep = np.isin(edges[:, 0], chosen) & np.isin(edges[:, 1], chosen)
    directed = edges[keep]
    graph = nx.Graph()
    graph.add_edges_from(directed.tolist())
    nodes = np.asarray(list(graph.nodes), dtype=np.int64)
    undirected = np.asarray(graph.edges, dtype=np.int64)
    isolates = np.setdiff1d(chosen, nodes)
    # The course hash covers raw row IDs and insertion order, which matters to Louvain.
    digest = sha256()
    for name, array in [("selected_node_ids", chosen), ("selected_raw_edge_row_ids", np.flatnonzero(keep)),
                        ("filtered_directed_edges", directed), ("graph_node_order", nodes),
                        ("graph_edge_order", undirected), ("excluded_isolate_node_ids", isolates)]:
        data = np.asarray(array, dtype="<i8")
        digest.update(name.encode("ascii"))
        digest.update(np.asarray([data.ndim, *data.shape], dtype="<i8").tobytes())
        digest.update(data.tobytes())
    if digest.hexdigest() != course["expected_graph_sha256"]:
        raise ValueError("Graph content or order differs from the historical course graph.")
    components = list(nx.connected_components(graph))
    giant = max(components, key=len)
    graph_info = {
        "ordered_graph_sha256": digest.hexdigest(), "selected_nodes": len(chosen),
        "isolates_excluded": len(isolates), "nodes": len(nodes), "edges": len(undirected),
        "retained_directed_edge_rows": len(directed), "connected_components": len(components),
        "giant_nodes": len(giant), "raw_edge_rows": len(edges), "self_loops": nx.number_of_selfloops(graph),
    }
    sorted_nodes = np.sort(nodes)
    return graph, graph_info, sorted_nodes, np.isin(sorted_nodes, list(giant)), undirected


def evaluate(graph, groups, nodes, in_giant, edge_positions, degrees, resolution):
    # Each cluster is identified by its least original node ID. IDs stay comparable
    # to the baseline without depending on arbitrary order of communities.
    if not nx.community.is_partition(graph, groups):
        raise ValueError("Partition must cover every graph node exactly once.")
    label_by_node = {}
    for group in groups:
        label_by_node.update(dict.fromkeys(group, min(group)))
    labels = np.fromiter((label_by_node[node] for node in nodes), dtype=np.int64, count=len(nodes))
    _, codes, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    m = len(edge_positions)
    internal = int(np.count_nonzero(labels[edge_positions[:, 0]] == labels[edge_positions[:, 1]]))
    mass_square = np.square(np.bincount(codes, weights=degrees) / (2 * m)).sum()
    q1 = nx.community.modularity(graph, groups, weight="weight", resolution=1.0)
    own_q = nx.community.modularity(graph, groups, weight="weight", resolution=resolution)
    np.testing.assert_allclose([q1, own_q],
                               [internal / m - mass_square, internal / m - resolution * mass_square],
                               rtol=0, atol=2e-12)
    record = {
        "q_common_1": q1, "q_at_resolution": own_q, "community_count": len(sizes),
        "largest_community_nodes": int(sizes.max()), "giant_community_count": len(np.unique(labels[in_giant])),
        "internal_edges": internal, "internal_edge_fraction": internal / m,
        "partition_sha256": sha256(np.column_stack((nodes, labels)).astype("<i8").tobytes()).hexdigest(),
    }
    return labels, record


def run(data_dir, output):
    cfg_path = ROOT / "configs/louvain_resolution.json"
    design = read_json(cfg_path)
    course = read_json(ROOT / "configs/course.json")
    old = next(t for stage in course["stages"] for t in stage["trials"] if t["id"] == design["baseline_trial"])
    protocol = {**design, "recorded_utc_before_graph_and_fits": datetime.now(timezone.utc).isoformat(),
                "script_sha256": file_hash(__file__), "tuning_config_sha256": file_hash(cfg_path),
                "historical_parameters": old["parameters"], "versions": check_versions(course["versions"]),
                "threads": native_thread_status(old["blas_threads"], old["openmp_threads"])}
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty directory for this run.")
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "protocol.json", protocol)
    ref = pd.read_csv(ROOT / "results/reference/metrics.csv").set_index("trial_id").loc[old["id"]]
    start = perf_counter()
    graph, graph_info, nodes, in_giant, edges = make_graph(data_dir, course)
    edge_positions = np.searchsorted(nodes, edges)
    degrees = np.fromiter((graph.degree[int(node)] for node in nodes), dtype=float, count=len(nodes))
    graph_info["graph_preparation_seconds"] = perf_counter() - start
    write_json(output / "graph_summary.json", graph_info)
    rows, pairs, assignments = [], [], {}
    with (output / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        def record(text):
            print(text, flush=True)
            print(text, file=log)

        record(f"Graph: nodes={len(nodes)}, edges={len(edges)}, components={graph_info['connected_components']}, "
               f"giant={in_giant.sum()}, sampled isolates excluded={graph_info['isolates_excluded']}")
        for block in design["schedule"]:
            seed = block["seed"]
            for position, resolution in enumerate(block["order"], 1):
                params = {**old["parameters"], "seed": seed, "resolution": resolution}
                start_fit = perf_counter()
                groups = nx.community.louvain_communities(graph, **params)
                fit_seconds = perf_counter() - start_fit
                start_eval = perf_counter()
                labels, metrics = evaluate(graph, groups, nodes, in_giant, edge_positions, degrees, resolution)
                eval_seconds = perf_counter() - start_eval
                if seed == old["seed"] and resolution == old["parameters"]["resolution"]:
                    if metrics["partition_sha256"] != design["reference_sha256_sorted_node_min_member_pairs"]:
                        raise ValueError("Canonical node-by-node partition differs from the classroom baseline.")
                    np.testing.assert_allclose(metrics["q_common_1"], ref.modularity, rtol=0, atol=1e-12)
                    assert metrics["community_count"] == int(ref.community_count)
                assignments[(resolution, seed)] = labels
                rows.append({"seed": seed, "order": position, "resolution": resolution, **metrics,
                             "fit_seconds": fit_seconds, "evaluation_seconds": eval_seconds})
                record(f"gamma={resolution:.1f} seed={seed} communities={metrics['community_count']} "
                       f"giant_groups={metrics['giant_community_count']} largest={metrics['largest_community_nodes']} "
                       f"Q1={metrics['q_common_1']:.6f} within={metrics['internal_edge_fraction']:.4f} fit={fit_seconds:.4f}s")
        runs = pd.DataFrame(rows)
        for res in sorted(runs.resolution.unique()):
            for a, b in combinations(sorted(runs.seed.unique()), 2):
                first, second = assignments[(res, a)], assignments[(res, b)]
                pairs.append({"resolution": res, "seed_a": a, "seed_b": b, "ari_all": adjusted_rand_score(first, second),
                              "ari_giant": adjusted_rand_score(first[in_giant], second[in_giant])})
        pairs_df = pd.DataFrame(pairs)
        main_fields = ["q_common_1", "q_at_resolution", "community_count", "giant_community_count",
                       "largest_community_nodes", "internal_edge_fraction", "fit_seconds", "evaluation_seconds"]
        summary = runs.groupby("resolution")[main_fields].agg(["mean", "std"])
        summary.columns = ["_".join(key) for key in summary.columns]
        stability = pairs_df.groupby("resolution")[["ari_all", "ari_giant"]].mean().add_suffix("_mean")
        summary = summary.join(stability)
        runs.to_csv(output / "runs.csv", index=False)
        pairs_df.to_csv(output / "seed_pairs.csv", index=False)
        summary.to_csv(output / "summary.csv")
        arrays = {f"gamma_{res:g}_s{seed}": x for (res, seed), x in assignments.items()}
        np.savez_compressed(output / "memberships.npz", node_id=nodes, in_giant=in_giant, **arrays)
        best = min(summary.index, key=lambda x: (-summary.at[x, "q_common_1_mean"], abs(x - 1)))
        record("Reference gamma=1, seed=42: canonical node memberships match the historic course result.")
        record(f"Highest mean common Q1 among the fixed resolutions: gamma={best:g}; Q1={summary.at[best, 'q_common_1_mean']:.6f}")
        write_json(output / "verification.json", {"completed_partitions": len(runs), "seed_pairs": len(pairs_df),
                   "baseline_partition_matches": True, "two_modularities_cross_checked_manually_per_partition": True,
                   "selected_resolution_for_common_q1": best, "local_memberships_sha256": file_hash(output / "memberships.npz"),
                   "elapsed_including_data_and_evaluation_s": perf_counter()-start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Local ogbn-arxiv directory containing raw/edge.csv.gz")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
