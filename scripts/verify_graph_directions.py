"""Check new partitions independently against the original Step 12 edge snapshot."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np


def table(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ari(left, right):
    n_pairs = comb(len(left), 2)
    def pairs(counts):
        return sum(comb(n, 2) for n in counts.values())
    row, col = pairs(Counter(left)), pairs(Counter(right))
    both = pairs(Counter(zip(left, right)))
    den = (row + col) * n_pairs - 2 * row * col
    return 2 * (both * n_pairs - row * col) / den if den else 1.0


def unweighted_metrics(groups, edges):
    degrees = Counter()
    internal = 0
    for u, v in edges:
        degrees[groups[u]] += 1
        degrees[groups[v]] += 1
        internal += groups[u] == groups[v]
    m = len(edges)
    return internal, internal / m - sum(d * d for d in degrees.values()) / (4 * m * m)


def verify(snapshot, out):
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    if digest != "6e129aa1767c947b2708ef046b08118d0b82bea1cf128255ad48a077c04ff69f":
        raise ValueError("Unexpected original graph snapshot.")
    with np.load(snapshot, allow_pickle=False) as data:
        edges = sorted({tuple(sorted((int(u), int(v)))) for u, v in data["filtered_directed_edges"]})
    adj = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    unseen = set(adj)
    parts = []
    while unseen:
        start = unseen.pop()
        todo, component = [start], {start}
        while todo:
            for v in adj[todo.pop()] & unseen:
                unseen.remove(v)
                component.add(v)
                todo.append(v)
        parts.append(component)
    giant = max(parts, key=len)
    giant_edges = [(u, v) for u, v in edges if u in giant]
    closed_counts = Counter()
    triangles = 0
    for u, v in edges:
        for w in adj[v]:
            if w > v and w in adj[u]:
                triangles += 1
                closed_counts[u, v] += 1
                closed_counts[u, w] += 1
                closed_counts[v, w] += 1
    data = json.loads((out / "weights.json").read_text(encoding="utf-8"))
    assert triangles == data["triangles"] and len(closed_counts) == data["closed_edges"]
    raw_weights = [1 + .5 * (count / (min(len(adj[u]),len(adj[v])) - 1) if count else 0)
                   for u,v in edges for count in [closed_counts[(u,v)]]]
    weights = np.array(raw_weights) / np.mean(raw_weights)
    for p, value in data["weight_quantiles"].items():
        assert abs(np.quantile(weights, float(p)) - value) < 2e-12
    assert abs(float((weights >= 1.10).mean())-data["weight_ge_1_10_fraction"]) < 2e-12
    assert abs(float((weights >= 1.25).mean())-data["weight_ge_1_25_fraction"]) < 2e-12
    np.testing.assert_allclose(np.mean(weights),1,atol=1e-12,rtol=0)
    with np.load(out / "memberships.npz", allow_pickle=False) as assignments:
        ids = assignments["node_id"].tolist()
        assert ids == sorted(adj)
        giant_mask = np.array([node in giant for node in ids])
        np.testing.assert_array_equal(giant_mask, assignments["in_giant"])
        q_errors, ari_errors = [], []
        rows = table(out,"runs.csv")
        clean = {}
        for row in rows:
            condition, seed = row["condition"], row["seed"]
            labels = assignments[f"{condition}_s{seed}"]
            clean[condition, seed] = labels
            mapping = dict(zip(ids,labels))
            sizes = Counter(labels)
            assert len(sizes) == int(row["community_count"])
            assert len(set(labels[giant_mask])) == int(row["giant_community_count"])
            assert max(sizes.values()) == int(row["largest_community_nodes"])
            assert sum(size <= 2 for size in sizes.values()) == int(row["clusters_at_most_2"])
            assert sum(size > 1000 for size in sizes.values()) == int(row["clusters_over_1000"])
            internal,q_all = unweighted_metrics(mapping,edges)
            _,q_giant = unweighted_metrics(mapping,giant_edges)
            assert internal == int(row["internal_edges"])
            q_errors.extend((abs(q_all-float(row["q_common_1"])),abs(q_giant-float(row["q_giant_unweighted"]))))
            kept = sum(mapping[u] == mapping[v] for u,v in closed_counts)
            assert abs(kept / len(closed_counts) - float(row["within_closed_fraction"])) < 2e-12
            assert abs((internal-kept)/(len(edges)-len(closed_counts)) - float(row["within_open_fraction"])) < 2e-12
            assert abs(float(row["pipeline_s"])-float(row["prep_s"])-float(row["fit_s"])) < 2e-12
        for name in ["within_method_seed_pairs.csv","between_methods_same_seed.csv"]:
            for row in table(out,name):
                if "condition" in row:
                    left = clean[row["condition"],row["seed_a"]]
                    right = clean[row["condition"],row["seed_b"]]
                else:
                    left = clean[row["baseline"],row["seed"]]
                    right = clean[row["candidate"],row["seed"]]
                ari_errors.extend((abs(ari(left,right)-float(row["ari_all"])),
                                   abs(ari(left[giant_mask],right[giant_mask])-float(row["ari_giant"]))))
    if len(q_errors) != 18 or len(ari_errors) != 30 or max(q_errors+ari_errors) > 2e-12:
        raise ValueError("Expected 18 Q and 30 ARI comparisons within the tolerance.")
    report = {"source": "Original directed rows in Step12 graph snapshot. Rebuild simple graph, connected components, triangles by ordered triple enumeration, Q by exact group degree sums, ARI by integer pair counts. NetworkX and sklearn are not used.",
              "snapshot_sha256": digest, "nodes": len(adj), "edges": len(edges), "triangles": triangles,
              "closed_edges": len(closed_counts), "weight_quantiles_and_threshold_fractions_checked": True,
              "partitions": len(rows), "group_sizes_and_edge_counts_exact": True,
              "modularity_values_checked": len(q_errors), "max_modularity_difference": max(q_errors),
              "ari_values_checked": len(ari_errors), "max_ari_difference": max(ari_errors)}
    (out / "independent_check.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    verify(args.snapshot, args.results_dir)
