"""Independently check Q, 200 paired ARIs and local membership-overlap diagnostics."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from math import fsum
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pair_ari(a, b):
    _, ia, na = np.unique(a, return_inverse=True, return_counts=True)
    _, ib, nb = np.unique(b, return_inverse=True, return_counts=True)
    _, joint_n = np.unique(ia*len(nb)+ib, return_counts=True)
    def n2(ns):
        return int(np.sum(ns*(ns-1))//2)
    pairs = len(a)*(len(a)-1)//2
    nr,nc,njoint=n2(na),n2(nb),n2(joint_n)
    den=(nr+nc)*pairs-2*nr*nc
    return (2*njoint*pairs-2*nr*nc)/den if den else 1.0


def check(out,snapshot):
    if sha256(snapshot.read_bytes()).hexdigest()!="6e129aa1767c947b2708ef046b08118d0b82bea1cf128255ad48a077c04ff69f":
        raise ValueError("Unexpected historical graph snapshot.")
    with np.load(snapshot,allow_pickle=False) as raw:
        edges = np.unique(np.sort(raw["filtered_directed_edges"],axis=1),axis=0)
    with np.load(out/"local_memberships.npz",allow_pickle=False) as data:
        ids = data["node_id"]
        np.testing.assert_array_equal(ids,np.unique(edges))
        edge_pos=np.searchsorted(ids,edges)
        degree=np.bincount(edge_pos.ravel(),minlength=len(ids))
        giant=data["in_giant"]
        assert giant.sum()==15088
        parts={int(k[5:]):data[k] for k in data.files if k.startswith("seed_")}
        assert set(parts)=={42,*range(19),*range(100,105)}
        d=json.loads((out/"selection.json").read_text(encoding="utf8"))
        difq=[]
        for row in rows(out/"runs.csv"):
            s=int(row["seed"]); part=parts[s]
            _,codes,sizes=np.unique(part,return_inverse=True,return_counts=True)
            within=int((codes[edge_pos[:,0]]==codes[edge_pos[:,1]]).sum())
            sums=np.bincount(codes,weights=degree)
            q=within/len(edges)-np.sum(sums*sums)/(4*len(edges)**2)
            difq.append(abs(q-float(row["q_all"])))
            assert len(sizes)==int(row["groups_all"])
            assert max(sizes)==int(row["largest_nodes"])
            assert len(np.unique(part[giant]))==int(row["groups_giant"])
            assert sha256(np.column_stack((ids,part)).astype("<i8").tobytes()).hexdigest()==row["partition_sha256"]
        difari=[]
        seed_values={s:[] for s in [42,*range(19)]}
        for row in rows(out/"formation_190_ari.csv"):
            a,b=int(row["seed_a"]),int(row["seed_b"])
            result=pair_ari(parts[a][giant],parts[b][giant])
            difari.append(abs(result-float(row["ari_giant"])))
            seed_values[a].append(result)
            seed_values[b].append(result)
        mus={s:fsum(xs)/19 for s,xs in seed_values.items()}
        assert all(len(v)==19 for v in seed_values.values())
        form={int(row["seed"]):row for row in rows(out/"formation_centrality.csv")}
        assert max(abs(mus[s]-float(form[s]["mu"])) for s in mus)<1e-12
        chosen=max(mus,key=lambda s:(mus[s],float(form[s]["q_all"]),-s))
        assert chosen==d["candidate_seed"]
        median=float(np.median(list(mus.values())))
        flags=[mus[42]<median,mus[chosen]>mus[42],pair_ari(parts[42][giant],parts[chosen][giant])<.9,
               float(form[chosen]["q_all"])>=float(form[42]["q_all"])]
        assert (chosen if all(flags) else 42)==d["adopted_seed"]
        for row in rows(out/"heldout_ari.csv"):
            s=int(row["probe_seed"])
            a,b=pair_ari(parts[s][giant],parts[42][giant]),pair_ari(parts[s][giant],parts[chosen][giant])
            difari.extend([abs(a-float(row["ari_to_42"])),abs(b-float(row["ari_to_medoid"]))])
            assert abs((b-a)-float(row["difference_medoid_minus_42"]))<1e-12
        reference=parts[chosen][giant].tolist()
        counts=Counter(reference)
        total=np.zeros(len(reference),dtype=float)
        for s in seed_values:
            if s==chosen:
                continue
            comparison=parts[s][giant].tolist()
            other=Counter(comparison)
            overlap=Counter(zip(reference,comparison))
            total+=np.array([overlap[a,b]/(counts[a]+other[b]-overlap[a,b]) for a,b in zip(reference,comparison)])
        largest_jaccard_error=float(np.max(np.abs(total/19-data["giant_jaccard"])))
        assert len(difq)==25 and len(difari)==200 and max([*difq,*difari,largest_jaccard_error])<2e-12
    result={"partitions_checked":len(difq),"q_max_error":max(difq),"paired_ari_values_checked":len(difari),
            "ari_max_error":max(difari),"all_centralities_medoid_and_adoption_reproduced":True,
            "candidate":chosen,"adopted":d["adopted_seed"],"node_jaccard_count":int(giant.sum()),
            "jaccard_max_error":largest_jaccard_error,"method":"Original directed edge snapshot, independent edge/degrees modularity, pair-count ARI and contingency-overlap Jaccard."}
    (out/"independent_check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,required=True)
    args=p.parse_args()
    check(args.results_dir,args.snapshot)
