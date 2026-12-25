"""Derive nine screens from view pairs. No model weights or image files are required.

The full search starts upstream of these projections. It is reproduced by
project_screens.py given the pinned ledgers, staged views and feature tensors.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np

from project_screens import SOURCES, require

VISION = Path(__file__).resolve().parents[1] / 'results/suite_b_vision'


def table(file):
    with gzip.open(file, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def inspect_proximity(views, maxima, proximity):
    """Check that combining extrema from different pairs would change the masks."""
    tr = [r for r in views if r["fit"]=="1"]
    te = [r for r in views if r["split"]=="test"]
    require({r["raw_sha256"] for r in tr}.isdisjoint(r["raw_sha256"] for r in te),
            "Byte matches in the fitting population")
    def as_bytes(rows):
        return np.frombuffer(b"".join(bytes.fromhex(r["dhash"]) for r in rows),np.uint8).reshape(-1,8)
    a,b = as_bytes(tr),as_bytes(te)
    lut=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    distances=np.zeros((len(a),len(b)),dtype=np.uint8)
    for j in range(8):
        distances+=lut[a[:,j,None]^b[None,:,j]]
    minima=defaultdict(lambda:65)
    for r,m in zip(te,distances.min(axis=0)):
        minima[r["unit"]]=min(minima[r["unit"]],int(m))
    require(set(proximity)==set(minima), "Unit scores")
    for u,p in proximity.items():
        require(p["min_ham"]==minima[u], "Minimum hash distance for "+u)
        if p["max_cos"]>=.97:
            require(u in maxima and abs(p["max_cos"]-maxima[u])<=6e-13, "Maximum cosine for "+u)
        else:
            require(u not in maxima, "Unexpected qualifying cosine for "+u)
    naive=[sum(maxima[u]>=t and minima[u]<=6 for u in maxima) for t in (.99,.97)]
    require(naive==[86,155], "Extrema-only control")
    print("[PASS] InspecSafe-V1 independent extrema would flag 86/155, joint view pairs flag 84/149")


def check(base=VISION):
    forensics=json.loads((base/"forensics/exp_a_visual_forensics.json").read_text())["datasets"]
    with gzip.open(base/"causal/design.json.gz","rt") as f:
        design=json.load(f)
    views=table(base/"screens/views.csv.gz")
    pairs=table(base/"screens/pairs.csv.gz")
    require({r["dataset"] for r in views}==set(SOURCES)=={r["dataset"] for r in pairs},
            "Screening datasets")
    count=0
    for ds,digests in SOURCES.items():
        info=forensics[ds]
        require((info["ledger_sha256"],info["cache_sha256"])==digests, "Screening input digests")
        v=[r for r in views if r["dataset"]==ds]
        require([int(x["row"]) for x in v]==list(range(info["images"])), "View indices")
        require(all(r["split"] in {"test","train"} and r["fit"] in {"0","1"}
                    and (r["fit"]=="0" or r["split"]=="train") and r["label"] in {"0","1"}
                    and re.fullmatch("[0-9a-f]{64}",r["raw_sha256"])
                    and re.fullmatch("[0-9a-f]{16}",r["dhash"]) for r in v), "View fields")
        labels={r["unit"]:(r["split"],r["label"],r["fit"]) for r in v}
        require(all(labels[r["unit"]]==(r["split"],r["label"],r["fit"]) for r in v),
                "Inconsistent unit fields")
        te={r["unit"] for r in v if r["split"]=="test"}
        tr={r["unit"] for r in v if r["fit"]=="1"}
        require(len(te)==info["test_units"] and len(tr)==info.get("fit_eligible_train_units",info["train_units"])
                and sum(r["split"]=="test" for r in v)==info["test_images"]
                and sum(int(r["fit"]) for r in v)==info.get("fit_eligible_train_images",info["train_images"]),
                "Screening inventory")
        if ds=="inspec":
            require(tr==set(design["fit_units"]) and te==set(design["units"]), "Training design")
            staged=table(base/"causal/staged_views.csv.gz")
            require(Counter(r["unit"] for r in v)=={u["unit"]:int(u["views"]) for u in staged} and
                    all(labels[r["unit"]]==(r["split"],r["label"],r["fit_eligible"]) for r in staged),
                    "Staged test and fitting units")
        seen=set()
        high={}
        masks={key:[] for key in ("S1","S2","S3")}
        for row in pairs:
            if row["dataset"]!=ds:
                continue
            i,j=int(row["train_row"]),int(row["test_row"])
            require(0<=i<len(v) and 0<=j<len(v) and (i,j) not in seen, "Invalid or duplicate view pair")
            seen.add((i,j))
            a,b=v[i],v[j]
            c=float(row["cosine"])
            h=(int(a["dhash"],16)^int(b["dhash"],16)).bit_count()
            eq=a["raw_sha256"]==b["raw_sha256"]
            require(a["fit"]=="1" and b["split"]=="test" and .97<=c<=1
                    and h==int(row["hamming"]) and str(int(eq))==row["raw_equal"], "View-pair evidence")
            if eq:
                continue
            high[b["unit"]]=max(high.get(b["unit"],-1),c)
            masks["S3"].append((i,j))
            if h<=6:
                masks["S2"].append((i,j))
                if c>=.99:
                    masks["S1"].append((i,j))
        for key,edges in masks.items():
            near={v[j]["unit"] for i,j in edges}
            removed={v[i]["unit"] for i,j in edges}
            sizes=dict(image_pairs=len(edges),test_units=len(near),train_units=len(removed))
            require(sizes==info["fit_train_cross_split_suspects"][key],ds+" "+key+" joint counts")
            for tag in ("canonical","expanded"):
                with np.load(base/"panels"/tag/(ds+".npz"),allow_pickle=False) as panel:
                    us=panel["units"].tolist()
                    require(len(us)==len(te) and set(us)==te and
                            [int(labels[u][1]) for u in us]==panel["y"].tolist()
                            and [u in near for u in us]==panel[key].tolist(),ds+" "+key+" "+tag+" mask")
            if ds=="inspec":
                spec=design["regimes"][key]
                require(spec["pairs"]==len(edges) and sorted(near)==spec["test_near"]
                        and sorted(te-near)==spec["test_far"] and sorted(removed)==spec["train_near"]
                        and len({j for _,j in edges})==len(spec["test_near_views"]),
                        key+" training and test selections")
            print("[PASS]",ds,key,len(edges),"pairs,",len(near),"test units,",len(removed),"training units")
        if ds=="inspec":
            inspect_proximity(v,high,info["cross_split"]["per_test_unit_proximity"]["fit_eligible_train"])
        count+=len(seen)
    require((len(views),count,len(pairs))==(8348,31388,31388),"Complete high-cosine projection")
    print("[PASS] 8,348 view records, 31,388 high-cosine pairs and 18 panel masks")


if __name__=="__main__":
    check()
