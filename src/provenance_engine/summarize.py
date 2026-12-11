"""Fail closed on incomplete grids, compare full outputs and report distribution statistics."""
from common import *
from collections import defaultdict,Counter
import csv
import numpy as np

def readj(p):return json.loads(p.read_text())
def csvrows(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def quant(vals,prefix):
    q1,med,q3,p95=np.quantile(vals,[.25,.5,.75,.95],method="linear")
    return {prefix+k:float(v) for k,v in zip(("_median","_q25","_q75","_iqr","_p95"),(med,q1,q3,q3-q1,p95))}
def a1():
    folders=OUT/"a1";rows=[readj(f) for f in (folders/"raw").glob("*.json")]
    cells=defaultdict(list); parity=defaultdict(list)
    for r in rows:
        assert r["exit"]==0 and r["wall_s"]>0 and r["peak_rss_MiB"]>0
        patch=r["mode"]!="cold_full"
        assert not patch or r["exact"]
        key=(r["N"],r.get("mutation","none"),r["backend"],r["mode"])
        cells[key].append(r)
        parity[(r["N"],key[1],r["rep"])].append((r["output"]["result"] if patch else r["output"],r.get("patch_sha256"),r["workload_sha256"]))
    assert len(rows)==882 and len(cells)==126 and len(parity)==168
    for (n,kind,rep),v in parity.items():
        assert len(v)==(3 if kind=="none" else 6) and all(x==v[0] for x in v)
    sums=[]
    for (n,kind,b,mode),rr in sorted(cells.items()):
        assert sorted(r["rep"] for r in rr)==list(range(7))
        times=[r["wall_s"] if mode=="cold_full" else r["output"]["seconds"] for r in rr]
        sums.append(dict(N=n,mutation=kind,backend=b,mode=mode,repetitions=7,
            **quant(times,"seconds"),**quant([r["peak_rss_MiB"] for r in rr],"peak_rss_MiB")))
    csvrows(folders/"cell_statistics.csv",sums)
    strata=[]
    for n in SCALES:
        strata.append(dict(N=n,cold_full_processes=21,matched_cold_triplets=7,update_processes=126,
                           matched_six_way_updates=sum(1 for k in parity if k[0]==n and k[1]!="none")))
    dump(folders/"parity.json",dict(samples=len(rows),cells=len(cells),reps=7,scales=strata,
         fields=["seven exact rational scores","split","unmapped","conflicts"],
         cold_fields=["seven exact rational scores","lineage","unmapped","conflicts","eight claim_verdicts"],
         quantile="NumPy linear / Hyndman–Fan type 7",all_exact=True))
    return sums

def a2():
    d=OUT/"a2"; names=readj(d/"datasets.json")
    gold=readj(OUT/"exp1/exp1_ecosystem_audit.json")["claims"]
    oracles=defaultdict(dict)
    for r in gold:oracles[r["release"]][r["claim"]["id"]]=r["oracle"]
    rows=[];receipts=[];shapes_hash=sha(d/"contract_shapes.ttl")
    for name in names:
        meta=readj(d/"datasets"/name/"graph_manifest.json")
        results={}
        for b in ("sql","cpp","pyshacl"):
            rr=[readj(d/f"raw/{name}-{b}-{rep}.json") for rep in range(3)]
            assert all(r["exit"]==0 for r in rr)
            output=[r["output"]["support"] for r in rr]
            assert all(x==output[0] for x in output)
            results[b]=output[0]
            if b=="pyshacl":
                assert all(r["shapes_sha256"]==shapes_hash and r["output"]["triples"]==meta["triples"] and
                           not r["output"]["structural"] and r["output"]["violations"]==rr[0]["output"]["violations"] for r in rr)
                shape_triples=rr[0]["output"]["shape_triples"]
                graph_conforms=rr[0]["output"]["conforms"]
            rows.append(dict(name=name,units=meta["units"],views=meta["views"],triples=meta["triples"],backend=b,repetitions=len(rr),
                             **quant([r["wall_s"] for r in rr],"seconds"),**quant([r["peak_rss_MiB"] for r in rr],"peak_rss_MiB"),
                             validator_seconds_median=float(np.median([r["output"]["validation_s"] for r in rr])) if b!="cpp" else None))
        native=results["cpp"]
        keys=set(native)|set(results["sql"])|set(results["pyshacl"])
        assert len(keys)==meta["claims"]
        diffs=[k for k in sorted(keys) if len({s.get(k) for s in results.values()})!=1]
        oracle_diffs=None if name not in oracles else [k for k in sorted(keys|oracles[name].keys()) if native.get(k)!=oracles[name].get(k)]
        receipts.append(dict(name=name,triples=meta["triples"],claims=len(keys),matched=len(keys)-len(diffs),
            disagreement=diffs,oracle_disagreement=oracle_diffs,three_way=results,
            by_state=dict(Counter(results["pyshacl"].values())),shape_triples=shape_triples,graph_conforms=graph_conforms,
            structural_violations=0,real=name in oracles))
    csvrows(d/"cell_statistics.csv",rows)
    dump(d/"parity.json",receipts)
    assert all(not r["disagreement"] and not r["oracle_disagreement"] for r in receipts),receipts
    assert sum(r["claims"] for r in receipts if r["real"])==164
    return rows,receipts

if __name__=="__main__":
    if sys.argv[1:]!=["a2"]:a1()
    if sys.argv[1:]!=["a1"]:a2()

