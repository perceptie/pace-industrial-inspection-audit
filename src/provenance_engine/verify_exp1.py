"""Cross-check untouched reference outputs, then check field coverage on every fresh replay record."""
import datetime
import gzip
import shutil
from collections import Counter
from common import *
from contract import semantic,FIELDS
from delta import Delta
from pace_incremental import ClaimIndex
from pace_core import evaluate
import pace_sql

def main():
    d=OUT/"exp1"
    d.mkdir(parents=True,exist_ok=True)
    ref=ROOT/"v2_artifact_ref/engine"
    new=ENGINE/"results"
    for name in ["exp1_ecosystem_audit.json","exp1_summary.csv","exp3_ablations_160.json","exp3_summary.csv",
                 "shacl_interoperability.json","verification_gate.json","w1_w4_remediation_report.json",
                 "replay_witnesses.jsonl.gz","replay_manifest.json"]:
        shutil.copy2(new/name,d/name)
    a=json.loads((new/"exp1_ecosystem_audit.json").read_text())
    c=json.loads((new/"exp3_ablations_160.json").read_text())
    gates=json.loads((new/"verification_gate.json").read_text())
    assert all(v["passed"]==v["total"] for v in gates["checks"].values()) and gates["assertion_failures"]==0
    archive_matches={}
    for name in ["exp1_ecosystem_audit.json","exp3_ablations_160.json","replay_manifest.json"]:
        fresh=json.loads((new/name).read_text())
        old=json.loads((ref/name).read_text())
        archive_matches[name]=dict(equal=fresh==old,fresh_sha256=sha(new/name),reference_sha256=sha(ref/name))
    ledger=new/"replay_witnesses.jsonl.gz"
    counts=Counter(); records=[]
    with gzip.open(ledger,"rt") as stream:
        for rec in map(json.loads,stream):
            b=rec["bundle"];py=[semantic(r) for r in rec["python"]["claims"]]
            sql=[semantic(r) for r in rec["sql"]["claims"]]
            inc=[semantic(r) for r in (Delta(b).result() if "audit" in b else ClaimIndex(b,evaluate).update([]))]
            assert py==sql==inc
            if rec["name"] in ("W4-diamond","W4-cycle"):
                native_receipt=json.loads((d/(rec["name"]+"_native.json")).read_text())
                assert native_receipt["binary_sha256"]==sha(ENGINE/"pace_cpp")
                p=subprocess.CompletedProcess(native_receipt["command"],native_receipt["exit"],
                                              native_receipt["stdout"],native_receipt["stderr"])
            else:
                p=subprocess.run([ENGINE/"pace_cpp","audit"],input=json.dumps(b,ensure_ascii=False)+"\n",
                                 capture_output=True,text=True)
            native={r["id"]:r for r in json.loads(p.stdout)} if p.returncode==0 else {}
            for target,sq,dt in zip(py,sql,inc):
                nr=native.get(target["claim_id"],{})
                normalized={("claim_id" if k=="id" else k):v for k,v in nr.items()}
                missing=[k for k in FIELDS if k not in normalized]
                differences={k:[target[k],v] for k,v in normalized.items() if k in target and v!=target[k]}
                gold7={k:v for k,v in (target["scores"] or {}).items() if k not in ("supplied_ba","supplied_auroc")} or None
                flags=dict(python_sql_delta_six=target==sq==dt,cpp_six=target==normalized,
                           cpp_support=nr.get("support")==target["support"],
                           cpp_historical_projection=bool(nr) and nr["id"]==target["claim_id"] and nr["support"]==target["support"] and nr["scores"]==gold7)
                counts.update({k:int(v) for k,v in flags.items()})
                records.append(dict(suite=rec["suite"],bundle=rec["name"],claim=target["claim_id"],
                    cpp_exit=p.returncode,cpp_stderr=p.stderr[-400:],cpp_missing=missing,cpp_differences=differences,**flags))
    assert len(records)==355 and counts["python_sql_delta_six"]==355
    dump(d/"four_backend_field_audit.json",dict(fields=FIELDS,total=len(records),matched=dict(counts),records=records))
    dump(d/"reference_comparison.json",dict(full_json=archive_matches,
                ledger_fresh_sha256=sha(ledger),ledger_reference_sha256=sha(ref/ledger.name),
                total_views=sum(r["views"] for r in a["releases"]),ecosystem=len(a["claims"]),controlled=len(c["cases"]),
                untouched_gate_checks=gates["checks"]))
    print(dict(counts),archive_matches)
if __name__=="__main__":main()

