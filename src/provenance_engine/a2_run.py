from concurrent.futures import ThreadPoolExecutor
import gzip
import shutil
from common import *

A2=OUT/"a2"
def validate(name):
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDF,SH
    from pyshacl import validate
    from a2_rdf import E
    from urllib.parse import unquote
    data=Graph().parse(WORK/"a2_input"/name/"graph.nt",format="nt")
    sg=Graph().parse(A2/"contract_shapes.ttl",format="turtle")
    start=time.perf_counter_ns()
    conforms,report,_=validate(data,shacl_graph=sg,inference="none",advanced=False,allow_warnings=False,
                              abort_on_first=False, meta_shacl=False)
    elapsed=(time.perf_counter_ns()-start)*1e-9
    if not isinstance(report,Graph): raise RuntimeError(str(report))
    states={str(c):"SUPPORTED" for c in data.subjects(RDF.type,E.Contract)}
    structural=[];details=[]
    for r in report.subjects(RDF.type,SH.ValidationResult):
        focus=str(report.value(r,SH.focusNode))
        severity=report.value(r,SH.resultSeverity)
        item=dict(focus=focus,shape=str(report.value(r,SH.sourceShape)),severity=str(severity),message=str(report.value(r,SH.resultMessage)))
        details.append(item)
        if focus not in states:structural.append(item); continue
        if severity==SH.Violation: states[focus]="UNSUPPORTED"
        elif severity==SH.Warning and states[focus]!="UNSUPPORTED": states[focus]="NOT_EVALUABLE"
        elif severity!=SH.Warning: raise ValueError(severity)
    assert bool(conforms)==(not details)
    return dict(support={unquote(k.split("/")[-1]):v for k,v in states.items()},validation_s=elapsed,
                conforms=bool(conforms),violations=sorted(details,key=lambda x:(x["focus"],x["shape"],x["message"])),
                structural=structural,triples=len(data),shape_triples=len(sg))

def child(backend,name):
    folder=WORK/"a2_input"/name
    if backend=="cpp":
        with (folder/"snapshot.json").open("rb") as inp:
            os.dup2(inp.fileno(),0)
        os.execv(ENGINE/"pace_cpp", [str(ENGINE/"pace_cpp"),"audit"])
    if backend=="pyshacl": result=validate(name)
    else:
        import pace_sql
        bundle=json.loads((folder/"snapshot.json").read_bytes())
        start=time.perf_counter_ns()
        rows=pace_sql.evaluate(bundle)["claims"]
        result=dict(support={r["id"]:r["support"] for r in rows},validation_s=(time.perf_counter_ns()-start)*1e-9)
    print(json.dumps(result))

def expand(name):
    dest=WORK/"a2_input"/name
    dest.mkdir(parents=True,exist_ok=True)
    for f in ("snapshot.json","graph.nt"):
        with gzip.open(A2/"datasets"/name/(f+".gz"),"rb") as src,(dest/f).open("wb") as out:
            shutil.copyfileobj(src,out)

def trial(job):
    name,backend,rep,cpu=job
    cmd=[ENGINE/"pace_cpp","audit"] if backend=="cpp" else [sys.executable,__file__,"child",backend,name]
    row=measured(cmd,cpu,900 if name.startswith("synthetic-") else 2400,
                 stdin_file=WORK/"a2_input"/name/"snapshot.json" if backend=="cpp" else None)
    row.update(name=name,backend=backend,rep=rep,shapes_sha256=sha(A2/"contract_shapes.ttl") if backend=="pyshacl" else None)
    if not row["exit"] and backend=="cpp":
        rows=row["output"];row["output"]=dict(support={r["id"]:r["support"] for r in rows})
    dump(A2/f"raw/{name}-{backend}-{rep}.json",row)
    print(name,backend,rep,row["exit"],round(row["wall_s"],3),flush=True)
    return row
def main():
    names=json.loads((A2/"datasets.json").read_text())
    only=sys.argv[1] if len(sys.argv)>1 else None
    if not only:
        for name in names:expand(name)
    from queue import Queue
    import threading
    cpus=Queue()
    for c in range(10,22):cpus.put(c)
    jobs=[(name,b,r) for r in range(3) for name in sorted(names,key=lambda x:(not x.startswith("synthetic-"),len(x),x))
          for b in (("pyshacl","sql","cpp") if not only else (only,))]
    def execute(j):
        cpu=cpus.get()
        try:return trial((*j,cpu))
        finally:cpus.put(cpu)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(execute,jobs))
if __name__=="__main__":
    if sys.argv[1:2]==["child"]:child(*sys.argv[2:])
    else:main()

