"""Resident two-view PACE benchmark. SQLite maintains groups and score bins with row triggers."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import numpy as np
from common import *
from workload import create, read
from pace_incremental import State, full, signature, mmap_verdict
from metrics import exact

KINDS = ("arrivals", "crosswalk", "predictions")

def python_trial(u, s, ids, kind, rep, mode):
    if mode == "ivm":
        state = State(u, s, len(u)+len(ids))
        start = time.perf_counter_ns()
        state.apply(ids, kind, rep)
        result = state.result()
    else:
        a = s.reshape(-1, 2)
        if kind == "arrivals":
            extra = u[ids].copy()
            extra["group"] = np.arange(len(u),len(u)+len(ids))
            u = np.concatenate([u,extra])
            a = np.concatenate([a,a[ids]])
        elif kind == "crosswalk":
            u["group"][ids] = (ids+1)%len(u)
        else:
            a[ids,0] = (a[ids,0]+1+rep)%8
        start = time.perf_counter_ns()
        result = full(u, a)
    return {"seconds": (time.perf_counter_ns()-start)*1e-9, "result": result}

def sql_trial(u, s, ids, kind, rep, mode):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE unit(id INTEGER PRIMARY KEY,y INT,g INT,sp INT,a INT,b INT)")
    a = s.reshape(-1,2)
    db.executemany("INSERT INTO unit VALUES (?,?,?,?,?,?)", zip(range(len(u)),u["y"].tolist(),
        u["group"].tolist(),u["split"].tolist(),a[:,0].tolist(),a[:,1].tolist()))
    def index():
        db.executescript("""
        CREATE TABLE bins(y,a,b,f,PRIMARY KEY(y,a,b)) WITHOUT ROWID;
        INSERT INTO bins SELECT y,a,b,count(*) FROM unit GROUP BY y,a,b;
        CREATE TABLE refs(g INTEGER PRIMARY KEY,n0,n1);
        INSERT INTO refs SELECT g,sum(sp=0),sum(sp=1) FROM unit WHERE g>=0 GROUP BY g;
        CREATE TABLE tally(missing,conflict);
        INSERT INTO tally SELECT (SELECT count(*) FROM unit WHERE g<0), (SELECT count(*) FROM refs WHERE n0>0 AND n1>0);
        """)
    def change(ref, sign):
        # Remove the old local conflict, adjust counts, then add the new conflict.
        g = ref+".g"
        return f"""
        UPDATE tally SET missing=missing+({g}<0)*{sign},conflict=conflict-coalesce((SELECT n0>0 AND n1>0 FROM refs WHERE g={g}),0);
        INSERT INTO refs SELECT {g},({ref}.sp=0)*{sign},({ref}.sp=1)*{sign} WHERE {g}>=0
            ON CONFLICT(g) DO UPDATE SET n0=n0+excluded.n0,n1=n1+excluded.n1;
        UPDATE tally SET conflict=conflict+coalesce((SELECT n0>0 AND n1>0 FROM refs WHERE g={g}),0);
        INSERT INTO bins VALUES({ref}.y,{ref}.a,{ref}.b,{sign}) ON CONFLICT(y,a,b) DO UPDATE SET f=f+excluded.f;
        """
    if mode == "ivm":
        index()
        db.executescript("CREATE TRIGGER add_unit AFTER INSERT ON unit BEGIN "+change("new",1)+" END;"+
                         "CREATE TRIGGER edit_unit AFTER UPDATE ON unit BEGIN "+change("old",-1)+change("new",1)+" END;")
    def mutate():
        if kind == "arrivals":
            db.executemany("INSERT INTO unit SELECT ?,y,?,sp,a,b FROM unit WHERE id=?",
                           ((len(u)+j,len(u)+j,int(i)) for j,i in enumerate(ids)))
        elif kind == "crosswalk":
            db.executemany("UPDATE unit SET g=? WHERE id=?",((int((i+1)%len(u)),int(i)) for i in ids))
        else:
            db.executemany("UPDATE unit SET a=(a+?)%8 WHERE id=?",((1+rep,int(i)) for i in ids))
        db.commit()
    if mode == "ivm":
        start = time.perf_counter_ns()
        mutate()
    else:
        mutate()
        start = time.perf_counter_ns()
        index()
    missing, conflict = db.execute("SELECT * FROM tally").fetchone()
    terms = Counter()
    for y,a,b,f in db.execute("SELECT y,a,b,f FROM bins WHERE f>0"):
        terms[signature(y*64+a*8+b)]+=f
    result = dict(scores=exact(terms),split=mmap_verdict(missing,conflict),unmapped=missing,conflicts=conflict)
    elapsed=(time.perf_counter_ns()-start)*1e-9
    db.close()
    return dict(seconds=elapsed,result=result)

def bench():
    for n in SCALES:
        path=create(n,0)
        for kind in KINDS:
            def trial(rep):
                seed = 20261209 + 100*rep + KINDS.index(kind)
                candidates = np.arange(0,n,4) if kind=="crosswalk" else n
                ids = np.random.default_rng(seed).choice(candidates,max(1,round(n*.001)),replace=False).astype("<u4")
                patch = path.parent/f"aei-{n}-{kind}-{rep}.bin"
                ids.tofile(patch)
                canonical = None
                for backend in ("cpp","python","sql"):
                    for mode in ("rebuild","ivm"):
                        cmd=[WORK/"ivm"] if backend=="cpp" else [sys.executable,__file__,"child",backend]
                        row=measured([*cmd,path,patch,kind,rep,mode], 31+rep)
                        row.update(N=n,mutation=kind,backend=backend,mode=mode,rep=rep,seed=seed,
                                   workload_sha256=sha(path),patch_sha256=sha(patch),changes=len(ids))
                        if row["exit"]==0:
                            value=row["output"]["result"]
                            if canonical is None: canonical=value
                            row["exact"]=value==canonical
                        dump(OUT/f"a1/raw/patch-{n}-{kind}-{rep}-{backend}-{mode}.json",row)
                        assert row.get("exact"),row
            with ThreadPoolExecutor(7) as pool:
                list(pool.map(trial,range(7)))
            print(n,kind,flush=True)

if __name__=="__main__":
    if sys.argv[1:2]==["child"]:
        backend,path,patch,kind,rep,mode=sys.argv[2:]
        u,s=read(path)
        ids=np.fromfile(patch,"<u4").astype(np.int64)
        print(json.dumps((python_trial if backend=="python" else sql_trial)(u,s,ids,kind,int(rep),mode)))
    else:
        bench()

