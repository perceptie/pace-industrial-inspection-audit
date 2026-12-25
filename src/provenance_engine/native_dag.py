"""Execute the archived path-enumerating native evaluator on the two deep DAG fixtures."""
import gzip
from concurrent.futures import ThreadPoolExecutor
from common import *
def run(record):
    name=record["name"]
    command=["taskset","-c","38" if name=="W4-diamond" else "39",str(ENGINE/"pace_cpp"),"audit"]
    start=time.perf_counter_ns()
    p=subprocess.run(command,input=json.dumps(record["bundle"],ensure_ascii=False)+"\n",
                     capture_output=True,text=True)
    dump(OUT/"exp1"/(name+"_native.json"),dict(command=command,binary_sha256=sha(ENGINE/"pace_cpp"),
        elapsed_s=(time.perf_counter_ns()-start)*1e-9,exit=p.returncode,stdout=p.stdout,stderr=p.stderr))
with gzip.open(ENGINE/"results/replay_witnesses.jsonl.gz","rt") as f:
    tasks=[r for r in map(json.loads,f) if r["name"] in ("W4-diamond","W4-cycle")]
assert len(tasks)==2
with ThreadPoolExecutor(2) as pool:list(pool.map(run,tasks))

