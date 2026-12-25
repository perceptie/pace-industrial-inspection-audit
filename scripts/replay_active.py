"""Rebuild the native active-verification policy and compare complete histories.

Requires a C++20 compiler, NumPy and a POSIX host. By default check seed 0
at tolerance 0.01 in all four regimes. Use --all for the full experiment.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def prepare(work):
    calculus = work/"v2_calculus"
    shutil.copytree(ROOT/"src/active_calculus/v2_calculus", calculus,
                    ignore=shutil.ignore_patterns("*.so","__pycache__","*.pyc"))
    inputs = ROOT/"results/suite_b_vision"
    shutil.copyfile(inputs/"panels/canonical/inspec.npz",calculus/"minimax_kappa/inspec.npz")
    views = calculus/"forensics_distortion"
    views.mkdir(exist_ok=True)
    shutil.copyfile(inputs/"forensics/exp_a_visual_forensics.json",views/"exp_a_visual_forensics.json")
    study = calculus/"active_voi_robots/study4"
    cmd = [os.environ.get("CXX","c++"),"-std=c++20","-O3","-fPIC","-shared",
           "active.cpp","-o","engine.so"]
    subprocess.run(cmd,check=True,cwd=study)


def initialize(work):
    sys.dont_write_bytecode = True
    os.environ["PACE_V2_ROOT"] = str(work)
    sys.path.insert(0,str(work/"v2_calculus/active_voi_robots/study4"))
    import part_a
    if not Path(part_a.__file__).resolve().is_relative_to(work):
        raise RuntimeError("Loaded a different policy implementation")


def compare(row):
    import part_a as policy
    key = (row["regime"], row["seed"], row["policy"], row["objective"], row["eps"])
    result = policy.one(key[0], key[1], policy.policies.index(key[2]),
                        policy.objs.index(key[3]), key[4])
    # JSON round-trip converts the tuples returned by the native wrapper to lists.
    actual = json.loads(json.dumps(result,allow_nan=False))
    if set(actual)!=set(row):
        raise RuntimeError((key,"fields differ"))
    for name,value in actual.items():
        if name=="latency_ms" or value==row[name]:
            continue
        if name in {"BA_auc","joint_auc"} and value is not None and row[name] is not None:
            if abs(value-row[name])<=1e-12:
                continue
        raise RuntimeError((key,"mismatch in "+name))
    if actual["false"] or len(actual["latency_ms"])!=len(actual["audits"]):
        raise RuntimeError((key,"invalid replay"))
    return Counter(trajectories=1, audits=len(actual["audits"]),
                   pair_states=actual["pair_state_checks"],top_states=actual["top_state_checks"],
                   pair_decisions=len(actual["pair_issuance"]), top_decisions=len(actual["top_issuance"]))


def run(all_runs,workers):
    if not __debug__:
        raise RuntimeError("Run without -O so that the original policy assertions are enabled")
    if workers<1:
        raise ValueError("Specify a positive worker count")
    with gzip.open(ROOT/"results/suite_cde_calculus/E/active_trajectories.json.gz","rt") as f:
        rows=json.load(f)["runs"]
    keys={(r["regime"],r["seed"],r["policy"],r["objective"],r["eps"]) for r in rows}
    if len(keys)!=5220 or len(keys)!=len(rows):
        raise ValueError("Wrong trajectory inventory")
    if not all_runs:
        rows=[r for r in rows if r["seed"]==0 and r["eps"]==0.01]
        if len(rows)!=72:
            raise ValueError("Wrong seed-zero inventory")
    total=Counter()
    with tempfile.TemporaryDirectory(prefix="pace-active-") as temp:
        work=Path(temp).resolve()
        prepare(work)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize,initargs=(work,)) as pool:
            for n,counts in enumerate(pool.map(compare,rows,chunksize=3),1):
                total.update(counts)
                if n%300==0 or n==len(rows):
                    print(n,"of",len(rows),"complete histories matched",flush=True)
    print(json.dumps(total,sort_keys=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all",action="store_true",help="Replay all 5,220 trajectories")
    cli.add_argument("--workers",type=int,default=1,help="Concurrent CPU workers (default 1)")
    opts=cli.parse_args()
    run(opts.all,opts.workers)
