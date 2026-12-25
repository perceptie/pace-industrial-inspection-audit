"""Recompute certificates and trade-offs along the recorded two-platform routes.

This replays the recorded actions, not the routing optimizer. It needs the same
compiler as replay_active.py. The two metadata columns and sensor lists come
from the public release snapshot. No external training inputs are needed.
"""
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from replay_active import ROOT,prepare


def compare(a,b,key="result"):
    if isinstance(b,dict):
        if not isinstance(a,dict) or set(a)!=set(b):
            raise ValueError(key+" keys differ")
        return max((compare(a[k],value,key+"."+k) for k,value in b.items()),default=0.)
    if isinstance(b,list):
        if not isinstance(a,list) or len(a)!=len(b):
            raise ValueError(key+" list lengths differ")
        return max((compare(v,w,f"{key}[{i}]") for i,(v,w) in enumerate(zip(a,b))),default=0.)
    if type(b) is float and type(a) is float:
        err=abs(a-b)
        if err<=1e-9:
            return err
    if a!=b or type(a)!=type(b):
        raise ValueError((key,a,b))
    return 0.


def replay():
    if not __debug__:
        raise RuntimeError("Run without -O to retain the original simulation checks")
    records=ROOT/"results/suite_cde_calculus/E"
    with tempfile.TemporaryDirectory(prefix="pace-patrol-") as temp:
        work=Path(temp).resolve()
        prepare(work)
        dest=work/"v2_calculus/active_voi_robots"
        study=dest/"study4"
        meta=work/"inputs/release/engine/inputs/evidence/revision_20261010/metadata"
        meta.mkdir(parents=True)
        with gzip.open(ROOT/"results/suite_a_engine/a2/datasets/InspecSafe-V1/snapshot.json.gz","rt") as f:
            units=json.load(f)["audit"]["rows"]
        if len(units)!=len({r["u"] for r in units}) or len(units)!=3234:
            raise RuntimeError("Wrong snapshot inventory")
        with (meta/"reconstructed_units.csv").open("w",newline="") as out:
            csv.writer(out).writerow(["unit","scene","platform"])
            csv.writer(out).writerows((r["u"],r["scene"],r["platform"]) for r in units)
        with (meta/"release_unit_availability.jsonl").open("w") as out:
            for r in units:
                out.write(json.dumps({"unit":r["u"],"sensor_types":r["sensor_types"]})+"\n")
        pairs=sets=runs=0
        for rho in ("0.5","1.0","2.0"):
            env=dict(os.environ,PACE_V2_ROOT=str(work),RHO=rho)
            shutil.copyfile(records/f"robot_traces_rho_{rho}.json.gz",
                            dest/f"study3_heterogeneous_robot_sim_{rho}.json.gz")
            for file in ("part_c.py","pareto.py"):
                subprocess.run([sys.executable,"-B",file],check=True,cwd=study,env=env)
            actual=json.loads((study/f"part_c_anytime_robot_pareto_{rho}.json").read_text())
            original=json.loads((records/f"robot_pareto_rho_{rho}.json").read_text())
            delta=compare(actual,original)
            if len(actual["rows"])!=420 or actual["false"]:
                raise RuntimeError("Incomplete or unsound route replay")
            for row in actual["rows"]:
                runs+=1
                for cell in row["epsilon"].values():
                    pairs+=cell["pair_state_checks"]
                    sets+=cell["rank_set_state_checks"]
                    if cell["false"]:
                        raise RuntimeError("Incorrect certificate in a simulated world")
            print("rho",rho,"420 patrols matched, max absolute difference",delta,flush=True)
        if (runs,pairs,sets)!=(1260,851748503,62887204):
            raise RuntimeError("Unexpected route check count")
        print("PASS",runs,"patrols,",pairs,"pair checks,",sets,"rank-set checks")


if __name__=="__main__":
    replay()
