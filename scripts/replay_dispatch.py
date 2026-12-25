"""Recompute the simulated two-platform route choices from seeds and metadata.

The default checks seven policies for seed zero and retry probability 0.15.
Use --all to compare every route at the specified rail multiplier. The study
itself checks the two decompressed metadata files against the audit hashes.
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ROUTES = RESULTS / "suite_cde_calculus/E"
TIMES = {"per_visit_ms", "initial_online_ms", "setup_ms", "offline_route_ms"}


def release_files(work):
    release = work / "inputs/release"
    meta = release / "engine/inputs/evidence/revision_20261010/metadata"
    meta.mkdir(parents=True)
    for name in ("reconstructed_units.csv", "release_unit_availability.jsonl"):
        with gzip.open(ROUTES/"dispatch"/(name+".gz"), "rb") as inp:
            (meta/name).write_bytes(inp.read())
    (release / "engine/results").mkdir()
    audit = "exp1_ecosystem_audit.json"
    shutil.copyfile(RESULTS/"suite_a_engine/exp1"/audit, release/"engine/results"/audit)

    # Only the staged unit identifiers and three attributes enter the ledger check.
    # Site identity, measurements and image paths are not supplied to the policy.
    with (meta/"reconstructed_units.csv").open(newline="") as f:
        units = {r["unit"]: r for r in csv.DictReader(f)}
    ledger = {}
    views = 0
    with gzip.open(RESULTS/"suite_b_vision/screens/views.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] != "inspec":
                continue
            u = r["unit"]
            if r["split"] != units[u]["split"] or r["label"] != units[u]["anomaly"]:
                raise ValueError("Inconsistent view assignment for "+u)
            ledger[u] = {k: units[u][k] for k in ("unit","scene","platform","split")}
            views += 1
    if (len(units), len(ledger), views) != (3234, 3151, 4842):
        raise ValueError("Unexpected staged inventory")
    (release / "vision/data").mkdir(parents=True)
    with (release / "vision/data/inspec_ledger.jsonl").open("w") as f:
        for row in ledger.values():
            f.write(json.dumps(row)+"\n")


def prepare(work):
    calc = work / "v2_calculus"
    shutil.copytree(ROOT/"src/active_calculus/v2_calculus", calc,
                    ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"))
    source = RESULTS / "suite_b_vision"
    shutil.copyfile(source/"panels/canonical/inspec.npz", calc/"minimax_kappa/inspec.npz")
    (calc/"forensics_distortion").mkdir(exist_ok=True)
    distance = "exp_a_visual_forensics.json"
    shutil.copyfile(source/"forensics"/distance, calc/"forensics_distortion"/distance)
    release_files(work)
    study = calc / "active_voi_robots/study3"
    subprocess.run([os.environ.get("CXX","c++"), "-std=c++20", "-O3", "-shared", "-fPIC",
                    "engine.cpp", "-o", "engine.so"], check=True, cwd=study)
    return study


def repeat(rail, full):
    if not __debug__:
        raise RuntimeError("Run without -O to preserve the original study assertions")
    with tempfile.TemporaryDirectory(prefix="pace-dispatch-") as td:
        work = Path(td).resolve()
        study = prepare(work)
        os.environ.update(PACE_V2_ROOT=str(work), RHO=rail)
        sys.path.insert(0, str(study))
        sys.dont_write_bytecode = True
        import study3
        if Path(study3.__file__).resolve().parent != study:
            raise RuntimeError("Loaded a different scheduler")
        with gzip.open(ROUTES/f"robot_traces_rho_{rail}.json.gz", "rt") as f:
            runs = json.load(f)["runs"]
        keys = {(r["seed"], r["retry"], r["policy"]) for r in runs}
        if len(runs) != 420 or len(keys) != 420:
            raise ValueError("Wrong number of routes")
        count = visits = 0
        for r in runs:
            if not full and (r["retry"] != .15 or r["seed"] != 0):
                continue
            key = r["seed"], r["retry"], r["policy"]
            actual = json.loads(json.dumps(study3.simulation(*key), allow_nan=False))
            if set(actual) != set(r) or actual["false"]:
                raise ValueError((key, "Unexpected route output"))
            for field, value in r.items():
                if field not in TIMES and actual[field] != value:
                    raise ValueError((key, "Difference in "+field))
            count += 1
            visits += actual["visits"]
            if count % 70 == 0:
                print(rail, count, "routes,", visits, "visits", flush=True)
        if count != (420 if full else 7):
            raise ValueError("Incomplete replay")
        print("PASS", rail, count, "matching routes,", visits, "visits", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rho", choices=("0.5","1.0","2.0"), help="Rail cost multiplier")
    cli.add_argument("--all", action="store_true", help="Replay 420 schedules at this multiplier")
    args = cli.parse_args()
    repeat(args.rho, args.all)
