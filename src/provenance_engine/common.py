"""Suite A experiment I/O, per-process timing, and measured receipts."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
ENGINE = WORK / "engine"
SRC = ENGINE / "src"
sys.path.insert(0, str(SRC))
ROOT = WORK.parent
OUT = ROOT / "results/suite_a_engine"
SCALES = (1000, 10000, 50000, 100000, 500000, 1000000)

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)

def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def measured(args, affinity, timeout=1200, stdin_file=None):
    import tempfile
    from contextlib import nullcontext
    cmd = ["taskset", "-c", str(affinity), *map(str, args)]
    inp=open(stdin_file,"rb") if stdin_file else nullcontext(None)
    with tempfile.NamedTemporaryFile(dir=WORK) as mem, inp as stream:
        start = time.perf_counter_ns()
        p = subprocess.run([os.environ.get("PACE_GNU_TIME", "time"), "-f", "%M", "-o", mem.name,
                            "timeout", "-k", "5", str(timeout), *cmd], stdin=stream,capture_output=True, text=True)
        elapsed = (time.perf_counter_ns()-start)*1e-9
        peak = int(Path(mem.name).read_text().splitlines()[-1])/1024
    row = dict(command=cmd, exit=p.returncode, timeout_s=timeout, wall_s=elapsed, peak_rss_MiB=peak)
    if stdin_file: row["stdin_file"]=str(stdin_file)
    if p.returncode:
        row["stderr"] = p.stderr[-2500:]
    else:
        row["output"] = json.loads(p.stdout)
    return row

