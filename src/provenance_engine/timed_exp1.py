"""Timed independent reference rerun from a new empty results directory."""
import datetime
import shutil
import tempfile
import tarfile
from common import *
def main():
    folder=Path(tempfile.mkdtemp(prefix="timed-reference-",dir=WORK))
    eng=folder/"engine"
    arch=ROOT/"src_archive/pace_v1_engine_inputs_runs_results.tar.gz"
    history=["exp4_scalability.json","exp4_summary.csv","exp5_incremental.json","exp5_summary.csv"]
    with tarfile.open(arch) as t:
        for m in t:
            parts=Path(m.name).parts
            assert parts[0]=="pace_pace_20261130" and ".." not in parts
            if len(parts)<3:continue
            relative=Path(*parts[1:])
            if parts[2] not in ("inputs","src") and relative.as_posix() not in {
                "engine/runs/r1_before.json",*["engine/results/"+h for h in history]}:continue
            if not m.isfile():continue
            dst=folder/relative
            dst.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as inp,dst.open("wb") as out:shutil.copyfileobj(inp,out)
    phases=[("compile",["g++","-O3","-std=c++20","src/pace_cpp.cpp","-o","pace_cpp","-ljson-c","-lcrypto"]),
        ("ecosystem",[sys.executable,"src/verify_suites.py","1"]),("controlled",[sys.executable,"src/verify_suites.py","3"]),
        ("controlled_interop",[sys.executable,"src/shacl_interop.py"]),("replay",[sys.executable,"src/retain_replay.py"]),
        ("original_gate",[sys.executable,"src/finalize.py"])]
    receipts=[]
    for name,args in phases:
        argv=["taskset","-c","45","nice","-n","10",*args]
        timer=folder/(name+".rss")
        t=time.perf_counter_ns()
        p=subprocess.run([os.environ.get("PACE_GNU_TIME", "time"),"-f","%M","-o",str(timer),*argv],cwd=eng,text=True,capture_output=True)
        elapsed=(time.perf_counter_ns()-t)*1e-9
        receipts.append(dict(phase=name,argv=argv,exit=p.returncode,wall_s=elapsed,
            peak_rss_MiB=int(timer.read_text().splitlines()[-1])/1024,stdout=p.stdout,stderr=p.stderr))
        print(name,p.returncode,elapsed,flush=True)
        dump(OUT/"exp1/timed_reference_rerun.json",dict(working_directory=str(eng),archive_sha256=sha(arch),stages=receipts))
        assert p.returncode==0,(name,p.stderr)
    checks={k:sha(eng/"results"/k)==sha(ENGINE/"results"/k) for k in [
       "exp1_ecosystem_audit.json","exp3_ablations_160.json","replay_manifest.json","replay_witnesses.jsonl.gz",
       "shacl_interoperability.json","verification_gate.json"]}
    checks["native_binary"]=sha(eng/"pace_cpp")==sha(ENGINE/"pace_cpp")
    assert all(checks.values()),checks
    dump(OUT/"exp1/timed_reference_rerun.json",dict(working_directory=str(eng),archive_sha256=sha(arch),
        historical_input_only=history,stages=receipts,replicate_byte_identity=checks))
if __name__=="__main__":main()

