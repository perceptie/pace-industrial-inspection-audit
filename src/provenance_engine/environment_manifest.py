"""Materialize software, data, and experiment design provenance for this host."""
import datetime
from importlib.metadata import version,PackageNotFoundError
import platform
import shutil
import sqlite3
from common import *
def main():
    def capture(args):return subprocess.check_output(args,text=True).strip()
    packages={}
    for name in ["numpy","sympy","rdflib","pyshacl","scipy","highspy","torch","torchvision"]:
        packages[name]=version(name)
    suite=ROOT/"work_suite_a"
    scripts=["common.py","a1_scale.py","a1_ivm.py","ivm.cpp","a2_rdf.py","a2_run.py","shape_controls.py","theory_receipt.py",
             "verify_exp1.py","native_dag.py","timed_exp1.py","summarize.py","environment_manifest.py","report.py"]
    repro=OUT/"reproduction"
    repro.mkdir(parents=True,exist_ok=True)
    for f in scripts:shutil.copy2(suite/f,repro/f)
    shutil.copy2(ENGINE/"inputs/input_source_sha256.json",repro/"exp1_input_files_sha256.json")
    shutil.copy2(ENGINE/"pace_cpp",repro/"pace_cpp_linux_x86_64")
    shutil.copy2(WORK/"ivm",repro/"ivm_linux_x86_64")
    codehash={str(p.relative_to(ENGINE)):sha(p) for p in sorted((ENGINE/"src").glob("*")) if p.is_file()}
    manifest=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=platform.node(),
        os=platform.freedesktop_os_release(),uname=platform.uname()._asdict(),lscpu=capture(["lscpu"]),
        meminfo_at_collection=Path("/proc/meminfo").read_text().splitlines()[:5],shared_host=True,
        python=sys.version,python_executable=sys.executable,pythonpath=os.environ.get("PYTHONPATH"),
        python_optimize=sys.flags.optimize,python_hash_seed=os.environ.get("PYTHONHASHSEED"),
        packages=packages,sqlite=sqlite3.sqlite_version,compiler=capture(["g++","--version"]).splitlines()[0],
        compiler_command=["g++","-O3","-std=c++20","src/pace_cpp.cpp","-o","pace_cpp","-ljson-c","-lcrypto"],
        ivm_compiler_command=["g++","-O3","-std=c++20","ivm.cpp","-o","ivm","-ljson-c","-lcrypto"],
        threads={k:os.environ[k] for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]},
        devices="CPU-only",ssh_alias="<WORKSTATION>",remote_root=str(ROOT),execution_directory=str(WORK),
        reproduction_layout="Place reproduction scripts in work_suite_a/ alongside engine/ extracted from the staged archive. Keep v2_artifact_ref/ and pydeps/ in the project root. Use the recorded Python and thread variables.",
        entrypoints={"ecosystem":"engine/src/verify_suites.py 1","controlled":"engine/src/verify_suites.py 3",
          "ledger":"engine/src/retain_replay.py","original_gate":"engine/src/finalize.py",
          "clean_independent_reference_repeat":"timed_exp1.py","all_four_field_audit":["native_dag.py","verify_exp1.py"],
          "scale":"a1_scale.py","updates":"a1_ivm.py","middleware":["a2_rdf.py","shape_controls.py","a2_run.py"],
          "symbolic":"theory_receipt.py","aggregation":["summarize.py","environment_manifest.py","report.py"]},
        exp1_archive_sha256=sha(ROOT/"src_archive/pace_v1_engine_inputs_runs_results.tar.gz"),
        engine_build_sha256=sha(ENGINE/"pace_cpp"),ivm_build_sha256=sha(WORK/"ivm"),engine_src_sha256=codehash,
        runner_sha256={n:sha(WORK/n) for n in scripts},shape_sha256=sha(OUT/"a2/contract_shapes.ttl"),
        workload_hashes={p.name:sha(p) for p in sorted((ENGINE/"runs/data").glob("*.bin"))},
        a1=dict(sizes=SCALES,cold_repetitions=7,ivm_repetitions=7,views_per_unit=2,score_levels=8,
            depth=4,claims=8,cv=0,patch_fraction=.001,patch_types=["arrivals","crosswalk","predictions"],
            workload_seed="20261130 + N (NumPy default_rng)",patch_seed="20261209 + 100*rep + mutation_index, rep 0..6",
            cold_cpu="46..52",stream_cpu="31..37",max_parallel=7,timing="Cold includes startup/read/index/queries. Resident IVM includes patch application and report; full rebuild times a fresh index/report from the separately patched raw state. Both use a separately launched process for peak RSS including initialization.",
            quantile="NumPy linear (Hyndman-Fan type 7); IQR=q75-q25; GNU time maximum resident size in KiB/1024"),
        a2=dict(standard=["https://www.w3.org/TR/prov-o/","https://www.w3.org/TR/shacl/"],
              repeats=3,cpus="10..21",max_parallel=12,timeout_s={"real":2400,"synthetic":900},
              synthetic_sizes=[100,500,1000,2500,5000,10000],synthetic_generation="deterministic indexed 2-view units; full generation code in a2_rdf.py",
              inference="none",allow_warnings=False,abort_on_first=False,
              timing="Uncompressed native JSON / RDF N-Triples + Turtle shapes on disk. Wall includes startup, parse/load and validation. Both JSON/RDF generation and compression excluded. Native SQL also produces witnesses; C++ emits its native projection; SHACL emits validation results.",
              states={"Violation":"UNSUPPORTED","Warning only":"NOT_EVALUABLE","no issue":"SUPPORTED"},
              rdf_representation="Synthetic capture ordinals within release units follow source frame count. Explicit physical/mission IDs used only where supplied; actual platform labels/sensor types retained as classifications."),
        original_gate="All original assertions ran with original archived Exp.4/5 timing artifacts as historical gate inputs; A1/A2 timings collected independently.",
        reference_sha256={p.name:sha(p) for p in (ROOT/"v2_artifact_ref/theory").glob("*.py")})
    dump(OUT/"env_manifest.json",manifest)
if __name__=="__main__":main()

