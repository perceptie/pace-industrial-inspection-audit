from concurrent.futures import ThreadPoolExecutor
from common import *
from workload import create

def main():
    for n in SCALES:
        path = create(n, 0)
        for backend in ("cpp", "python", "sql"):
            args = ([ENGINE/"pace_cpp", "scale", path, 4, 8] if backend == "cpp" else
                    [sys.executable, SRC/"scale_runner.py", "child", backend, path, 4, 8])
            def trial(rep):
                row = measured(args, 46+rep)
                row.update(N=n, backend=backend, mode="cold_full", rep=rep, workload_sha256=sha(path))
                dump(OUT/f"a1/raw/scale-{n}-{backend}-{rep}.json", row)
                assert not row["exit"], row
                return row
            with ThreadPoolExecutor(7) as pool:
                rows = list(pool.map(trial, range(7)))
            print(n, backend, [round(r["wall_s"],3) for r in rows], flush=True)
if __name__=="__main__":
    main()

