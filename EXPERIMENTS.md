# Checking the results and rebuilding the experiments

## Offline checks

From the repository root, use Python 3.12 with NumPy and Pillow.

```sh
python -B scripts/verify_repository.py --check-sha256
```

The [individual checks](README.md#reproduce-the-results) recompute selection margins and training contrasts from frozen predictions, check first decisions against simulated worlds, reconstruct costs from recorded routes and regenerate the appendix tables. They run on CPU. Retraining, timing campaigns, policy execution and full solver runs are separate experiments.

## Replay the original policies and recorded routes

Three optional CPU commands compile the native C++20 code in a temporary directory. Use a POSIX host with Python 3.12 and NumPy. Set `CXX` to a compiler executable if the default `c++` is unavailable. Leave assertions enabled.

```sh
python -B scripts/replay_active.py
python -B scripts/replay_patrols.py
python -B scripts/replay_dispatch.py 1.0
```

The [active replay](scripts/replay_active.py) recomputes the ordered audits, issuance events, first decisions, progress curves and verification counts. The default checks the 72 seed-zero histories at tolerance 0.01 across all four regimes, six policies and three objectives. Add `--all` for all 5,220 histories. The optional `--workers N` sets the number of CPU workers. Machine-specific latency is excluded. Curve areas may differ by at most 1e-12.

The [patrol replay](scripts/replay_patrols.py) uses the actions in the 1,260 simulated routes. It reconstructs the scene, platform and sensor fields from the release projection, repeats the event and ranking checks at six tolerances, and compares the cost summaries, paired contrasts and Pareto sets. It requires exactly the same decisions and allows up to 1e-9 absolute difference in floating-point fields. This mode takes the route sequence as an input. The [dispatch replay](scripts/replay_dispatch.py) independently selects the next action at each step. It uses the historical seeds, environment, policies and retry probabilities, without supplying the recorded sequence as a policy input. The default checks seven schedules for seed zero and retry probability 0.15 at one rail cost multiplier. To compare all 1,260 schedules with the archived traces, run

```sh
for rho in 0.5 1.0 2.0
do
  python -B scripts/replay_dispatch.py "$rho" --all || exit 1
done
```

The scheduler verifies the hashes of the two decompressed [metadata tables](results/suite_cde_calculus/E/dispatch/) against the original audit. The 4,842 InspecSafe-V1 [view records](results/suite_b_vision/screens/views.csv.gz) identify 3,151 distinct staged units. Joining their identifiers to `reconstructed_units.csv` supplies the scene, platform and split. The replay checks every view's split and label against this table. The independent route comparison requires identical visit sequences, simulated costs, decisions and event times. Only the machine timings for setup, initial dispatch, offline planning and per-visit execution are excluded. These are simulated routes. The replay does not establish how often the same site was visited in the original inspection.

## Replay one simulated trajectory

This optional example executes the native joint Minimax policy with the nine RGB configurations, G3, seed 0 and tolerance 0.01. Run it from the repository root with Bash, Python, NumPy and a C++20 compiler. It builds in a fresh directory that you can remove afterwards.

```sh
(
  set -eu
  work=$(python -B -c 'import tempfile; print(tempfile.mkdtemp())')
  echo "Scratch directory $work"
  cp -R src/active_calculus/v2_calculus "$work/"
  c="$work/v2_calculus"
  b=results/suite_b_vision
  mkdir -p "$c/forensics_distortion"
  cp "$b/panels/canonical/inspec.npz" "$c/minimax_kappa/"
  cp "$b/forensics/exp_a_visual_forensics.json" "$c/forensics_distortion/"
  export PACE_V2_ROOT="$work"
  cd "$c/active_voi_robots/study4"
  "${CXX:-g++}" -std=c++20 -O3 -fPIC -shared active.cpp -o engine.so
  python -B -c 'import part_a; r=part_a.one("G3",0,0,2,0.01); print(len(r["audits"]),r["BA_auc"],r["joint_auc"])'
)
```

The corresponding row of `results/suite_cde_calculus/E/active_trajectories.json.gz` has 286 audits, BA area 0.92151743 and joint area 0.95781498. Both areas integrate the completion curves over 383 possible audits. This example starts from the canonical panel and the recorded proximity data.

## Rebuilding the research environment

The modules in `src/` preserve several experiment layouts. A full run needs additional staged inputs and intermediate files. Use a separate workspace, keep Python checks enabled and inspect resource assignments before launching jobs. Some drivers write beside the sources, reuse caches or wait for earlier jobs. Review new receipts for machine identifiers and local paths before sharing them.

The recorded Linux runs used Python 3.12.3, NumPy 1.26.4, SciPy 1.14.1 and GCC 13.3. The active studies also support NumPy's newer `trapezoid` interface. Treat timing on another system as a new measurement.

### A. Release audits and timing

Map `src/provenance_engine/` to `work_suite_a/` and its `engine_src/` to `work_suite_a/engine/src/`. Restore the engine inputs, reference runs, `v2_artifact_ref/` and `pydeps/` as required by the stage. The independent timing driver extracts `src_archive/pace_v1_engine_inputs_runs_results.tar.gz` from the workspace root. The public projections alone cannot supply that archive.

The native programs require C++20, json-c and libcrypto. The runners use Linux procfs, `taskset`, `timeout`, `nice`, `lscpu` and GNU time (set `PACE_GNU_TIME` to its executable if needed). Put `g++` and, for the legacy collector, `g++-13` on PATH. The reference used a Xeon Platinum 8280L with explicit CPU affinity and one thread each for OpenMP, OpenBLAS, MKL and NumExpr. Check the assigned CPU set against each runner's core numbers. The audit dependencies included SymPy 1.13.1, RDFLib 7.6.0 and pySHACL 0.40.2.

### B. Vision and training interventions

Follow the [input manifest](INPUT_MANIFEST.md) for revisions and weights. Reconstruct the 256 × 256 JPEG staging tree and matching `data/*_ledger.jsonl` files, verify hashes, and rebuild features, fit receipts and predictions in dependency order. `scripts/project_views.py` exports counts from an existing hash-checked ledger. It cannot create the ledger from images.

For the expanded run, copy the contents of `src/vision_forensics/` into `results/suite_b_vision/code/`. Supply `data/` and `weights/` at the workspace root and make the same weights available beside `code/` for the base models. The standalone `run_gpu.py` expects data, weights, cache and results beside its code directory. Scoring kernels require C++17. The stage monitors require prior outputs and logs.

The recorded stack included Pillow 12.3.0, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, CUDA 12.4, cuDNN 90100 and NVIDIA driver 570.133.07. Canonical intervention receipts identify RTX 2080 Ti cards and modern fits identify RTX 4090 cards. Fitting uses seeds 42–46 and deterministic algorithms.

From the reconstructed output directory, pass `bash code/launch.sh` one assigned physical index or full device identifier from `nvidia-smi`, then the script and its arguments. For CPU stages use `cpu`. The chain driver reads the selector from `PACE_GPU`. The launcher checks inherited CUDA visibility before selecting one device, uses PCI ordering, sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and accepts `PACE_PYTHON` (default `python3`).

The expanded runtime uses four PyTorch threads. The standalone benchmark retains two threads, a 0.62 memory fraction and the RTX 2080 Ti check. Set `PACE_GPU_MODEL` to an exact PyTorch device name to require that model in either runtime, overriding the standalone model default.

### C–E. Ranking, repair and simulated observation

Place `src/active_calculus/` in a workspace directory beside `results/`. Its `drivers/build.py` uses that working directory to build shared objects in parallel. Set `PACE_V2_ROOT` to the directory containing `v2_calculus/`. Restore solver inputs, intermediate cells and stage-specific libraries, including `engine.so` beside each study. Expanded repair reads the expanded panel from the sibling results tree and needs its own compatible library. When running the historical drivers directly, supply their inputs under `inputs/release/vision/` and `inputs/release/engine/`. The standalone dispatch replay constructs these directories automatically. The optimization runs used HiGHS 1.16.1 via `highspy`.
