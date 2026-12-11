# PACE: Provenance-Aware Release Auditing and Active Ranking Certification for Industrial Visual Inspection Systems

Official code, five-layer W3C PROV-O/SHACL schemas and instance graphs, deterministic SQL replay bundles, frozen multi-seed vision prediction panels, exact minimax and MILP certificates, active/multi-robot verification traces, reproducible figure/table scripts, and the Online Technical Appendix accompanying:

> **Provenance-Aware Release Auditing and Active Ranking Certification for Industrial Visual Inspection Systems**  
> Zixi Wang, Weimin Wu  
> *State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University, Hangzhou 310027, China*  
> Submitted to *Advanced Engineering Informatics* (Elsevier)

![Graphical Abstract](supplementary/Graphical_Abstract.png)

## Overview

Industrial visual inspection teams select deployment detectors across tunnels, conveyors, power corridors, and manufacturing lines from curated multi-platform benchmark releases. Yet published releases frequently omit verified physical-asset crosswalks, package unequal view multiplicities per unit, and report sensor headers without synchronization evidence. Under these open-identity releases, binary pass/fail validators either admit unverified leaderboard claims or discard an entire benchmark without identifying which model comparisons survive.

**PACE** unifies a **five-layer W3C PROV-O/SHACL industrial provenance information model** (Physical Facility Asset → Mission/Platform/Sensor → Multi-View Capture → Release Split Ledger → Evaluation & Sign-Off Contract) with a **four-stage active evaluation calculus** (**Verify → Quantify → Repair → Act**):

- **Verify (`src/provenance_engine/`, `results/suite_a_engine/`)**: Strong Kleene three-valued semantics (`SUPPORTED`, `UNSUPPORTED`, `NOT_EVALUABLE`) projected identically across W3C `RDFLib 7.6 + pySHACL 0.40.2`, deterministic SQLite replay (`195` witness bundles, `2,204` SQL queries), and compiled C++20 incremental view maintenance (IVM) — achieving **164/164** ecosystem accuracy across 9 releases (8 benchmark families, 43,325 units / 45,104 views), **100%** three-backend verdict parity across 15 five-layer RDF graphs, a **131.9×** speedup over `pySHACL` at 10,000 units (**152.2×** peak at 2,500 units), and **53.8 ms** cold-start auditing on one million synthetic units.
- **Vision Forensics, Distortion & Causal Retraining (`src/vision_forensics/`, `results/suite_b_vision/`)**: Exact Radon–Nikodym distortion identities (verified to $\le 2.56\times 10^{-15}$ residual across 330 nonpooled cells) and **949** five-seed evaluation runs spanning 15 RGB configurations (`ConvNeXt-Tiny`, `Swin-Tiny`, `ViT-B/16`, CNN fine-tuning, frozen probes, and multi-view attention MIL) across `InspecSafe-V1`, `MPDD`, and `AeBAD`.
- **Quantify & Repair (`src/active_calculus/`, `results/suite_cde_calculus/`)**: Exact minimax closes all **3,988/3,988** canonical and expanded deletion breakdown ($\kappa^*$) queries (`19,020` outer-envelope evaluations with zero inversions); `HiGHS 1.16.1` solves all **24/24** real linear/stratified and **50/50** synthetic multi-row margin-repair MILPs to **0.00%** global optimality gap, while `PACE-MarginRepair` averages **1.017–1.057×** of proven optimum at **286–752×** lower mean runtime and scales to all **79/79** expanded 15-RGB obligations (including nonlinear five-seed F1).
- **Act (`src/active_calculus/`, `results/suite_cde_calculus/E/`)**: Anytime-sound $\varepsilon$-indifference active verification (`5,220` bit-for-bit replayed trajectories) and paired heterogeneous multi-robot closed-loop verification (`1,260` simulated missions across 9 rail-cost and sensor-failure regimes) achieve **4.0–4.2×** fewer audits than Random for 90% joint certification in G3/G4 ($\varepsilon=0.01$), save **32.91%–38.83%** simulated mission cost, and maintain **zero false certifications** across **990.35 million** pooled state checks.

## Repository Structure

```text
pace-industrial-inspection-audit/
├── src/
│   ├── provenance_engine/       # Stage 1: W3C PROV-O/SHACL, SQLite replay, & C++20 IVM source code
│   ├── vision_forensics/        # Vision: 15-RGB training, forensics, Radon-Nikodym distortion & causal DiD
│   └── active_calculus/         # Stages 2-4: C++20/Python exact minimax, MILP repair, VoI & robot simulator
├── results/
│   ├── suite_a_engine/          # Ecosystem/ablation audits, 195 SQL replay bundles, 1M scaling, 15 RDF graphs & shapes
│   ├── suite_b_vision/          # Frozen 5-seed prediction panels (.npz/.jsonl.gz), forensics & exact DiD tables
│   └── suite_cde_calculus/      # 3,988 κ* certificates, 19,020 envelopes, 74 zero-gap MILPs, 5,220+1,260 traces
├── scripts/
│   ├── verify_repository.py     # Single-command end-to-end verification gate
│   └── generate_appendix_tables.py  # Programmatic LaTeX generator for Appendix Tables S1-S11
├── supplementary/
│   ├── Online_Technical_Appendix.pdf  # Complete proofs (Theorems 1-9) and machine-generated Tables S1-S11
│   ├── Graphical_Abstract.{png,pptx}  # Mandatory Graphical Abstract (2502x1001 px + editable PPTX)
│   ├── fig1_scenario.pptx       # Editable PPTX diagrams (Figs. 1-3)
│   ├── fig2_information_model.pptx
│   ├── fig3_pace_calculus.pptx
│   ├── Highlights.txt           # Five journal highlights (<= 85 characters each)
│   ├── appendix_tables.tex      # Programmatically generated Tables S1-S11
│   └── figures/                 # Vector PDFs (Figs. 1-10), Blender 3D script, plotting scripts & thumbnails
├── INPUT_MANIFEST.md            # Pinned dataset DOIs/commits, derived digests & fail-closed checkpoint checker
├── SHA256SUMS.txt               # Full cryptographic integrity manifest for every file in this repository
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Verify Repository Integrity, Numerical Claims & Tables S1–S11

```bash
python3 scripts/verify_repository.py --check-sha256
```

To independently regenerate Appendix Tables S1–S11 and verify byte-identical output:

```bash
python3 scripts/generate_appendix_tables.py --results results --out /tmp/appendix_tables_check.tex
diff -u supplementary/appendix_tables.tex /tmp/appendix_tables_check.tex
```

### 3. Regenerate Vector Data Figures (Figs. 4–10)

```bash
PYTHONDONTWRITEBYTECODE=1 PACE_AEI_RESULTS="$(pwd)/results" python3 supplementary/figures/make_aei_figures.py
```

### 4. External Datasets & Pretrained Checkpoints

Raw upstream industrial inspection image archives and third-party ImageNet-1K pretrained checkpoints are governed by their original upstream licenses and are not redistributed here. See [`INPUT_MANIFEST.md`](INPUT_MANIFEST.md) for exact dataset DOIs, pinned Hugging Face revisions (`InspecSafe-V1` and `Unified-IAD`), derived ledger/graph SHA-256 digests, staged thumbnail attributions (CC-BY-4.0), and a fail-closed Python verification script covering all seven `torchvision 0.21.0` checkpoints.

## Citation

```bibtex
@article{wang2026pace,
  title   = {Provenance-Aware Release Auditing and Active Ranking Certification for Industrial Visual Inspection Systems},
  author  = {Wang, Zixi and Wu, Weimin},
  journal = {Advanced Engineering Informatics},
  year    = {2026},
  note    = {Submitted manuscript; code and replication package at https://github.com/perceptie/pace-industrial-inspection-audit}
}
```

## License

All original source code, verification scripts, and figure/table generation scripts in this repository are released under the [MIT License](LICENSE). Underlying public industrial inspection datasets and staged photographic thumbnails (`InspecSafe-V1`, CC-BY-4.0) remain governed by their respective upstream licenses listed in [`INPUT_MANIFEST.md`](INPUT_MANIFEST.md).
