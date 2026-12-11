#!/usr/bin/env python3
"""
Standalone verification gate for the PACE public replication repository.
Verifies:
  1. SHA-256 cryptographic integrity across all repository assets (when --check-sha256 is set)
  2. Exact core empirical claims across Stages 1-4 directly from results/
  3. Byte-identical regeneration of supplementary/appendix_tables.tex (Tables S1-S11)
  4. Graphical Abstract dimensions, PPTX metadata cleanliness, and Highlights length compliance
  5. Portable syntax and path resolution for the Blender 3D scene script
"""
import argparse
import csv
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SUPP = ROOT / "supplementary"

errors = []


def check(cond: bool, msg: str):
    if cond:
        print(f"[PASS] {msg}")
    else:
        print(f"[FAIL] {msg}")
        errors.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-sha256", action="store_true", help="Verify every file listed in SHA256SUMS.txt")
    args = ap.parse_args()

    # 1. Optional full SHA-256 verification
    if args.check_sha256:
        manifest = ROOT / "SHA256SUMS.txt"
        check(manifest.is_file(), "SHA256SUMS.txt present")
        ok = 0
        bad = []
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            want, rel = line.split("  ", 1)
            p = ROOT / rel
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
                bad.append(rel)
            else:
                ok += 1
        check(not bad, f"SHA-256 manifest verified ({ok} passed, {len(bad)} failed)")

    # 2. Highlights & Graphical Abstract checks
    hl = SUPP / "Highlights.txt"
    check(hl.is_file(), "supplementary/Highlights.txt exists")
    if hl.is_file():
        items = [ln.lstrip("-•* ").strip() for ln in hl.read_text().splitlines() if ln.strip()]
        check(3 <= len(items) <= 5, f"Highlights count = {len(items)} (required 3-5)")
        for i, it in enumerate(items, 1):
            check(len(it) <= 85, f"Highlight #{i} length = {len(it)} <= 85")

    ga_png = SUPP / "Graphical_Abstract.png"
    check(ga_png.is_file(), "supplementary/Graphical_Abstract.png exists")
    if ga_png.is_file():
        im = Image.open(ga_png)
        check(im.size[0] >= 1328 and im.size[1] >= 531, f"Graphical Abstract PNG = {im.size[0]}x{im.size[1]} (>= 1328x531)")

    for pptx_p in sorted(SUPP.glob("*.pptx")):
        with zipfile.ZipFile(pptx_p) as zf:
            core = zf.read("docProps/core.xml").decode("utf-8", errors="ignore")
            check(re.search(r"steve\s+canny|/(?:Users|home)/", core, flags=re.I) is None, f"PPTX metadata clean: {pptx_p.name}")

    # 3. Stage 1 engine scaling, W3C PROV-O/SHACL speedups & ecosystem accuracy
    e1 = json.loads((RES / "suite_a_engine/exp1/exp1_ecosystem_audit.json").read_text())
    pace_overall = next(r for r in e1["systems"] if r["release"] == "OVERALL" and r["system"] == "PACE")
    check(pace_overall["correct"] == 164 and pace_overall["n"] == 164, "Stage 1 ecosystem accuracy = 164/164")

    a1 = list(csv.DictReader((RES / "suite_a_engine/a1/cell_statistics.csv").open()))
    cpp_1m = next(float(r["seconds_median"]) for r in a1 if int(r["N"]) == 1000000 and r["backend"] == "cpp" and r["mode"] == "cold_full")
    check(abs(cpp_1m - 0.0538242) < 1e-4, f"Stage 1 C++20 1M cold-start = {cpp_1m:.6f} s")

    a2 = list(csv.DictReader((RES / "suite_a_engine/a2/cell_statistics.csv").open()))
    by_a2 = {(r["name"], r["backend"]): float(r["seconds_median"]) for r in a2}
    r10k = by_a2[("synthetic-10000", "pyshacl")] / by_a2[("synthetic-10000", "cpp")]
    r2500 = by_a2[("synthetic-2500", "pyshacl")] / by_a2[("synthetic-2500", "cpp")]
    check(abs(r10k - 131.863) < 0.2 and abs(r2500 - 152.228) < 0.2, f"W3C pySHACL speedups: 10k={r10k:.2f}x, peak 2.5k={r2500:.2f}x")

    # 4. Stage 2-4 exact deletion breakdowns, 0.00%-gap MILPs & zero-false-cert robot checks
    kl = json.loads((RES / "suite_cde_calculus/expanded_modern_kappa_landscape.json").read_text())
    check(kl["unresolved_cell_count"] == 0, f"Stage 2 expanded deletion unresolved_cell_count = {kl['unresolved_cell_count']}")

    d_rep = json.loads((RES / "suite_cde_calculus/D/part_b_margin_repair.json").read_text())
    real_gaps = [c["methods"][k]["solver"]["gap"] for c in d_rep["cases"] for k in c["methods"] if "Exact-" in k]
    synth_gaps = [r["exact"]["gap"] for r in d_rep["synthetic"]]
    check(len(real_gaps) == 24 and max(real_gaps) == 0.0, f"Stage 3 real MILPs = {len(real_gaps)}/24 at 0.00% gap")
    check(len(synth_gaps) == 50 and max(synth_gaps) == 0.0, f"Stage 3 synthetic MILPs = {len(synth_gaps)}/50 at 0.00% gap")

    tot_pair = tot_rank = tot_false = 0
    for rho in ["0.5", "1.0", "2.0"]:
        rp = json.loads((RES / f"suite_cde_calculus/E/robot_pareto_rho_{rho}.json").read_text())
        for row in rp["rows"]:
            for ev in row["epsilon"].values():
                tot_pair += ev["pair_state_checks"]
                tot_rank += ev["rank_set_state_checks"]
                tot_false += ev["false"]
    check(tot_pair == 851748503 and tot_rank == 62887204 and tot_false == 0,
          f"Stage 4 multi-robot checks = {tot_pair:,} pair + {tot_rank:,} rank, false={tot_false}")

    # 5. Byte-identical regeneration of Tables S1-S11
    with tempfile.TemporaryDirectory() as td:
        out_tex = pathlib.Path(td) / "appendix_tables.tex"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/generate_appendix_tables.py"), "--results", str(RES), "--out", str(out_tex)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        same = out_tex.read_text() == (SUPP / "appendix_tables.tex").read_text()
        check(same, "Programmatic Tables S1-S11 regenerate byte-identically")

    # 6. Portable Blender script syntax check & figure inventory
    bcode = (SUPP / "figures/blender_tunnel_scene.py").read_text()
    compile(bcode, "blender_tunnel_scene.py", "exec")
    check("os.path.dirname(os.path.abspath(__file__))" in bcode, "Blender script output path is portable")
    for fn in [
        "fig4_scaling_and_shacl.pdf", "fig5_scoring_distortion.pdf",
        "fig6_visual_forensics_strata.pdf", "fig7_causal_retraining_did.pdf",
        "fig8_hasse_dominance_15models.pdf", "fig9_repair_dichotomy_optimality.pdf",
        "fig10_active_and_robots.pdf",
    ]:
        check((SUPP / "figures" / fn).is_file(), f"Vector figure present: {fn}")

    print("\n" + ("ALL REPOSITORY CHECKS PASSED (0 FAILURES)!" if not errors else f"FAILED {len(errors)} CHECKS!"))
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
