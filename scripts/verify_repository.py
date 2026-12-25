#!/usr/bin/env python3
"""Verify the archived results, exact BA decisions, simulations and artwork."""
import argparse
import csv
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
sys.dont_write_bytecode = True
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
        seen = set()
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            want, rel = line.split("  ", 1)
            if rel in seen or pathlib.Path(rel).is_absolute() or ".." in pathlib.Path(rel).parts:
                raise ValueError(f"Duplicate or invalid manifest path: {rel}")
            seen.add(rel)
            p = ROOT / rel
            if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
                bad.append(rel)
            else:
                ok += 1
        if (ROOT / ".git").exists():
            files = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).decode().split("\0")
            check(seen == set(files)-{"", "SHA256SUMS.txt"}, "Manifest covers exactly the tracked assets")
        check(ok > 0 and not bad, f"SHA-256 manifest verified ({ok} passed, {len(bad)} failed)")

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

    ga_cap = SUPP / "Graphical_Abstract_caption.txt"
    check(ga_cap.is_file(), "supplementary/Graphical_Abstract_caption.txt exists")
    if ga_cap.is_file():
        cap_txt = ga_cap.read_text()
        check("CC BY 4.0" in cap_txt and "170 confirmations for the original trio or 73 for ranks 1, 3 and 4." in cap_txt,
              "Graphical Abstract caption retains attribution and 1 pp comparison")

    app_pdf = SUPP / "Online_Technical_Appendix.pdf"
    check(app_pdf.is_file() and app_pdf.read_bytes().startswith(b"%PDF-"),
          "supplementary/Online_Technical_Appendix.pdf present")

    # 3. Stage 1 engine scaling, W3C PROV-O/SHACL speedups & ecosystem accuracy
    e1 = json.loads((RES / "suite_a_engine/exp1/exp1_ecosystem_audit.json").read_text())
    pace_overall = next(r for r in e1["systems"] if r["release"] == "OVERALL" and r["system"] == "PACE")
    check(pace_overall["correct"] == 164 and pace_overall["n"] == 164, "Release rule agreement = 164/164")

    a1 = list(csv.DictReader((RES / "suite_a_engine/a1/cell_statistics.csv").open()))
    cpp_1m = next(float(r["seconds_median"]) for r in a1 if int(r["N"]) == 1000000 and r["backend"] == "cpp" and r["mode"] == "cold_full")
    check(abs(cpp_1m - 0.0538242) < 1e-4, f"Stage 1 C++20 1M cold-start = {cpp_1m:.6f} s")

    a2 = list(csv.DictReader((RES / "suite_a_engine/a2/cell_statistics.csv").open()))
    by_a2 = {(r["name"], r["backend"]): float(r["seconds_median"]) for r in a2}
    r10k = by_a2[("synthetic-10000", "pyshacl")] / by_a2[("synthetic-10000", "cpp")]
    r2500 = by_a2[("synthetic-2500", "pyshacl")] / by_a2[("synthetic-2500", "cpp")]
    check(abs(r10k - 131.863) < 0.2 and abs(r2500 - 152.228) < 0.2, f"pySHACL / native path ratios: 10k={r10k:.2f}x, peak 2.5k={r2500:.2f}x")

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

    # Independent calculations on the training inventories and traces.
    from check_screens import check as screens
    from check_selection import populations, plans
    from check_profiles import check as exhaustive
    from check_observations import verify as observations
    screens()
    populations()
    plans()
    exhaustive()
    observations()
    from check_intervention import check as intervention
    intervention(RES)

    # 5. Byte-identical regeneration of Tables S1-S14
    with tempfile.TemporaryDirectory() as td:
        out_tex = pathlib.Path(td) / "appendix_tables.tex"
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/generate_appendix_tables.py"), "--results", str(RES), "--out", str(out_tex)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        same = out_tex.read_bytes() == (SUPP / "appendix_tables.tex").read_bytes()
        check(same, "Programmatic Tables S1-S14 regenerate byte-identically")

    # 6. Final figure inventory, verbatim original inspection frames, and sensitivity scripts
    figures = SUPP / "figures"
    stems = (
        "fig1_scene", "fig2_contract", "fig3_scoring", "fig4_ranks",
        "fig5_frontiers", "fig6_conflict", "fig7_feedback", "fig8_patrol",
        "figS1_scaling", "figS2_strata", "figS3_retraining", "figS4_cost", "figS5_wait", "graphical_abstract",
    )
    for stem in stems:
        p = figures / (stem + ".pdf")
        check(p.is_file() and p.read_bytes().startswith(b"%PDF-"), f"Figure present: {stem}")
    sources=figures/'thumbnails'
    with (sources/'source.csv').open(newline='') as stream:
        raw_frames=list(csv.DictReader(stream))
    digest_set=set()
    raw_bytes_map={}
    for row in raw_frames:
        name=row['file']
        if pathlib.Path(name).name!=name:
            raise ValueError("Expected an image filename")
        source=sources/name
        raw_data=source.read_bytes()
        digest=hashlib.sha256(raw_data).hexdigest()
        with Image.open(source) as photo:
            check(photo.format=='JPEG' and photo.size==(int(row['width']), int(row['height']))==(1920,1080)
                  and source.stat().st_size==int(row['raw_bytes']) and digest==row['raw_sha256'],
                  "Original inspection view "+name)
            photo.verify()
        digest_set.add(digest)
        raw_bytes_map[name]=raw_data
    check(len(digest_set)==len(raw_frames)==8 and
          {r['file'] for r in raw_frames}=={x.name for x in sources.glob("*.jpg")},
          "Training and test photographs match the raw ledger projection")
    for stem in ("fig1_scene", "fig2_contract", "graphical_abstract"):
        pdf_bytes = (figures / (stem + ".pdf")).read_bytes()
        expected = {r["file"] for r in raw_frames if stem == "fig2_contract" or r["file"].endswith("-004.jpg")}
        embedded = {name for name, blob in raw_bytes_map.items() if blob in pdf_bytes}
        check(embedded == expected, f"Source photographs embedded without resampling: {stem}")
    sens_dir = SUPP / "sensitivity"
    for sname in ("check_scope.py", "decision_times.py", "recheck_text.py",
                  "replan.py", "replay_nonlinear.py", "verify_choices.py"):
        sp = sens_dir / sname
        check(sp.is_file(), f"Sensitivity script present: {sname}")
        if sp.is_file():
            scode = sp.read_text()
            compile(scode, sname, "exec")
            check(re.search(r"/(?:Users|home)/|des-wzx|author_check/", scode, flags=re.I) is None,
                  f"Sensitivity script portable & sanitized: {sname}")

    # 7. Replay the case with the audit and ranking engines. Reconstruct both
    #    entire frontiers separately from the expanded prediction panel.
    receipt = json.loads(subprocess.check_output(
        [sys.executable, "-B", str(ROOT / "scripts/replay_case.py")], text=True))
    check(receipt["status"] == "PASS" and receipt["kappa"] == 3 and
          receipt["minimum_unit_locks"] == 113 and receipt["queries_scored"] == 383,
          "Exact BA comparison, lock plan, minimax query and simulated feedback")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(figures))
    from case_frontier import frontiers, replan
    revised = replan(RES)
    check(revised == json.loads((figures / "case_replan.json").read_text()) and
          revised["minimum_clean_locks"] == 123 and len(revised["additional_proposals"]) == 11,
          "Replanned list reuses 112 proposals and extends them to the minimum of 123")
    budget_rows = frontiers(RES)
    with (figures / "case_frontier.csv").open(newline="") as source:
        header, *actual = csv.reader(source)
    check(header == ["budget", "min_BA_gap_at_most_deletions", "max_floor_exact_clean_locks",
                     "negative_class_locks", "positive_class_locks"] and
          len(actual) == 384 and actual == [list(map(str, r)) for r in budget_rows],
          "Every rational deletion and verification bound at all 384 budgets")

    print("\n" + ("All repository checks passed." if not errors else f"FAILED {len(errors)} CHECKS!"))
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
