#!/usr/bin/env python3
"""
Programmatically generate Online Technical Appendix Tables S1-S11 directly from
the verified experimental suite JSON/CSV/TSV files (zero hard-coded rows).
Portable: pass --results <dir> or set PACE_AEI_RESULTS env var.
"""
import argparse
import collections
import csv
import json
import os
import pathlib


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def _default_results() -> pathlib.Path:
    if os.environ.get("PACE_AEI_RESULTS"):
        return pathlib.Path(os.environ["PACE_AEI_RESULTS"]).resolve()
    for cand in [
        SCRIPT_DIR / ".." / "results",
        SCRIPT_DIR / ".." / ".." / "results",
        SCRIPT_DIR / ".." / ".." / "release" / "pace-industrial-inspection-audit" / "results",
    ]:
        if cand.is_dir():
            return cand.resolve()
    return (SCRIPT_DIR / ".." / "results").resolve()


DEFAULT_RES = _default_results()
DEFAULT_OUT = (SCRIPT_DIR / ".." / "supplementary" / "appendix_tables.tex").resolve()


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def build_tables(RES: pathlib.Path) -> str:
    parts = []

    # ------------------------------------------------------------------
    # Table S1: Programmatically aggregated from exp1_ecosystem_audit.json & exp3_ablations_160.json
    # ------------------------------------------------------------------
    e1 = json.loads((RES / "suite_a_engine/exp1/exp1_ecosystem_audit.json").read_text())
    e3 = json.loads((RES / "suite_a_engine/exp1/exp3_ablations_160.json").read_text())
    eco_agg = collections.defaultdict(lambda: [0, 0, 0, 0])
    eco_overall = {}
    for row in e1["systems"]:
        s = row["system"]
        vals = [int(row["correct"]), int(row["false_allow"]), int(row["false_block"]), int(row["epistemic_state_errors"])]
        if row["release"] == "OVERALL":
            eco_overall[s] = vals
            continue
        for k in range(4):
            eco_agg[s][k] += vals[k]
    for s, vals in eco_overall.items():
        assert eco_agg[s] == vals, f"S1 ecosystem sum mismatch for {s}: {eco_agg[s]} != {vals}"
    assert eco_agg["PACE"][0] == 164 and eco_agg["Flat"][0] == 60, f"Unexpected S1 counts: {dict(eco_agg)}"
    ctrl_map = {row["system"]: int(row["correct"]) for row in e3["summary"]}
    abls = [
        (row["system"].replace("without_", ""), int(row["correct"]), int(row["n"]) - int(row["correct"]))
        for row in e3["summary"]
        if row["system"].startswith("without_")
    ]
    assert len(abls) == 7, f"Expected 7 controlled ablations, got {len(abls)}"
    abls.sort(key=lambda x: (-x[2], x[0]))
    sys_order = ["Flat", "Tabular-Deequ", "SHACL-2V", "PACE"]
    s1_lines = []
    for idx in range(max(len(sys_order), len(abls))):
        if idx < len(sys_order):
            sn = sys_order[idx]
            c, fa, fb, de = eco_agg[sn]
            cc = ctrl_map[sn]
            if sn == "PACE":
                lhs = f"\\textbf{{PACE}} & $\\mathbf{{{c}}}$ & $\\mathbf{{{fa}}}$ & $\\mathbf{{{fb}}}$ & $\\mathbf{{{de}}}$ & $\\mathbf{{{cc}}}$"
            else:
                lhs = f"{tex_esc(sn)} & ${c}$ & ${fa}$ & ${fb}$ & ${de}$ & ${cc}$"
        else:
            lhs = "& & & & &"
        if idx < len(abls):
            an, ac, ae = abls[idx]
            rhs = f"\\texttt{{{tex_esc(an)}}} & ${ac}$ & ${ae}$"
        else:
            rhs = "& &"
        s1_lines.append(f"{lhs} & {rhs} \\\\")
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Ecosystem baseline comparison ($164$ claims) and $7$-mechanism controlled ablations ($160$ cases $\\times 7 = 1{,}120$ runs), aggregated directly from \\texttt{exp1\\_ecosystem\\_audit.json} and \\texttt{exp3\\_ablations\\_160.json}.}\n"
        "\\label{tab:s1-ablation}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lrrrrr@{\\hspace{14pt}}lrr@{}}\n\\toprule\n"
        "System & Eco./164 & False App. & False Blk. & Decid.\\ Err. & Ctrl./160 & Ablated mechanism & Correct/160 & Errors/160 \\\\\n\\midrule\n"
        + "\n".join(s1_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S2: Programmatically extracted from four_backend_field_audit.json & W4 native logs
    # ------------------------------------------------------------------
    fa = json.loads((RES / "suite_a_engine/exp1/four_backend_field_audit.json").read_text())
    w4d = json.loads((RES / "suite_a_engine/exp1/W4-diamond_native.json").read_text())
    w4c = json.loads((RES / "suite_a_engine/exp1/W4-cycle_native.json").read_text())
    w4d_s = float(w4d["elapsed_s"])
    w4c_s = float(w4c["elapsed_s"])
    s2_lines = []
    for rec in fa["records"]:
        if not rec["cpp_support"]:
            ref_v, cpp_v = rec["cpp_differences"]["support"]
            s2_lines.append(
                f"\\texttt{{{tex_esc(rec['bundle'])}}} & \\texttt{{{tex_esc(rec['claim'])}}} & "
                f"\\texttt{{{tex_esc(ref_v)}}} & \\texttt{{{tex_esc(cpp_v)}}} \\\\"
            )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Itemized {len(s2_lines)} adversarial bundle divergences between reference six-field backends (Python/SQLite/Delta, ${fa['matched']['python_sql_delta_six']}/{fa['total']}$ exact parity) and the archived legacy three-field \\texttt{{pace\\_cpp}} CLI (${fa['matched']['cpp_support']}/{fa['total']}$ support parity, ${fa['matched']['cpp_six']}/{fa['total']}$ strict six-field parity). Both $25$-layer lineage stress tests completed cleanly (\\texttt{{W4-diamond}}: ${w4d_s:.2f}\\text{{ s}}$; \\texttt{{W4-cycle}}: ${w4c_s:.2f}\\text{{ s}}$).}}\n"
        "\\label{tab:s2-cpp-audit}\n\\scriptsize\n"
        "\\begin{tabular}{@{}llll@{}}\n\\toprule\n"
        "Adversarial bundle & Claim ID & Reference (Py/SQL/Delta) & Archived \\texttt{pace\\_cpp} CLI \\\\\n\\midrule\n"
        + "\n".join(s2_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S3: Suite A1 Scaling & IVM Timings
    # ------------------------------------------------------------------
    a1_rows = list(csv.DictReader((RES / "suite_a_engine/a1/cell_statistics.csv").open()))
    cold, ivm = {}, {}
    for r in a1_rows:
        n, b, m, mut = int(r["N"]), r["backend"], r["mode"], r["mutation"]
        med, rss = float(r["seconds_median"]), float(r["peak_rss_MiB_median"])
        if m == "cold_full":
            cold[(n, b)] = (med, rss)
        elif mut == "crosswalk" and m in ("rebuild", "ivm"):
            ivm[(n, b, m)] = med * 1000.0
    s3_lines = []
    for n in [1000, 10000, 50000, 100000, 500000, 1000000]:
        py_c, sq_c, cp_c = cold[(n, "python")], cold[(n, "sql")], cold[(n, "cpp")]
        py_sp = ivm[(n, "python", "rebuild")] / ivm[(n, "python", "ivm")]
        sq_sp = ivm[(n, "sql", "rebuild")] / ivm[(n, "sql", "ivm")]
        cp_sp = ivm[(n, "cpp", "rebuild")] / ivm[(n, "cpp", "ivm")]
        s3_lines.append(
            f"${n:,}$ & ${py_c[0]:.4f}$ / ${py_c[1]:.1f}$ & ${sq_c[0]:.4f}$ / ${sq_c[1]:.1f}$ & ${cp_c[0]:.4f}$ / ${cp_c[1]:.1f}$ & "
            f"${ivm[(n,'cpp','ivm')]:.3f}$ (${cp_sp:.1f}\\times$) & ${py_sp:.1f}\\times$ / ${sq_sp:.1f}\\times$ \\\\"
        )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Synthetic million-unit scaling cold-start full audit latency (median s / peak RSS MiB) and resident $0.1\\%$ crosswalk IVM latency (C++20 ms and speedup ratios relative to resident full rebuild; $882$ runs, $126/126$ exact rational parity).}\n"
        "\\label{tab:s3-a1}\n\\scriptsize\n"
        "\\begin{tabular}{@{}rrrrrr@{}}\n\\toprule\n"
        "Units $N$ & Python (s/MiB) & SQLite (s/MiB) & C++20 (s/MiB) & C++20 IVM ms (speedup) & Py / SQLite IVM \\\\\n\\midrule\n"
        + "\n".join(s3_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S4: Complete 16-Model Official InspecSafe U vs F Scores
    # ------------------------------------------------------------------
    bd = json.loads((RES / "suite_b_vision/forensics/exp_b_multimetric_distortion.json").read_text())
    means = bd["five_seed_means"]["official"]
    s4_rows = []
    for mname, d in sorted(means.items(), key=lambda kv: kv[1]["unit_mean"]["BA"], reverse=True):
        u, f = d["unit_mean"], d["equal_frame"]
        s4_rows.append(
            f"\\texttt{{{tex_esc(mname)}}} & ${u['BA']:.4f}$ / ${f['BA']:.4f}$ & "
            f"${u['AUROC']:.4f}$ / ${f['AUROC']:.4f}$ & ${u['F1']:.4f}$ / ${f['F1']:.4f}$ & "
            f"${u['Brier']:.4f}$ / ${f['Brier']:.4f}$ \\\\"
        )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Five-seed official \\texttt{InspecSafe-V1} test means ($810$ units / $1{,}250$ views) under unit scoring ($U$) and equal-frame scoring ($F$) across all $16$ configurations (sorted by unit BA).}\n"
        "\\label{tab:s4-scores}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Configuration & BA ($U$ / $F$) & AUROC ($U$ / $F$) & F1 ($U$ / $F$) & Brier ($U$ / $F$) \\\\\n\\midrule\n"
        + "\n".join(s4_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S5: Programmatically computed 16-row Radon-Nikodym Identity Residuals
    # ------------------------------------------------------------------
    canon_models = set(bd["five_seed_means"]["loso_pooled"].keys())
    s5_lines = []
    for fam_label, raw_dict, keys_ord in [
        ("RN density", bd["per_metric_density_residuals"], ["BA", "AUROC", "AP", "F1", "Precision", "Brier", "ECE10", "ECE15"]),
        ("Cov./Ratio", bd["covariance_identity_residuals"], ["Brier", "TP", "FP", "FN", "Precision", "Precision_crossmultiplied", "F1", "F1_crossmultiplied"]),
    ]:
        for met in keys_ord:
            c_vals, e_vals = [], []
            e_undef = 0
            for cell_key, mdict in raw_dict.items():
                proto, mod, _seed = cell_key.split("|")
                if proto == "loso_pooled":
                    continue  # exclude 50 derived pooled summaries -> exact 330 nonpooled expanded / 300 canonical
                v = mdict.get(met)
                if v is None:
                    e_undef += 1
                else:
                    e_vals.append(abs(float(v)))
                    if mod in canon_models:
                        c_vals.append(abs(float(v)))
            s5_lines.append(
                f"{fam_label} & \\texttt{{{tex_esc(met)}}} & ${len(e_vals)}$ & ${e_undef}$ & "
                f"\\texttt{{{max(c_vals):.3e}}} & \\texttt{{{max(e_vals):.3e}}} \\\\"
            )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Programmatically verified Theorem~3 Radon--Nikodym density and covariance/ratio residuals across all $300$ canonical and $330$ expanded nonpooled model--protocol cells (excluding $50$ derived \\texttt{loso\\_pooled} summaries; all $380$ cells have maximum residual $3.886\\times 10^{-15}$). Quotient and cross-multiplied Precision/F1 identities are reported separately.}\n"
        "\\label{tab:s5-rn}\n\\scriptsize\n"
        "\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\n"
        "Identity family & Metric / algebraic term & Defined & Undef. & Max res.\\ (300) & Max res.\\ (330) \\\\\n\\midrule\n"
        + "\n".join(s5_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S6: Multi-Dataset Visual Forensics Strata
    # ------------------------------------------------------------------
    sf = json.loads((RES / "suite_b_vision/scenario_asset_forensics.json").read_text())
    s6_lines = []
    for ds_name, ds_label in [("inspec", "InspecSafe"), ("MPDD", "MPDD"), ("AeBAD", "AeBAD")]:
        for st_name, st in sf["datasets"][ds_name]["strata"].items():
            if st_name.startswith("scene_platform/"):
                continue
            tc = st["counts"]["test"]
            if tc["units"] == 0:
                continue
            ov, fams = st["overlap"], st["families"]
            cnn, mod = fams["canonical_CNN_FT"]["accuracy"], fams["modern_FT"]["accuracy"]
            pu = f"{tc['anomaly_prevalence_U']:.3f}" if tc["anomaly_prevalence_U"] is not None else "---"
            pf = f"{tc['anomaly_prevalence_F']:.3f}" if tc["anomaly_prevalence_F"] is not None else "---"
            s6_lines.append(
                f"{ds_label} & \\texttt{{{tex_esc(st_name)}}} & ${tc['units']}/{tc['views']}$ & ${pu}/{pf}$ & "
                f"${ov['S1']['near_units']}/{ov['S2']['near_units']}/{ov['S3']['near_units']}$ & ${cnn:.4f}$ & ${mod:.4f}$ \\\\"
            )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Stratified near-duplicate concentration and fine-tuned test accuracy across \\texttt{InspecSafe-V1} scenes and platforms, \\texttt{MPDD} metal-part classes, and \\texttt{AeBAD} domain-shift regimes.}\n"
        "\\label{tab:s6-strata}\n\\scriptsize\n"
        "\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n"
        "Dataset & Stratum & Units / Views & Prev.\\ ($U$/$F$) & $S_1/S_2/S_3$ near & CNN-FT acc. & Modern-FT acc. \\\\\n\\midrule\n"
        + "\n".join(s6_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S7 & S8: Exact Causal Retraining DiD (Groups & All 15 Models)
    # ------------------------------------------------------------------
    did_rows = list(csv.DictReader((RES / "suite_b_vision/tables/did_exact.tsv").open(), delimiter="\t"))
    by_rec = {}
    for r in did_rows:
        by_rec.setdefault((r["type"], r["regime"], r["name"]), {})[r["metric"]] = (
            float(r["estimate"]), float(r["ci95_low"]), float(r["ci95_high"]), int(r["agreeing_seeds"])
        )

    def fmt_did(d, met):
        est, lo, hi, ag = d[met]
        return f"${est:+.4f}$ $[{lo:+.4f},{hi:+.4f}]$ ({ag}/5)"

    grp_lines = []
    target_names = ["FT5", "LP2", "MIL", "ModernFT3", "ModernLP3", "FT8", "LP5", "FT5-LP2", "ModernFT3-ModernLP3", "FT8-LP5"]
    for sc in ["S1", "S2", "S3"]:
        for nm in target_names:
            for (tp, s, n), d in by_rec.items():
                if s == sc and n == nm:
                    grp_lines.append(
                        f"{sc} & \\texttt{{{tex_esc(nm)}}} & {fmt_did(d,'BA')} & {fmt_did(d,'F1')} & {fmt_did(d,'Brier')} \\\\"
                    )
                    break
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Fixed-test causal near-duplicate retraining: group-level and paired-contrast Difference-in-Differences (DiD, $95\\%$ paired stratified unit-bootstrap CI, and agreeing seeds out of $5$) across $S_1$, $S_2$, and $S_3$.}\n"
        "\\label{tab:s7-did-group}\n\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
        "Scope & Group / Contrast & BA DiD [95\\% CI] (seeds) & F1 DiD [95\\% CI] (seeds) & Brier DiD [95\\% CI] (seeds) \\\\\n\\midrule\n"
        + "\n".join(grp_lines)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )

    mod_lines = []
    for sc in ["S2", "S3"]:
        for (tp, s, nm), d in sorted(by_rec.items()):
            if s == sc and tp == "configuration":
                mod_lines.append(
                    f"{sc} & \\texttt{{{tex_esc(nm)}}} & {fmt_did(d,'BA')} & {fmt_did(d,'AUROC')} & {fmt_did(d,'F1')} \\\\"
                )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Per-configuration $S_2$ and $S_3$ causal retraining DiD across all $15$ RGB models (including \\texttt{Unsup-Mahalanobis-R50}) on the fixed $810$-unit \\texttt{InspecSafe-V1} test set.}\n"
        "\\label{tab:s8-did-model}\n\\scriptsize\\setlength{\\tabcolsep}{3.2pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
        "Scope & Model configuration & BA DiD [95\\% CI] & AUROC DiD [95\\% CI] & F1 DiD [95\\% CI] \\\\\n\\midrule\n"
        + "\n".join(mod_lines)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S9: Complete 48-Row Expanded Partial-Order & Top-k Breakdown
    # ------------------------------------------------------------------
    kl = json.loads((RES / "suite_cde_calculus/expanded_modern_kappa_landscape.json").read_text())

    def fmt_k(v):
        return r"$\infty$" if v is None else f"${int(v)}$"

    s9_lines = []
    for o in kl["orders"]:
        s9_lines.append(
            f"\\texttt{{{o['dataset']}}} & {o['scope']} & {o['metric']} & ${o['pairs']}$ & "
            f"${o['weak_dominance_edges']}$ & ${len(o['hasse_covers'])}$ & "
            f"{fmt_k(o['top_breakdown']['1']['kappa'])} & {fmt_k(o['top_breakdown']['3']['kappa'])} \\\\"
        )
    parts.append(
        "\\clearpage\n"
        "\\begin{longtable}{@{}lllrrrrr@{}}\n"
        "\\caption{Complete expanded partial-order (non-reversible/weak dominance edges; BA and Brier counts equal strict dominance) and Top-1 / Top-3 minimum breakdown budget ($\\kappa^*$) summary across all $48$ dataset--scope--metric combinations ($3{,}120$ expanded deletion evaluations closed).}\\label{tab:s9-kappa}\\\\\n"
        "\\toprule\nDataset & Scope & Metric & Pairs & Weak dom. & Hasse & Top-1 $\\kappa^*$ & Top-3 $\\kappa^*$ \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nDataset & Scope & Metric & Pairs & Weak dom. & Hasse & Top-1 $\\kappa^*$ & Top-3 $\\kappa^*$ \\\\\n\\midrule\n\\endhead\n"
        "\\bottomrule\n\\endfoot\n"
        + "\n".join(s9_lines)
        + "\n\\end{longtable}\n\\clearpage\n"
    )

    # ------------------------------------------------------------------
    # Table S10: Complete 24/24 Real MILP + 50/50 Synthetic Optimality
    # ------------------------------------------------------------------
    d_rep = json.loads((RES / "suite_cde_calculus/D/part_b_margin_repair.json").read_text())
    s10_lines = []
    for c in d_rep["cases"]:
        cm, ev, bnd = c["cost_model"], c["eps"], c["bundle"]
        if bnd not in ("Brier", "BA", "BA+Brier"):
            continue
        m_ex = c["methods"].get("Exact-Joint-MILP") or c["methods"].get("Exact-BA-MarginCover-MILP") or c["methods"].get("Exact-MarginCover-ILP")
        if not m_ex:
            continue
        inc = int(round(m_ex["solver"]["incumbent"]))
        bnd_v = int(round(m_ex["solver"]["bound"]))
        gap = m_ex["solver"]["gap"] * 100.0
        sec = m_ex["solver"]["runtime_ms"] / 1000.0
        gr = c["methods"]["PACE-MarginRepair-Greedy"]["verification"]["cost"] / inc
        u_obj = c["methods"].get("Uncoupled-Optimal-Union") or c["methods"].get("Uncoupled-Greedy-Union")
        un = u_obj["verification"]["cost"] / inc
        s10_lines.append(
            f"{cm} & ${ev:g}$ & {bnd} & ${inc}$ & ${bnd_v}$ & ${gap:.2f}\\%$ & ${sec:.2f}$ & ${gr:.4f}\\times$ & ${un:.4f}\\times$ \\\\"
        )
    syn_lines = []
    for s in d_rep["synthetic_summary"]:
        tr = s["exact_ms"]["mean"] / s["greedy_ms"]["mean"]
        syn_lines.append(
            f"$K={s['K']}, M={s['M']}$ & ${s['proven']}/{s['n']}$ & ${s['exact_ms']['mean']/1000:.3f}$ & "
            f"${s['greedy_ms']['mean']:.2f}$ & ${tr:.1f}\\times$ & "
            f"${s['greedy_proven_ratio_mean']:.4f}\\times$ (${s['greedy_proven_ratio_max']:.4f}\\times$) & "
            f"${s['union_proven_ratio_mean']:.4f}\\times$ (${s['union_proven_ratio_max']:.4f}\\times$) \\\\"
        )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Complete Stage~3 real-world MILP optimality proofs ($24/24$ at $0.00\\%$ reported gap in \\texttt{HiGHS~1.16.1}) and $50/50$ synthetic multi-row MILP scalability summary.}\n"
        "\\label{tab:s10-repair}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
        "Cost & $\\varepsilon$ & Bundle & OPT & Dual bd. & Gap & \\texttt{HiGHS} (s) & Greedy/OPT & Union/OPT \\\\\n\\midrule\n"
        + "\n".join(s10_lines)
        + "\n\\bottomrule\n\\end{tabular}\\\\[6pt]\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        "Synthetic design & Proven OPT & \\texttt{HiGHS} mean (s) & Greedy (ms) & Speedup & Greedy/OPT mean (max) & Union/OPT mean (max) \\\\\n\\midrule\n"
        + "\n".join(syn_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    # ------------------------------------------------------------------
    # Table S11: Complete 9-Regime Multi-Robot Sensitivity
    # ------------------------------------------------------------------
    s11_lines = []
    for rho_str in ["0.5", "1.0", "2.0"]:
        rp = json.loads((RES / f"suite_cde_calculus/E/robot_pareto_rho_{rho_str}.json").read_text())
        rel_idx = rp["relative"].index(0.2)
        for pf in [0.0, 0.15, 0.3]:
            cl = next(s for s in rp["summaries"] if s["policy"] == "PACE-VoI-ClosedLoop" and abs(s["retry"] - pf) < 1e-9 and abs(s["eps"] - 0.01) < 1e-9)
            cost = cl["total_cost"]["mean"]
            cl_rows = [r for r in rp["rows"] if r["policy"] == "PACE-VoI-ClosedLoop" and abs(r["retry"] - pf) < 1e-9]
            sav = sum((1.0 - r["cost"] / r["ref_openloop_cost"]) * 100.0 for r in cl_rows) / len(cl_rows)
            t1_20, t3_20 = cl["relative"][rel_idx][0]["mean"], cl["relative"][rel_idx][1]["mean"]
            ba_auc, sc_auc = cl["BA_auc_pct"]["mean"], cl["scene_auc_pct"]["mean"]
            s11_lines.append(
                f"${rho_str}$ & ${pf*100:.0f}\\%$ & ${cost:,.1f}$ & ${sav:.2f}\\%$ & "
                f"${t1_20:.0f}\\%$ & ${t3_20:.0f}\\%$ & ${ba_auc:.2f}\\%$ & ${sc_auc:.2f}\\%$ \\\\"
            )
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Complete nine-regime heterogeneous multi-robot closed-loop verification sensitivity at $\\varepsilon=0.01$ ($20$ paired worlds $\\times$ $7$ schedulers per cell; $1{,}260$ total missions; pooled across all $6$ tolerances: $851{,}748{,}503$ pair + $62{,}887{,}204$ rank checks, of which $\\varepsilon=0.01$ contributes $140{,}976{,}058$ + $5{,}953{,}323$; $0$ false certifications across all regimes).}\n"
        "\\label{tab:s11-robots}\n\\scriptsize\n"
        "\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\n"
        "Rail ratio $\\rho$ & Fail rate $p_{\\text{fail}}$ & CL Cost & Paired saving & 20\\% Top-1 & 20\\% Top-3 & BA AUC & Scene AUC \\\\\n\\midrule\n"
        + "\n".join(s11_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    return "\n".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=pathlib.Path, default=DEFAULT_RES)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    tex = build_tables(args.results)
    args.out.write_text(tex)
    print("Generated", args.out, f"({len(tex)} bytes)")
