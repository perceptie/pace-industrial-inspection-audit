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
from fractions import Fraction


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
DEFAULT_OUT = (SCRIPT_DIR / "sections" / "appendix_tables.tex" if (SCRIPT_DIR / "sections").is_dir()
               else SCRIPT_DIR.parent / "supplementary" / "appendix_tables.tex")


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
        if not (eco_agg[s] == vals):
            raise ValueError(f"S1 ecosystem sum mismatch for {s}: {eco_agg[s]} != {vals}")
    if not (eco_agg["PACE"][0] == 164 and eco_agg["Flat"][0] == 60):
        raise ValueError(f"Unexpected S1 counts: {dict(eco_agg)}")
    ctrl_map = {row["system"]: int(row["correct"]) for row in e3["summary"]}
    abls = [
        (row["system"].replace("without_", ""), int(row["correct"]), int(row["n"]) - int(row["correct"]))
        for row in e3["summary"]
        if row["system"].startswith("without_")
    ]
    if not (len(abls) == 7):
        raise ValueError(f"Expected 7 controlled ablations, got {len(abls)}")
    abls.sort(key=lambda x: (-x[2], x[0]))
    sys_order = ["Flat", "Tabular-Deequ", "SHACL-2V", "PACE"]
    s1_lines = []
    for idx in range(max(len(sys_order), len(abls))):
        if idx < len(sys_order):
            sn = sys_order[idx]
            c, fa, fb, de = eco_agg[sn]
            open_pass = sum(r["oracle"]=="NOT_EVALUABLE" and r["systems"][sn]=="SUPPORTED" for r in e1["claims"])
            fa -= open_pass
            if c + fa + fb + de != len(e1["claims"]):
                raise ValueError(f"Non-disjoint error counts for {sn}")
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
        "\\caption{Agreement with the release contracts and the effect of removing one mechanism at a time. Errors are disjoint. False passes and blocks concern decidable claims. Forced verdicts concern the 79 open claims, of which Flat, Tabular-Deequ and SHACL-2V pass 44, 25 and 18 respectively. The right side uses controlled cases.}\n"
        "\\label{tab:s1-ablation}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lrrrrr@{\\hspace{14pt}}lrr@{}}\n\\toprule\n"
        "System & Eco./164 & False pass & False block & Forced & Ctrl./160 & Ablated mechanism & Correct/160 & Errors/160 \\\\\n\\midrule\n"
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
        "\\caption{The ten adversarial disagreements in the legacy three-field interface. The current Python, SQLite and incremental paths agree on all six fields of 355 records.}\n"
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
        "\\caption{Cold full audit time in seconds and peak resident memory in MiB. The final columns compare resident updates affecting 0.1\\% of crosswalk entries with a resident rebuild. Seven repetitions per cell.}\n"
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
        "\\caption{Unit and frame scores on InspecSafe-V1, averaged over five seeds. Each entry gives $U$ followed by $F$. The metadata control is excluded from the RGB ranking.}\n"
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
        "\\caption{Numerical residuals for the change of scoring measure. The expanded panel covers $16\\times5$ official and $5\\times10\\times5$ held-out scene cells. The original 300 omit six additional official configurations. Metallurgy lacks anomalies. Maxima use defined entries only. The source file also reports pooled scores.}\n"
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
        "\\caption{Where visually close views occur. The unit counts use at least one qualifying view pair. The external training splits have only normal examples. At threshold 0.5 both fine-tuning groups there predict normal throughout, so their accuracies equal one minus prevalence.}\n"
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

    def interaction_lines(lines, name, entries, metrics):
        values = [entries[m] for m in metrics]
        lines.append(tex_esc(name) + " & " + " & ".join(
            f"${est:+.4f}$ ({ag}/5)" for est,lo,hi,ag in values) + r"\\")
        lines.append(" & " + " & ".join(
            f"$[{lo:+.4f},{hi:+.4f}]$" for est,lo,hi,ag in values) + r"\\[1pt]")

    grp_lines = []
    target_names = ["FT5", "LP2", "MIL", "ModernFT3", "ModernLP3", "FT8", "LP5", "FT5-LP2", "ModernFT3-ModernLP3", "FT8-LP5"]
    for sc in ["S1", "S2", "S3"]:
        grp_lines.append(r"\midrule\multicolumn{4}{@{}l}{\textbf{Scope $" + sc.replace("S","S_") + r"$}}\\[2pt]")
        for nm in target_names:
            matches = [d for (tp,s,n),d in by_rec.items() if s == sc and n == nm]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous group {sc} {nm}")
            interaction_lines(grp_lines, nm, matches[0], ["BA","F1","Brier"])
    parts.append(
        "\\clearpage\n\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Interactions for training groups and contrasts. Each upper line gives the estimate and number of seeds agreeing in sign. Each lower line gives the paired 95\\% pointwise interval. Brier is a loss. Modern groups comprise ConvNeXt, Swin and ViT.}\n"
        "\\label{tab:s7-did-group}\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{0.95}\n"
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lccc@{}}\n\\toprule\n"
        "Group or contrast & BA & F1 & Brier \\\\\n"
        + "\n".join(grp_lines)
        + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    )

    def compact_model(name):
        name, sampling = name.split(" / ")
        for long_name, stem in [("MV-AttnMIL-R50","MIL"), ("Unsup-Mahalanobis-R50","Mahalanobis"),
                                ("ResNet-","R"), ("Frozen-",""), ("MobileNetV3-Large","MobileNet"),
                                ("ConvNeXt-Tiny","ConvNeXt"), ("Swin-Tiny","Swin"), ("ViT-B16","ViT")]:
            name=name.replace(long_name,stem)
        return name.replace("-FT", " FT").replace("-LP"," LP") + (" (u)" if sampling=="unit-balanced" else "")

    mod_lines = []
    for sc in ["S2", "S3"]:
        mod_lines.append(r"\midrule\multicolumn{4}{@{}l}{\textbf{Scope $" + sc.replace("S","S_") + r"$}}\\[2pt]")
        for (tp, s, nm), d in sorted(by_rec.items()):
            if s != sc or tp != "configuration":
                continue
            interaction_lines(mod_lines, compact_model(nm), d, ["BA","AUROC","F1"])
    parts.append(
        "\\clearpage\n\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Interactions for all 15 configurations. The upper line gives the estimate and number of training seeds agreeing in sign. The lower line gives a paired 95\\% pointwise interval conditional on those fits. The suffix (u) denotes unit-balanced sampling. A negative interaction indicates a relative loss on flagged units.}\n"
        "\\label{tab:s8-did-model}\n\\footnotesize\\setlength{\\tabcolsep}{6pt}\\renewcommand{\\arraystretch}{0.96}\n"
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lccc@{}}\n\\toprule\n"
        "Model & BA & AUROC & F1 \\\\\n"
        + "\n".join(mod_lines)
        + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    )

    # Table S9: Complete 48-Row Expanded Partial-Order & Top-k Breakdown
    # ------------------------------------------------------------------
    kl = json.loads((RES / "suite_cde_calculus/expanded_modern_kappa_landscape.json").read_text())

    def fmt_k(v):
        return r"$\infty$" if v is None else f"${int(v)}$"

    ties = collections.Counter((r["dataset"],r["scope"],m) for r in kl["pairs"] for m,d in r["metrics"].items() if Fraction(d["nominal"])==0)
    s9_lines = []
    for o in kl["orders"]:
        s9_lines.append(
            f"\\texttt{{{o['dataset']}}} & {o['scope']} & {o['metric']} & ${o['pairs']}$ & "
            f"${ties[o['dataset'],o['scope'],o['metric']]}$ & ${o['weak_dominance_edges']}$ & ${len(o['hasse_covers'])}$ & "
            f"{fmt_k(o['top_breakdown']['1']['kappa'])} & {fmt_k(o['top_breakdown']['3']['kappa'])} \\\\"
        )
    parts.append(
        "\\clearpage\n"
        "\\begin{longtable}{@{}lllrrrrrr@{}}\n"
        "\\caption{Non-reversals and first defeats in the expanded panels. Ties are nominal. Safe counts initial leads that cannot reverse, allowing subsequent ties. A cover is an edge of the transitive reduction. Infinite budgets are scope-specific.}\\label{tab:s9-kappa}\\\\\n"
        "\\toprule\nDataset & Scope & Metric & Pairs & Ties & Safe & Hasse & Top-1 $\\kappa^*$ & Top-3 $\\kappa^*$ \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nDataset & Scope & Metric & Pairs & Ties & Safe & Hasse & Top-1 $\\kappa^*$ & Top-3 $\\kappa^*$ \\\\\n\\midrule\n\\endhead\n"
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
        "\\caption{Reported solver optima for 24 release-based instances and cost and time comparisons for 50 synthetic instances. The solver reported zero gap throughout these two groups.}\n"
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
    strategies = [
        ("PACE-OpenLoop-NoPrune","Fixed, unpruned"),
        ("PACE-Static-Prune","Fixed with pruning"),
        ("PACE-VoI-ClosedLoop","Adaptive, full"),
        ("PACE-ClosedLoop-NoRankVoI","Without ranking gain"),
        ("PACE-Adaptive-NoScenePrune","Without scene pruning"),
        ("Nearest-Neighbor-Patrol","Nearest neighbour"),
        ("Random-Feasible","Random feasible")]
    policies=[]
    for key, label in strategies:
        values=[]
        for rho_str in ["0.5","1.0","2.0"]:
            data=json.loads((RES/f"suite_cde_calculus/E/robot_pareto_rho_{rho_str}.json").read_text())
            for pf in [0.,.15,.30]:
                rows=[r for r in data["rows"] if r["policy"]==key and r["retry"]==pf]
                if len(rows)!=20 or len({r["seed"] for r in rows})!=20:
                    raise ValueError("Expected 20 distinct matched worlds")
                saving=sum(100*(1-r["cost"]/r["ref_openloop_cost"]) for r in rows)/len(rows)
                early=sum(r["epsilon"]["0.01"]["relative"][data["relative"].index(.2)][0] for r in rows)/len(rows)
                values.append((saving,early))
        def format_cell(x):
            return f"{0.0 if abs(x)<.005 else x:.2f}"
        policies.append(label + " & " + " & ".join(format_cell(v) for v,e in values)+ r"\\")
        policies.append(r"\quad Early leader & "+" & ".join(f"{e:.0f}" for v,e in values)+r"\\[2pt]")
    parts.append(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Simulated patrols at $\\varepsilon=0.01$. Each cell uses 20 matched worlds. Early attainment uses 20\\% of each unpruned patrol cost. Panel (a) integrates BA and scene progress up to the full reference cost. Panel (b) pairs mean savings with early leader rates, both in percent. Negative savings indicate higher cost.}\n"
        "\\label{tab:s11-robots}\n\\scriptsize\n"
        "\\textbf{(a) Adaptive patrol with ranking and scene feedback}\\\\[4pt]\n"
        "\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\n"
        "Rail ratio $\\rho$ & Failure & Total cost & Paired saving & Early top 1 & Early top 3 & BA AUC & Scene AUC \\\\\n\\midrule\n"
        + "\n".join(s11_lines)
        + "\n\\bottomrule\n\\end{tabular}\\\\[10pt]\n"
        "\\textbf{(b) All seven schedules}\\\\[4pt]\n"
        "\\setlength{\\tabcolsep}{3.2pt}\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr@{}}\\toprule\n"
        " & \\multicolumn{3}{c}{$\\rho=0.5$} & \\multicolumn{3}{c}{$\\rho=1$} & \\multicolumn{3}{c}{$\\rho=2$}\\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n"
        "Policy / failure rate" + " & 0\\% & 15\\% & 30\\%" * 3 + "\\\\\n\\midrule\n"
        + "\n".join(policies)
        + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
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
