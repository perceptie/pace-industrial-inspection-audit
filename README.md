# Certifying model rankings in industrial inspection with uncertain asset identity

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920)

State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University

**Can two photographs be assigned to different splits if nobody can verify whether they show the same installation?** The answer affects what an engineer can conclude from a leaderboard. PACE audits claims about the release, computes rankings over admissible test sets, and selects the records worth checking next.

![Two visually similar tunnel records and the consequences of uncertain identity for model choice](supplementary/Graphical_Abstract.png)

## Reproduce the decision

Start in the repository root with Python 3.12. The checks below work offline after NumPy and Pillow are installed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy Pillow
python scripts/verify_repository.py --check-sha256
python scripts/replay_case.py
```

The replay compares a multiview attention model with a frozen ResNet-18 probe. Five pairs of fitted predictions give the attention model a balanced accuracy lead of 0.354 percentage points on 810 InspecSafe-V1 test units. The screen admits exclusions among 383 units. The other units stay fixed.

| Question | Reproducible answer |
| --- | --- |
| How many exclusions can reverse this lead? | Three. Even the most adverse two leave a positive margin. |
| How many records must be verified eligible to guarantee this lead? | At least 113, selected jointly. The archived minimum-size plan and the plan maximizing the residual margin use different class allocations. |
| What if the first proposed record matches a training asset? | Simulating that answer for unit 002314 refutes separation and leaves the ranking unresolved. The old plan no longer guarantees a lead. |
| Can the rest of the list be used? | Yes. Retain the 112 proposals and add eleven. All 123 would need favourable answers. The best possible 122-record plan still permits a reversal. |

The [replay](scripts/replay_case.py) checks the original witness, all 383 candidate queries, the deterministic audit and its incremental update. The [frontier calculation](supplementary/figures/case_frontier.py) uses the expanded panel to regenerate [all 384 budgets](supplementary/figures/case_frontier.csv) and the [replacement list](supplementary/figures/case_replan.json). This last calculation extends the [archived trace](results/suite_cde_calculus/demo_trace_output.json). It leaves the trace unchanged. The site match is simulated. The images alone cannot establish a physical match.

## Follow the evidence

| Decision | Programs | Evidence |
| --- | --- | --- |
| What can the release establish? | [Three-valued audit engine](src/provenance_engine/) | [Claim outcomes, 15 RDF graphs, SHACL constraints, 195 SQL replay bundles and timing data](results/suite_a_engine/) |
| What changes when we score frames, pool views or change training exposure? | [Vision experiments](src/vision_forensics/) | [Prediction panels, screening results, interaction estimates and rank changes](results/suite_b_vision/) |
| Which original comparisons survive deletion? | [Ranking and planning methods](src/active_calculus/) | [Expanded comparisons and order summaries](results/suite_cde_calculus/expanded_modern_kappa_landscape.json) |
| Which inspections can be shared? | [Exact and greedy solution records](results/suite_cde_calculus/D/) | [Conditional plans for the 15-configuration panel](results/suite_cde_calculus/D/modern_margin_repair.json) |
| When can an inspector stop? | [Observation and patrol records](results/suite_cde_calculus/E/) | [Seven schedules in 20 matched worlds at each failure rate for equal platform cost factors](results/suite_cde_calculus/E/robot_pareto_rho_1.0.json) |

The expanded ranking panel contains 15 configurations. The active and patrol experiments use the original nine. The first joint milestone resolves 92 of 102 questions. It can precede the first certificate for a particular pair by hundreds of observations. The simulation reports early decisions and paired cost savings separately.

## Rebuild tables and artwork

The [technical appendix](supplementary/Online_Technical_Appendix.pdf) includes proof details, experimental protocols and Tables S1–S11. A working copy can regenerate the data products with the following commands. The verification command above uses a temporary directory and leaves the tracked outputs intact.

```sh
python -m pip install matplotlib
python scripts/generate_appendix_tables.py
python supplementary/figures/case_frontier.py
python supplementary/figures/plot.py
```

Use a recent TeX Live distribution to compile [appendix.tex](supplementary/appendix.tex) inside `supplementary/` with `latexmk -pdf appendix.tex`. Rendering depends on the installed fonts and tool versions. For byte comparisons use the checksum manifest on an unmodified checkout.

The editable PowerPoint sources are [Figure 1](supplementary/fig1_scene.pptx), [Figure 2](supplementary/fig2_contract.pptx), [Figure 8](supplementary/fig8_feedback.pptx) and the [graphical abstract](supplementary/Graphical_Abstract.pptx). Each file is a single slide. The [artwork directory](supplementary/figures/) includes their PDF exports, eight statistical figures and the Blender illustration. To rebuild the illustration with Blender 5.2, run `blender -b --factory-startup --python-exit-code 1 -P supplementary/figures/blender_tunnel_scene.py`. The optional Node source `diagrams.mjs` requires access to the separate `@oai/artifact-tool` runtime. The supplied slides can be edited directly in PowerPoint.

## Scope and attribution

The verifier checks archived files, selected numerical claims, exact case calculations, table regeneration and artwork structure. It does not repeat the 949 training and evaluation runs, solve every archived optimization problem or execute all patrols. The research source trees retain experiment-specific input and build requirements. The public audit example uses the current audit schema. A historical evaluator for earlier sealed bundles is outside this release.

[Input manifest](INPUT_MANIFEST.md) documents dataset revisions, checkpoints and the visual sources. Full images and weights must be obtained separately. The [MIT license](LICENSE) applies to original code. Dataset terms apply to the underlying data and the resized InspecSafe-V1 examples by Liu et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

When citing this software, include the commit identifier so readers can recover the same snapshots and verification plans.
