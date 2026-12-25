# Certifying model selection for industrial inspection under uncertain asset identity

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920)

The State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University, Hangzhou 310027, China

Two inspection images may come from the same installation even when their identifiers differ. PACE links this uncertainty to the evidence needed for a particular model choice. This repository contains the [technical appendix](supplementary/Online_Technical_Appendix.pdf), final figures, recorded experiments, executable verification scripts, and the [Appendix S5 sensitivity analyses](supplementary/sensitivity/README.md).

![A train and test image and the exclusion and confirmation counts for balanced accuracy decisions](supplementary/Graphical_Abstract.png)

## Two budgets for one choice

The experiment compares 15 RGB configurations by mean balanced accuracy over five training seeds. On InspecSafe-V1 the broadest visual screen, S3, flags 383 of 810 test units. The other 427 stay in the test population. Removing a unit affects every model and seed. The **first defeat** is the fewest exclusions that let a rival win. The **minimum confirmation count** is the fewest selected records whose verified eligibility would secure every required strict comparison, allowing arbitrary exclusions among the remaining candidates.

| Decision on the original ranking | Required comparisons | First defeat | Minimum favorable confirmations |
| --- | ---: | ---: | ---: |
| Winner | 14 | 99 | 2 |
| Same three members, in any order | 36 | 1 | 349 |
| Same three members, in the same order | 39 | 1 | 357 |

Only one pair of confirmations protects the winner, test units 002314 and 002347. A confirmation must establish separation from the entire specified training inventory. The counts are conditional on favorable outcomes. The image pairs and matching rules supply no physical asset identities. Excluding all seven byte-matched test counterparts first changes the first two confirmation counts to 6 and 367 on 803 units. With no screening assumption ($S = T$), strict membership requires 753 favorable confirmations.

The [joint certificates](supplementary/figures/shortlist.json) contain complete record identifiers, class counts, bounds, and a worst margin for each comparison. A common class allocation alone gives a lower bound of 346 for membership. Three conflicting records raise it to 349. The recorded membership list extends to the ordered list with eight more records. Another minimum membership list requires nine. See [the proof](supplementary/sections/s3_plans.tex) and [the computation](supplementary/figures/shortlist.py).

Agreement matters even for units that do not distinguish the models. All 15 configurations classify the same 159 flagged normal units correctly on every seed. Any strict membership plan has to include at least 150 of them to preserve the class denominator. A strict ordered list requires at least 157. Removing nine of these normal records leaves a 0.00275 percentage point lead for rank 2 over rank 4. Removing ten produces a 0.00261 percentage point deficit. The [boundary calculations](supplementary/figures/boundary_checks.py) construct plans attaining both bounds and show why the illustrated test unit is exchangeable.

If each selected model may trail its designated rival by at most one percentage point, the winner requires no confirmations. Both original shortlist criteria then require 170 favorable confirmations, of which at least 11 must come from the unanimously correct group, whereas selecting an alternative shortlist (ranks 1, 3, and 4) cuts the minimum to 73 favorable confirmations (at the cost of lower anomaly recall and lower false alarm rate). Under the reported 170-unit plan, five boundary comparisons and one internal comparison can each reverse; at most three boundary comparisons can tie or reverse on a single test population, leaving at least two of the original three models in the top three. Allowing at most one adverse site match among the replies requires 83 checks in a fixed batch or 82 adaptively, and with reselection, 300 reliable replies to specified queries suffice at one percentage point regardless of outcomes (Appendix S5). See Table S14 for the exact floors.

## Reproduce the results

Run these commands from the repository root with Python 3.12. The verifier works offline once NumPy and Pillow are installed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy Pillow
python -B scripts/verify_repository.py --check-sha256
```

The verifier reads the frozen evidence and uses a temporary directory for the generated tables. These individual checks can also be run separately.

| Command | What it tests |
| --- | --- |
| `python -B scripts/check_screens.py` | Nine [view-pair screens](SCREENS.md) on 8,348 views. Reconstructs membership for both prediction panels and the targeted training removals. |
| `python -B scripts/check_selection.py` | Training and test inventories, 450 matched-removal receipts, 700 non-tied BA comparisons, nine selection problems and all 267 worst margins, byte sensitivity and simulated feedback |
| `python -B scripts/check_intervention.py` | Five metrics from the per-unit prediction arrays, 420 paired interaction estimates and intervals, 540 mean ranks and 344 strict reversals |
| `python -B scripts/check_profiles.py` | Exhaustive comparison with all feasible exclusions and confirmation lists on small generated panels, including unanchored classes |
| `python -B scripts/replay_case.py` | The site audit, all 383 candidate queries, the three-unit reversal and the original 113-record plan for MIL against the ResNet-18 probe |
| `python -B scripts/check_observations.py` | Scores at the simulated truth for first decisions on 5,220 active trajectories, time to two milestones, travel and service costs reconstructed from 1,260 recorded routes |
| `python -B supplementary/sensitivity/*.py` | [Appendix S5 checks](supplementary/sensitivity/README.md): unflagged-unit sensitivity, 73-unit alternative shortlist, 82/83 single-match budgets, 300-reply worst-case bound, 753 no-screen bound, threshold 0.501, and $F_1$/AUROC proof witnesses |

The [single-pair comparison](supplementary/figures/case_frontier.csv) has a 0.354 percentage point nominal lead. The [simulated reply](results/suite_cde_calculus/demo_trace_output.json) associates conveyor test unit 002314 with training unit 002486. It raises the winner's requirement from two to five and makes the original three-member guarantee impossible. MIL can still be protected against the probe by reusing 112 proposals and [adding eleven](supplementary/figures/case_replan.json). All 123 still need favorable answers. The separate byte-identical training record 002589 was withheld from fitting.

## Evidence map

| Analysis | Programs | Recorded evidence |
| --- | --- | --- |
| Release semantics and audit | [Provenance engine](src/provenance_engine/) | [Nine releases, 15 RDF graphs, shapes, 195 SQL replay bundles and timings](results/suite_a_engine/) |
| Scoring and training exposure | [Visual experiments](src/vision_forensics/) | [Predictions and screening](results/suite_b_vision/), [removal design and receipts](results/suite_b_vision/causal/) |
| Selection under common exclusions | [Linear scan](supplementary/figures/linear_budgets.py) and [binary-search check](supplementary/figures/paired_budgets.py) | [Per-pair fractions](supplementary/figures/paired_budgets.csv), [multi-metric thresholds](results/suite_cde_calculus/expanded_modern_kappa_landscape.json) |
| Plans with nonuniform prices | [Ranking and planning code](src/active_calculus/) | [Solver records](results/suite_cde_calculus/D/), [expanded feasible plans](results/suite_cde_calculus/D/modern_margin_repair.json) |
| Observation and dispatch | [Active audit and patrol algorithms](src/active_calculus/v2_calculus/active_voi_robots/) | [Worlds, histories and paired patrols](results/suite_cde_calculus/E/) |
| Alternative shortlists and mixed replies | [Appendix S5 programs](supplementary/sensitivity/) | Frozen predictions, [shortlist certificates](supplementary/figures/shortlist.json), and trajectory records |

The [training intervention check](INTERVENTION.md) reconstructs the pointwise bootstrap using the archived per-unit predictions. The rankings and uniform-cost selection plans use the expanded panel. The active and patrol experiments use the earlier nine RGB configurations. All reported site feedback and routes are simulated. The 990,353,687 recorded state comparisons count repeated checks on histories. The verification code checks their totals, evaluates first active decisions against the recreated worlds, and reconstructs route costs. The default check uses the stored actions. Optional [native replays](EXPERIMENTS.md#replay-the-original-policies-and-recorded-routes) execute the active policies, recompute decisions along the simulated routes, and rerun both platforms' scheduling policies from seeds. Neither check retrains the networks, measures the original hardware, or solves all optimization problems again. The [experiment sources](EXPERIMENTS.md) have additional data-layout and build requirements. The single-case audit uses the supplied implementation. An older evaluator for sealed bundles is outside this release.

## Rebuild the appendix and tables

The following commands regenerate the paired thresholds, joint plans, Tables S1–S14, and the 21-page [Online Technical Appendix](supplementary/Online_Technical_Appendix.pdf) directly from the frozen predictions with no network access.

```sh
python -B supplementary/figures/case_frontier.py
python -B supplementary/figures/paired_budgets.py
python -B supplementary/figures/shortlist.py
python -B scripts/generate_appendix_tables.py
(cd supplementary && latexmk -pdf appendix.tex)
```

The [figure directory](supplementary/figures/) contains all 14 final vector/composite publication PDFs (Figures 1–8, Figures S1–S5, and the graphical abstract) alongside the exact calculation scripts and the eight original tunnel photographs.

The [input manifest](INPUT_MANIFEST.md) identifies dataset releases, image projections, and pretrained weights. The full datasets and weights are obtained separately. The eight original tunnel photographs are from [InspecSafe-V1 by Liu et al.](https://doi.org/10.1038/s41597-026-07796-x) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MIT license](LICENSE) covers the original code. The [input manifest](INPUT_MANIFEST.md) also credits the Unified-IAD metadata projections and their CC BY-SA 4.0 terms. When citing the software, include the commit identifier.
