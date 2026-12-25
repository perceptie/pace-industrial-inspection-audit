# Sensitivity and reselection analyses (Appendix S5)

These six programs reproduce the extended screening, alternative-shortlist, mixed-reply, operating-point, decision-time, and nonlinear ($F_1$ / AUROC) checks reported in Appendix S5. They read the repository's frozen results and solver sources without modifying any tracked file.

Use Python 3.12 (or Python 3.10+) with NumPy, keeping Python assertions enabled. Run from the repository root:

```sh
python -B supplementary/sensitivity/recheck_text.py
python -B supplementary/sensitivity/check_scope.py
python -B supplementary/sensitivity/verify_choices.py
python -B supplementary/sensitivity/replan.py
python -B supplementary/sensitivity/decision_times.py
python -B supplementary/sensitivity/replay_nonlinear.py
```

Pass `--repository PATH` to point at another clean checkout.

## Summary of checks

| Script | Scope |
| --- | --- |
| `recheck_text.py` | Input digests, RDF predicate counts, single-record exclusions, paired bootstrap, score calibration, observation milestones, and paired patrol contrasts |
| `check_scope.py` | One-by-one unflagged unit additions while holding the original two-unit and 349-unit lists fixed |
| `verify_choices.py` | Byte-match extensions (351 / 359 / 172), one unflagged exclusion (6 checks for leader), no-screen verification (753 checks for membership), single-seed rankings, and 15-configuration response to simulated masks |
| `replan.py` | Alternative 73-unit shortlist at 1 pp tolerance, single-match adaptive (82) and fixed (83) budgets, 300-reply worst-case upper bound (Proposition S2), 224-unit partial-reply replay, and 0.501 threshold perturbation |
| `decision_times.py` | Ordered check prefixes, entropy vs. prioritized-73 ordering, conservative vs. inclusive tolerance guard, and optional `--routes` replay over all 1,260 routes |
| `replay_nonlinear.py` | Archived $F_1$ and AUROC witnesses, plus optional C++20 / HiGHS proof replay (`--auroc --f1 all`) |

## Key reference results

| Quantity | Result |
| --- | --- |
| Strict leads certified by separate and shared bounds with the two specified units | 6 and 14 of 14 |
| Strict leads with the original membership list | 30 and 36 of 36 |
| Membership changes under a single isolated exclusion from outside $S_3$ | 56 of 427 |
| Extensions permitting defeat of the leader / loss of membership under original plans | 46 and 403 of 427 |
| Strict retention in 10,000 paired bootstrap draws (winner / membership) | 9,754 and 1,233 |
| Minimum confirmations for membership with the two extra byte matches open | 351 |
| Strict leader with at most one unflagged omission and all checks inside $S_3$ | 6 |
| Minimum favorable confirmations for any preselected triple within 1 pp | 73 |
| Minimum checks allowing one match among replies (fixed / adaptive) | 83 / 82 |
| Sufficient reliable replies for a revisable triple within 1 pp | 300 |
| Minimum confirmations for membership with no screening assumption ($S = T$) | 753 |
