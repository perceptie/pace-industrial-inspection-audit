"""Exact deletion and verification frontiers for the running BA comparison."""
from fractions import Fraction as F
from itertools import accumulate
from pathlib import Path
import csv
import json
import os
import numpy as np


def data_root():
    if 'PACE_AEI_RESULTS' in os.environ:
        return Path(os.environ['PACE_AEI_RESULTS'])
    parent = Path(__file__).resolve().parent
    for root in [parent.parents[1]/'results',
                 parent.parents[2]/'release'/'pace-industrial-inspection-audit'/'results']:
        if root.is_dir():
            return root
    raise FileNotFoundError('Set PACE_AEI_RESULTS to the repository results directory')


def frontiers(root):
    trace = json.loads((root/'suite_cde_calculus/demo_trace_output.json').read_text())
    panel = np.load(root/'suite_b_vision/panels/expanded/inspec.npz')
    y, s = panel['y'], panel[trace['scope']]
    models = list(panel['models'])
    pa, pb = (panel['p'][models.index(m)] for m in trace['pair'])
    if pa.shape != (5, 810) or s.sum() != 383:
        raise ValueError('Unexpected test cohort')
    diff = ((pa >= .5) == y).sum(0) - ((pb >= .5) == y).sum(0)
    tables = []
    for c in (0, 1):
        candidates = sorted(map(int, diff[(y == c) & s]), reverse=True)
        n = int((y == c).sum())
        d = int(diff[y == c].sum())
        prefix = list(accumulate(candidates, initial=0))
        delete = [F(d-v, 10*(n-k)) for k, v in enumerate(prefix)]
        # The best r locks are the r largest contributions. The adversary
        # then drops an initial segment of the remaining sorted list.
        lock = [min(F(d-prefix[j]+v, 10*(n-j+r)) for j in range(r, len(prefix)))
                for r, v in enumerate(prefix)]
        tables.append((delete, lock))
    curve = []
    best = None
    for budget in range(int(s.sum())+1):
        a, b = tables
        splits = [(i, budget-i) for i in range(len(a[0])) if 0 <= budget-i < len(b[0])]
        low = min(a[0][i]+b[0][j] for i, j in splits)
        best = low if best is None else min(best, low)
        floor, i, j = max((a[1][i]+b[1][j], i, j) for i, j in splits)
        curve.append((budget, best, floor, i, j))
    q, r = trace['quantify'], trace['repair']
    first = next(k for k, d, *_ in curve if d < 0)
    repair = next(k for k, _, v, *_ in curve if v >= F(r['threshold']))
    # Check the published minimum-cardinality witness separately. Its tie
    # break minimizes class-0 lock count, whereas our curve maximizes slack.
    fixed = np.isin(panel['units'], r['locked_ids'])
    witness = F()
    for c in (0, 1):
        optional = sorted(map(int, diff[(y == c) & s & ~fixed]), reverse=True)
        d, n = int(diff[y == c].sum()), int((y == c).sum())
        witness += min(F(d-v, 10*(n-k)) for k,v in enumerate(accumulate(optional, initial=0)))
    if fixed.sum() != repair or (fixed & ~s).any() or witness > curve[repair][2]:
        raise ArithmeticError('Invalid lock witness')
    for actual, expected in [(first, q['kappa']), (repair, r['minimum_unit_locks']),
                             (curve[2][1], F(q['lower_at_2'])), (curve[3][1], F(q['gap_at_3'])),
                             (curve[-1][1], F(q['outer'][0])), (witness, F(r['certified_lower'])),
                             (curve[0][1], curve[-1][2])]:
        if actual != expected:
            raise ArithmeticError((actual, expected))
    return curve


def replan(root):
    """Repeat the exact optimization after the first simulated site match.

    The other proposed records remain unobserved. Compare a free redesign
    with a constrained redesign that reuses all those proposals.
    """
    trace = json.loads((root/'suite_cde_calculus/demo_trace_output.json').read_text())
    panel = np.load(root/'suite_b_vision/panels/expanded/inspec.npz')
    y, units = panel['y'], panel['units']
    scores = [panel['p'][list(panel['models']).index(m)] for m in trace['pair']]
    a, b = [((v >= .5) == y).sum(axis=0) for v in scores]
    d = a-b
    available = units != trace['act']['top_unit']
    candidates = available & panel[trace['scope']]
    previous = available & np.isin(units, trace['repair']['locked_ids'])
    if (available.sum(), candidates.sum(), previous.sum()) != (809, 382, 112) or (previous & ~candidates).any():
        raise ValueError("Unexpected scope after the site match")

    def solve(fixed):
        profiles, order = [], []
        for c in (0, 1):
            rows = available & (y == c)
            n, total = int(rows.sum()), int(d[rows].sum())
            ids = np.flatnonzero(rows & candidates & ~fixed)
            rank = sorted(ids, key=lambda i: (-int(d[i]), str(units[i])))
            pref = list(accumulate((int(d[i]) for i in rank), initial=0))
            profiles.append([min(F(total-pref[j]+pref[r], 10*(n-j+r))
                                 for j in range(r, len(pref))) for r in range(len(pref))])
            order.append(rank)
        floors = []
        for size in range(sum(map(len, order))+1):
            val, n0, n1 = max((v+profiles[1][size-i], i, size-i)
                              for i, v in enumerate(profiles[0]) if 0 <= size-i < len(profiles[1]))
            floors.append(val)
            if val > 0:
                return floors, order[0][:n0] + order[1][:n1]
        raise ArithmeticError("No strict verification plan")

    free, fresh = solve(np.zeros_like(previous))
    reused, additions = solve(previous)
    proposed = previous.copy()
    proposed[additions] = True
    # Directly evaluate this list without assuming that it is a prefix.
    check = F()
    for c in (0, 1):
        rows = available & (y == c)
        total, n = int(d[rows].sum()), int(rows.sum())
        terms = sorted(map(int, d[rows & candidates & ~proposed]), reverse=True)
        check += min(F(total-v, 10*(n-k)) for k, v in enumerate(accumulate(terms, initial=0)))
    if (free[-2:] != reused[-2:] or check != free[-1] or len(fresh) != int(proposed.sum())
            or reused[0] != F(trace['act']['revised_conditional_plan_lower'])
            or free[0] != F(trace['act']['outer'][0])):
        raise ArithmeticError("Replanning witness failed")
    neutral = candidates & ~previous & (y == 1) & (d == 0)
    def class_floor(fixed):
        rows = available & (y == 1)
        terms = sorted(map(int, d[rows & candidates & ~fixed]), reverse=True)
        return min(F(int(d[rows].sum())-v, 10*(int(rows.sum())-j))
                   for j, v in enumerate(accumulate(terms, initial=0)))
    if int(neutral.sum()) != 15 or int(neutral[additions].sum()) != 10:
        raise ArithmeticError("Unexpected anomalous candidates")
    return dict(excluded=trace['act']['top_unit'], neutral_anomalous_candidates=int(neutral.sum()),
                previous_anomalous_contribution=str(class_floor(previous)),
                revised_anomalous_contribution=str(class_floor(proposed)), remaining_test=int(available.sum()),
                remaining_candidates=int(candidates.sum()), reusable_proposals=int(previous.sum()),
                floor_at_one_fewer=str(free[-2]), minimum_clean_locks=len(fresh),
                normal_locks=int((proposed & (y==0)).sum()), anomalous_locks=int((proposed & (y==1)).sum()),
                guaranteed_gap_if_all_eligible=str(check),
                additional_proposals=[str(units[i]) for i in additions])


if __name__ == '__main__':
    curve = frontiers(data_root())
    plan = replan(data_root())
    Path(__file__).with_name('case_replan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print('Revised conditional plan:', plan['minimum_clean_locks'], 'proposed records')
    with Path(__file__).with_name('case_frontier.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['budget','min_BA_gap_at_most_deletions','max_floor_exact_clean_locks',
                         'negative_class_locks','positive_class_locks'])
        writer.writerows(curve)
    print('Verified', len(curve), 'budgets')
