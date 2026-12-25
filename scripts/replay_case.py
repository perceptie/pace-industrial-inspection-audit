#!/usr/bin/env python3
"""Replay the InspecSafe S3 BA decision using the public PACE release.

Run python scripts/replay_case.py [--root PATH] with NumPy and Pillow installed.
Print a JSON receipt on success, exit nonzero on any discrepancy. No image,
model checkpoint, original training ledger or private directory is required.
The site observation is simulated. Conditional locks are never observations.
"""
import argparse
import gzip
import hashlib
import json
import sys
from bisect import bisect_left
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np


PAIR = ["MV-AttnMIL-R50 / bag", "ResNet-18-Frozen-LP / frame"]
TAU = Q(1, 10**9)

# Minimal projection of staging membership. These are the unique numeric ID
# suffixes in the Suite A train inventory minus the staged RGB train inventory
# (2,424 minus 2,341). The seven staged but fit-ineligible records stay in scope.
# Source: inspec_ledger.jsonl, SHA-256 recorded by exp_a_visual_forensics.json.
# The trace binds the resulting ordered audit rows before AND after the patch.
LEDGER_SHA = "acb0eae5ece8c553c453865fb5b70f3fe3411a61a6ae033388850ea0d0dce1b6"
UNSTAGED = {
    602, 610, 642, 658, 806, 842, 875, 881, 898, 959, 988, 997, 1008,
    1018, 1064, 1106, 1163, 1164, 1165, 1215, 1233, 1258, 1263, 1284,
    1293, 1301, 1309, 1313, 1321, 1338, 1374, 1394, 1430, 1442, 1479,
    1480, 1487, 1503, 1510, 1552, 1571, 1579, 1589, 1605, 1612, 1689,
    1701, 1734, 1736, 1764, 1793, 1799, 1801, 1808, 1811, 1815, 1833,
    1843, 1867, 1881, 1887, 1898, 1920, 1926, 1936, 1952, 1965, 1974,
    2026, 2031, 2048, 2091, 2105, 2115, 2116, 2120, 2123, 2163, 2172,
    2173, 2177, 2211, 2217,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(record, **computed):
    """Compare values and JSON types, including every ID in ordered witnesses."""
    for key, value in computed.items():
        expected = record[key]
        if json.dumps(expected, sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"{key}: computed {str(value)[:140]}, recorded {str(expected)[:140]}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_trace_digest(root, trace_path):
    # The trace also records a historical single-pair MILP log digest. That
    # log is not distributed. Bind the whole trace to the release manifest;
    # establish the minimum independently rather than trusting a solver receipt.
    manifest = (root / "SHA256SUMS.txt").read_text(encoding="utf-8")
    name = trace_path.relative_to(root).as_posix()
    hashes = [line.split("  ", 1)[0] for line in manifest.splitlines()
              if line.partition("  ")[2] == name]
    require(hashes == [sha(trace_path)], f"SHA256SUMS.txt does not authenticate {name}")


def engines(root):
    """Use the published audit-only branch and exact BA solver directly."""
    audit = root / "src/provenance_engine/engine_src"
    solver = root / "src/active_calculus/v2_calculus/minimax_kappa/solver_code"
    original_path = sys.path.copy()
    sys.path[:0] = [str(audit), str(solver)]
    try:
        import pace_core
        from delta import Delta
        from exact_tables import ba
    finally:
        sys.path[:] = original_path
    return pace_core, Delta, ba


class Comparison:
    """Integer correctness differences summed over the same five seeds."""

    def __init__(self, panel):
        with np.load(panel, allow_pickle=False) as z:
            self.units = z["units"].tolist()
            self.y, self.mask = z["y"], z["S3"]
            models = z["models"].tolist()
            p = z["p"][[models.index(m) for m in PAIR]]
        require(self.units == sorted(set(self.units)) and len(self.units) == 810,
                "Expected 810 distinct test IDs in canonical order")
        require(self.y.shape == self.mask.shape == (810,) and self.mask.dtype == bool
                and set(self.y.tolist()) == {0, 1}, "Invalid labels or scope")
        require(p.shape == (2, 5, 810) and np.all((p >= 0) & (p <= 1)), "Invalid panel")
        correct = ((p >= 0.5) == self.y).sum(axis=1)
        self.d = (correct[0] - correct[1]).tolist()
        self.s = set(np.flatnonzero(self.mask).tolist())
        require(len(self.s) == 383, "Unexpected S3 size")
        self.classes = [set(np.flatnonzero(self.y == c).tolist()) for c in (0, 1)]
        require(all(group - self.s for group in self.classes), "Empty fixed class")

    def names(self, indices):
        return [self.units[i] for i in indices]

    def gap(self, deleted):
        # BA averages two class means, each averaging five seed predictions.
        return sum(Q(sum(self.d[i] for i in g - deleted), 10 * len(g - deleted))
                   for g in self.classes)

    def class_bound(self, group, fixed, dropped, upper=False):
        # Start with mandatory records. For each optional retention count the
        # smallest (largest) scores attain the exact class minimum (maximum).
        must = (group - self.s) | (group & fixed)
        optional = (group & self.s) - fixed - dropped
        total = sum(self.d[i] for i in must)
        n = len(must)
        result = Q(total, 10 * n)
        for v in sorted((self.d[i] for i in optional), reverse=upper):
            total += v
            n += 1
            result = (max if upper else min)(result, Q(total, 10 * n))
        return result

    def bounds(self, fixed=frozenset(), dropped=frozenset()):
        require(not fixed & dropped and fixed | dropped <= self.s, "Invalid branch")
        return tuple(sum(self.class_bound(g, fixed, dropped, upper) for g in self.classes)
                     for upper in (False, True))

    def budget(self, k):
        # For each admissible pair of class quotas, delete the largest d first.
        orders = [sorted(g & self.s, key=lambda i: (-self.d[i], i)) for g in self.classes]
        trials = []
        for a, b in product(range(k + 1), repeat=2):
            if a + b <= k:
                ids = sorted(orders[0][:a] + orders[1][:b])
                trials.append((self.gap(set(ids)), ids))
        return min(trials)

    def minimum_plan(self):
        # Exchanging a locked low d for a larger unlocked d cannot lower the
        # worst retained mean. For each negative-class quota, binary-search the
        # least feasible positive-class quota. Ties use canonical panel order.
        orders = [sorted(g & self.s, key=lambda i: (-self.d[i], i)) for g in self.classes]
        values = [[self.class_bound(g, set(order[:k]), set()) for k in range(len(order) + 1)]
                  for g, order in zip(self.classes, orders)]
        require(all(v == sorted(v) for v in values), "Nonmonotone lock bounds")
        plans = []
        for i, lower in enumerate(values[0]):
            j = bisect_left(values[1], TAU - lower)
            if j < len(values[1]):
                plans.append((i + j, i, j))
        _, i, j = min(plans)
        return orders[0][:i] + orders[1][:j], values[0][i] + values[1][j]

    def query(self, locks, outer):
        width = outer[1] - outer[0]
        scores = {}
        for i in self.s:
            children = (self.bounds(fixed={i}), self.bounds(dropped={i}))
            require(all(outer[0] <= lo <= hi <= outer[1] for lo, hi in children),
                    "Query enlarged the admissible interval")
            scores[i] = 1 - max(hi - lo for lo, hi in children) / width
        best = max(scores.values())
        winners = sorted(i for i in scores if scores[i] == best)
        require(winners[0] == min(locks, key=lambda i: (-scores[i], i)),
                "Best planned query disagrees with the global tie-break")
        return winners[0], best, len(winners)


def site_replay(root, case, query, trace, core, Delta):
    """Rebuild the original scope from the public ledger and simulated answer."""
    path = root / "results/suite_a_engine/a2/datasets/InspecSafe-V1/snapshot.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = json.load(stream)["audit"]["rows"]
    train = [r for r in rows if r["split"] == "train"]
    test = {r["u"]: r for r in rows if r["split"] == "test"}
    require(len(rows) == 3234 and len(train) == 2424 and len(test) == 810,
            "Release inventory changed")
    require({u: test[u]["y"] for u in test} == dict(zip(case.units, case.y.tolist())),
            "Test labels or identifiers disagree with the release")
    indexed = {int(r["u"].rsplit("-", 1)[1]): r for r in train}
    require(len(indexed) == len(train) and UNSTAGED <= indexed.keys(), "Invalid train ID map")
    staged = [r for key, r in indexed.items() if key not in UNSTAGED]
    meta = root / "results/suite_b_vision/forensics/exp_a_visual_forensics.json"
    check(json.loads(meta.read_text(encoding="utf-8"))["datasets"]["inspec"],
          train_units=len(staged), ledger_sha256=LEDGER_SHA)
    selected = staged + [test[u] for u in case.names(case.s)]
    projected = [{k: r[k] for k in ("u", "split", "y", "scene")} for r in selected]
    audit = dict(complete=True, rows=sorted(projected, key=lambda r: r["u"]),
                 crosswalk={"physical_site": []})
    claims = [dict(id="S3-physical-site-separation", kind="split_separation", scope="physical_site"),
              dict(id="S3-test-site-mapping", kind="split_separation", scope="physical_site", target="test")]
    bundle = dict(audit=audit, digest=core.digest(audit), claims=claims)
    before = core.evaluate(bundle)["claims"]
    delta = Delta(bundle)
    require(before == delta.report()["claims"] and
            all(r["support"] == "NOT_EVALUABLE" for r in before), "Invalid open scope")
    check(trace["verify"], snapshot_sha256=bundle["digest"], suspects=len(case.s),
          unknown=before[0]["support"], canonical_witness=before[0]["canonical_witness"],
          s3_mapping_witness=before[1]["canonical_witness"])

    u = case.units[query]
    partner = min(r["u"] for r in staged if r["scene"] == test[u]["scene"] and r["y"] == test[u]["y"])
    patch = [["physical_site", unit, "demo-observed-physical-site"] for unit in (u, partner)]
    check(trace["act"], crosswalk_add=patch)
    delta.patch(crosswalk_add=patch)
    after = delta.report()["claims"]
    require(after == core.evaluate(delta.bundle)["claims"], "Incremental/full disagreement")
    require(after[0]["support"] == "UNSUPPORTED" and after[0]["canonical_witness"][0] == "split.disjoint",
            "No split conflict after simulated patch")
    check(trace["act"], after_snapshot_sha256=delta.bundle["digest"],
          after_verdict=after[0]["support"], witness=after[0]["canonical_witness"])
    sites = dict(delta.bundle["audit"]["crosswalk"]["physical_site"])
    train_sites = {sites[r["u"]] for r in staged if r["u"] in sites}
    dropped = {i for i in case.s if sites.get(case.units[i]) in train_sites}
    require(dropped == {query}, "Patch did not identify exactly the queried unit")
    return dropped, partner


def strings(bounds):
    return [str(x) for x in bounds]


def replay(root):
    core, Delta, ba = engines(root)
    c = root / "results/suite_cde_calculus"
    panel = root / "results/suite_b_vision/panels/canonical/inspec.npz"
    trace_path = c / "demo_trace_output.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    check(trace, dataset="InspecSafe", scope="S3", metric="BA", pair=PAIR)
    cross = trace["cross_stage_verification"]
    queries, replay_log = c / "canonical_queries.json", c / "E/trajectory_replay.json"
    for path in (panel, queries, replay_log):
        check(cross["input_sha256"], **{path.name: sha(path)})
    receipt = json.loads(replay_log.read_text(encoding="utf-8"))
    check(receipt, mismatches=0, count=len(receipt["hashes_in_spec_order"]))
    check(cross, field_response="simulated", replayed_active_trajectories=receipt["count"])
    case = Comparison(panel)
    bounds = case.bounds()
    d = np.array(case.d)
    budgets = [case.budget(k) for k in range(4)]
    for k, result in enumerate(budgets):
        require(ba(case.y, d, case.mask, k) == result, f"BA solver disagreement at B={k}")
    nominal, margin2 = budgets[0][0], budgets[2][0]
    margin3, witness = budgets[3]
    require(margin2 > 0 > margin3 and len(witness) == 3, "Unexpected breakdown")
    check(trace["quantify"], outer=strings(bounds), kappa=len(witness),
          lower_at_2=str(margin2), gap_at_3=str(margin3), deleted_at_3=case.names(witness))
    rows = json.loads(queries.read_text(encoding="utf-8"))["rows"]
    query_row, = [r for r in rows if r["dataset"] == "inspec" and r["scope"] == "S3"
                  and [r["a"], r["b"]] == PAIR]
    check(query_row["metrics"]["BA"], nominal=str(nominal), lower=str(bounds[0]),
          upper=str(bounds[1]), witness=witness, witness_gap=str(margin3),
          gap_before=str(margin2), kappa=3, first_loss_of_strict_order=3)

    locks, lower = case.minimum_plan()
    fixed = set(locks)
    require(len(fixed) == len(locks) == 113 and case.bounds(fixed)[0] == lower >= TAU,
            "Invalid minimum plan")
    check(trace["repair"], locked_ids=case.names(locks), minimum_unit_locks=len(fixed),
          threshold=str(TAU), certified_lower=str(lower), unlocked_margin_deficit=str(TAU - bounds[0]),
          role="conditional retention plan; no observations have been committed")
    query, gain, ties = case.query(fixed, bounds)
    u = case.units[query]
    require(u.endswith("-002314") and query in fixed, "Unexpected next query")
    dropped, partner = site_replay(root, case, query, trace, core, Delta)
    after = case.bounds(dropped=dropped)
    revised = case.bounds(fixed - dropped, dropped)[0]
    require(after[0] < 0 < after[1] and revised < TAU, "Conflict did not invalidate the plan")
    check(trace["act"], policy="PACE-VoI-Minimax, single unresolved BA pair", top_unit=u,
          normalized_worst_case_gain=str(gain), candidate_was_proposed_lock=True,
          global_s3_argmax_verified=True, example_compatible_world_deleted=[u],
          example_compatible_world_gap=str(case.gap(dropped)), revised_conditional_plan_lower=str(revised),
          revised_plan_deficit=str(TAU - revised), before_worlds=f"2^{len(case.s)}",
          after_worlds=f"2^{len(case.s - dropped)}", outer=strings(after),
          source="simulated concrete audit response for interface replay")
    check(cross, exact_certified_uniform_repair_cost=len(fixed),
          active_engine_pre_observation=strings(bounds), active_engine_post_observation=strings(after))

    # Independent cross-check of all reported extrema using the release solver.
    for committed, removed, expected in [
        (set(), set(), bounds), (fixed, set(), case.bounds(fixed)),
        (set(), dropped, after), (fixed - dropped, dropped, case.bounds(fixed - dropped, dropped)),
    ]:
        keep = np.array([i not in removed for i in range(len(case.units))])
        mask = case.mask & ~np.isin(np.arange(len(keep)), list(committed))
        actual = tuple(ba(case.y[keep], d[keep], mask[keep], len(case.s), sign)[0] for sign in (1, -1))
        require(actual == expected, "BA bounds disagree with the release solver")

    verify_trace_digest(root, trace_path)
    return dict(status="PASS", pair=PAIR, nominal_BA_gap=str(nominal), outer=strings(bounds),
                kappa=len(witness), minimum_unit_locks=len(locks),
                lower_at_2=str(margin2), deleted_at_3=case.names(witness), gap_at_3=str(margin3),
                conditional_lower=str(lower), queries_scored=len(case.s),
                maximizing_queries=ties, first_by_id=u, normalized_minimax_gain=str(gain),
                field_response="simulated", simulated_same_site_train=partner,
                split_verdict="NOT_EVALUABLE -> UNSUPPORTED",
                admissible_worlds=[f"2^{len(case.s)}", f"2^{len(case.s - dropped)}"],
                post_observation_outer=strings(after), remaining_locks=len(fixed - dropped),
                revised_conditional_lower=str(revised), ranking="unresolved",
                scope="Single case. The historical MILP log and trajectory runs are not rerun.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="PACE repository root (default: parent of scripts/)")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.root.expanduser().resolve()), indent=2))
    except (ValueError, KeyError, IndexError, OSError, ImportError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
