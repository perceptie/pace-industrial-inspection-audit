#!/usr/bin/env python3
"""Recompute the training intervention from paired unit predictions, without refitting."""

import argparse
import csv
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

METRICS = ("BA", "AUROC", "F1", "Brier", "ErrorRate")
SCREENS = ("S1", "S2", "S3")
SEEDS = tuple(map(str, range(42, 47)))
DRAWS = 10_000
TOL = 1e-12


def require(ok, where):
    if not ok:
        raise ValueError(f"Mismatch: {where}")


def compare(actual, expected, where):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    require(a.shape == b.shape, f"{where} shape")
    if not np.allclose(a, b, rtol=0, atol=TOL):
        raise ValueError(f"{where}: maximum absolute difference {np.max(np.abs(a - b)):.4g}")


def load(base):
    root = base / "causal"
    design = root / "design.json.gz"
    ref = json.loads((root / "exp10_causal_retrain_expanded.json").read_text(encoding="utf-8"))
    require(hashlib.sha256(design.read_bytes()).hexdigest() == ref["design_sha256"], design.name)
    with gzip.open(design, "rt") as stream:
        spec = json.load(stream)
    with gzip.open(root / "unit_predictions_expanded.json.gz", "rt") as stream:
        data = json.load(stream)
    for field, key in (("unit_ids", "units"), ("unit_labels", "labels"),
                       ("unit_scenes", "scenes"), ("unit_test_view_counts", "test_view_counts")):
        require(data[field] == spec[key], field)
    names = data["models"]
    y = np.asarray(data["unit_labels"])
    require(len(set(spec["units"])) == len(spec["units"]) == len(y) == 810 and set(y) == {0, 1}, "test units")
    require(names == ref["models"] and len(set(names)) == len(names) == 15, "RGB panel")
    require(data["seeds"] == ref["seeds"] == list(range(42, 47)), "training seeds")
    boot = ref["bootstrap"]
    require(boot["replicates"] == DRAWS and boot["full_seed"] == 202612010
            and boot["near_far_seeds"] == [202612011, 202612012, 202612013], "bootstrap")
    arms = {"Full"} | {f"{a}-{k}" for a in ("RandMatch", "Purge") for k in SCREENS}
    require(set(data["probabilities"]) == arms, "training arms")
    probs = {}
    for arm, panel in data["probabilities"].items():
        require(set(panel) == set(names) and all(set(p) == set(SEEDS) for p in panel.values()), arm)
        p = np.asarray([[panel[m][s] for s in SEEDS] for m in names], float)
        require(p.shape == (15, 5, len(y)) and np.all((0 <= p) & (p <= 1)), arm)
        probs[arm] = p
    return spec, ref, names, y, probs


def weights(y, rng):
    """Column zero is the sample. Share all other columns across models, arms and seeds."""
    for label in (0, 1):
        n = int(np.sum(y == label))
        require(n > 0, "empty bootstrap stratum")
        w = np.ones((n, DRAWS + 1), dtype=np.uint16)
        w[:, 1:] = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS).T
        yield w


def auroc(negative, positive, w0, w1):
    """Count negatives below and at each positive score, giving ties half credit."""
    order = np.argsort(negative)
    sorted_scores = negative[order]
    left = np.searchsorted(sorted_scores, positive, side="left")
    right = np.searchsorted(sorted_scores, positive, side="right")
    # Each column contains at most 810 units. Widen before accumulating pair counts.
    prefix = np.zeros((len(order) + 1, w0.shape[1]), dtype=np.uint16)
    for i, j in enumerate(order):
        np.add(prefix[i], w0[j], out=prefix[i + 1])
    twice = np.einsum("ij,ij->j", prefix[left] + prefix[right], w1, dtype=np.uint32)
    return twice / (2 * len(negative) * len(positive))


def scores(p, y, counts):
    """Return scores by configuration, training seed, metric and bootstrap draw."""
    w0, w1 = counts
    n0, n1 = len(w0), len(w1)
    flat = p.reshape(-1, len(y))
    neg, pos = flat[:, y == 0], flat[:, y == 1]
    fp = (neg >= .5).astype(float) @ w0
    tp = (pos >= .5).astype(float) @ w1
    ba = .5 * (1 - fp / n0 + tp / n1)
    auc = np.stack([auroc(a, b, w0, w1) for a, b in zip(neg, pos)])
    f1 = 2 * tp / (n1 + tp + fp)
    brier = (neg ** 2 @ w0 + (1 - pos) ** 2 @ w1) / len(y)
    error = (n1 - tp + fp) / len(y)
    return np.stack([ba, auc, f1, brier, error], axis=1).reshape(*p.shape[:2], len(METRICS), -1)


def summary(samples, ref, where):
    """Average the five fixed fits within each draw, then take percentile endpoints."""
    seed = samples[:, 0]
    mean = samples.mean(axis=0)
    lo, hi = np.quantile(mean[1:], [.025, .975])
    pos, neg = np.count_nonzero(seed > TOL), np.count_nonzero(seed < -TOL)
    ties = len(seed) - pos - neg
    require((pos, neg, ties) == (ref["n_positive"], ref["n_negative"], ref["n_tied"]), where)
    agree = pos if mean[0] > TOL else neg if mean[0] < -TOL else ties
    result = [mean[0], lo, hi, agree, *seed]
    compare(result, [ref["estimate"], *ref["ci95"], ref["agreement_with_estimate"], *ref["per_seed"]], where)
    return result


def interactions(k, names, deltas, block, groups, rows):
    did = deltas[0] - deltas[1]
    pooled = {g: did[[names.index(m) for m in members]].mean(axis=0) for g, members in groups.items()}
    contrasts = {}
    for key in ("FT5-LP2", "FT5-MIL", "FT5-Mahalanobis", "ModernFT3-ModernLP3", "FT8-LP5"):
        a, b = key.split("-")
        contrasts[key] = pooled[a] - pooled[b]
    for kind, values, target in (("configuration", dict(zip(names, did)), "models"),
                                 ("group", pooled, "group_did"), ("contrast", contrasts, "group_contrasts")):
        require(values.keys() == block[target].keys(), f"{k} {kind}")
        for name, samples in values.items():
            ref = block[target][name]
            if kind == "configuration":
                ref = ref["did"]
            for metric, z in zip(METRICS, samples.swapaxes(0, 1)):
                key = (k, kind, name, metric)
                result = summary(z, ref[metric], key)
                rows[key] = result
                if metric == "BA" and name in ("FT8", "LP5", "FT8-LP5", "ModernFT3-ModernLP3"):
                    point, lo, hi = 100 * np.array(result[:3])
                    print(f"{k} {name:20} {point:+8.4f} pp  [{lo:+.4f}, {hi:+.4f}]")


def rankings(k, names, arms, panels, block, transitions, flips):
    for j, metric in enumerate(METRICS[:4]):
        values = [panel[:, :, j] for panel in panels]
        if metric == "Brier":
            values = [-v for v in values]
        leaders = []
        for arm, v in zip(arms, values):
            ref = block["leaderboards"][metric][arm]
            seed = v[:, :, 0]
            # Rank mean scores directly. Individual seeds may have tied ranks.
            mean = seed.mean(axis=1)
            rank = 1 + (mean[None, :] > mean[:, None] + TOL).sum(axis=1)
            each = 1 + (seed[None, :, :] > seed[:, None, :] + TOL).sum(axis=1)
            require(sorted(rank) == list(range(1, 16)), (k, metric, arm, "strict ranks"))
            require(dict(zip(names, rank)) == ref["ranks"], (k, metric, arm, "mean ranks"))
            for s, ranks in zip(SEEDS, each.T):
                require(dict(zip(names, ranks)) == ref["per_seed_ranks"][s], (k, metric, arm, s))
            i = int(mean.argmax())
            require(ref["winner"] == [names[i]], (k, metric, arm, "leader"))
            require(ref["winner_seeds"] == {names[i]: (each[i] == 1).sum()}, (k, metric, arm, "seed wins"))
            leaders.append(names[i].split(" / ")[0])
            for name, r in zip(names, rank):
                transitions.setdefault((k, metric, name), []).append(r)
        totals = []
        for arm, before in zip(arms[:2], values[:2]):
            entries = block["pairwise_flips"][metric][arm]
            expected = {(r["a"], r["b"]): r for r in entries}
            require(len(expected) == len(entries), (k, metric, arm, "duplicate flips"))
            for i, h in combinations(range(len(names)), 2):
                old = before[i] - before[h]
                new = values[2][i] - values[2][h]
                a, b = old[:, 0].mean(), new[:, 0].mean()
                if min(abs(a), abs(b)) <= TOL or a * b >= 0:
                    continue
                key = (k, metric, arm, names[i], names[h])
                record = expected.pop(key[-2:])
                summary(old, record["before_gap"], key)
                summary(new, record["after_gap"], key)
                change = summary(new - old, record["change_in_gap"], key)
                same = np.count_nonzero((np.sign(a) * old[:, 0] > TOL) & (np.sign(b) * new[:, 0] > TOL))
                require(same == record["jointly_reversed_seeds"], key)
                crossed = ((old[:, 0] > TOL) & (new[:, 0] < -TOL)) | ((old[:, 0] < -TOL) & (new[:, 0] > TOL))
                require(crossed.sum() == record["seeds_with_any_strict_reversal"], key)
                flips[key] = [a, b, *change[:3], same]
            require(not expected, (k, metric, arm, "unmatched flips"))
            totals.append(len(entries))
        print(f"{k} {metric:6} {' / '.join(leaders)}   flips {totals[0]} / {totals[1]}")


def check_table(base, name, keys, columns, computed):
    path = base / "tables" / (name + ".tsv")
    if not path.is_file():
        print(f"{path.name} absent, checked JSON only")
        return
    pending = computed.copy()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["panel"] == "expanded":
                key = tuple(row[c] for c in keys.split())
                compare(pending.pop(key), [row[c] for c in columns.split()], key)
    require(not pending, f"{name} missing rows")
    print(f"Verified {len(computed)} expanded rows in {path.name}")


def check(results):
    base = results / "suite_b_vision"
    spec, ref, names, y, probs = load(base)
    groups = {"MIL": ["MV-AttnMIL-R50 / bag"], "Mahalanobis": ["Unsup-Mahalanobis-R50 / normal-only"]}
    for mode, small, full in (("FT", "FT5", "FT8"), ("LP", "LP2", "LP5")):
        all_names = [m for m in names if f"-{mode} /" in m]
        modern = [m for m in all_names if m.startswith(("ConvNeXt-", "Swin-", "ViT-"))]
        require(len(modern) == 3 and len(all_names) == int(full[-1]), mode)
        groups[small] = [m for m in all_names if m not in modern]
        groups[f"Modern{mode}3"] = modern
        groups[full] = all_names
    require(groups == ref["group_members"], "configuration groups")
    print("BA interactions and paired 95% intervals in percentage points")
    print("Leaders: full / random / targeted. Strict reversals: targeted vs full / vs random.")
    full_counts = tuple(weights(y, np.random.default_rng(202612010)))
    full = scores(probs["Full"], y, full_counts)
    did, transitions, flips = {}, {}, {}
    for j, k in enumerate(SCREENS, 1):
        design = spec["regimes"][k]
        block = ref["regimes"][k]
        near = np.isin(spec["units"], design["test_near"])
        far = np.isin(spec["units"], design["test_far"])
        require(np.array_equal(far, ~near), f"{k} partition")
        arms = ["Full", "RandMatch-" + k, "Purge-" + k]
        panels = [full] + [scores(probs[a], y, full_counts) for a in arms[1:]]
        rng = np.random.default_rng(202612010 + j)
        deltas = []
        for label, mask in (("near", near), ("far", far)):
            require(mask.sum() == len(design["test_" + label]), (k, label))
            require(block["test_counts"][label] == {"total": mask.sum(), "positive": y[mask].sum()}, (k, label))
            counts = tuple(weights(y[mask], rng))
            random, targeted = [scores(probs[a][:, :, mask], y[mask], counts) for a in arms[1:]]
            deltas.append(targeted - random)
            for i, name in enumerate(names):
                sub = block["models"][name]["subgroup_per_seed"][label]
                for arm, panel in zip(arms[1:], (random, targeted)):
                    compare(panel[i, :, :, 0].T, [sub[arm][m] for m in METRICS], (k, label, name, arm))
            del random, targeted
        for i, name in enumerate(names):
            model = block["models"][name]
            for t, metric in enumerate(METRICS):
                for arm, panel in zip(arms, panels):
                    summary(panel[i, :, t], model["full_test"][arm][metric], (k, arm, name, metric))
                for h, arm in enumerate(("Full", "RandMatch")):
                    summary(panels[2][i, :, t] - panels[h][i, :, t],
                            model["full_shifts"]["Purge-" + arm][metric], (k, name, arm, metric))
                for label, delta in zip(("near", "far"), deltas):
                    summary(delta[i, :, t], model["delta_" + label][metric], (k, name, label, metric))
        interactions(k, names, deltas, block, groups, did)
        rankings(k, names, arms, panels, block, transitions, flips)
        del panels, deltas
    check_table(base, "did_exact", "regime type name metric",
                "estimate ci95_low ci95_high agreeing_seeds seed42 seed43 seed44 seed45 seed46", did)
    check_table(base, "leaderboard_transitions", "regime metric model",
                "rank_full rank_random rank_purge", transitions)
    check_table(base, "leaderboard_flips", "regime metric reference_arm a b",
                "before_gap after_gap change lo hi jointly_reversed_seeds", flips)
    print(f"Verified {len(did)} interactions, {3 * len(transitions)} mean ranks and {len(flips)} strict reversals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results",
                        help="Results directory containing suite_b_vision (default: repository results/)")
    try:
        check(parser.parse_args().results)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"Intervention check failed: {exc}\n")
