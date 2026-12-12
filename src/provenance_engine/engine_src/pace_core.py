"""PACE 1.0 reference. audit facts are bound at acquisition; legacy sealed bundles retain their public semantics."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(path) for path in (ROOT/'legacy', ROOT/'inputs/code/active') if path.is_dir()]
from metrics import exact,uniform_terms,ba,auc
from contract import Issues, authorize, compact, rational, routes, legacy_semantic
P='SUPPORTED';U='NOT_EVALUABLE';X='UNSUPPORTED'
PROFILES=['split_separation','cross_release_split_drift','declared_inputs_lineage','observed_inputs_trace','exact_join_fact','named_associations','paired_payload_validation','scoring_protocol','target_class_support']
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
@lru_cache(maxsize=1)
def profile_hash():
    return digest({name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('pace_core.py','metrics.py','contract.py')})
def seal_report(b,claims):
    policy = {k:b[k] for k in ('claims','approvals','scope_reclassifications') if k in b}
    r=dict(bundle_sha256=digest(b),version='1.0',policy_sha256=digest(policy if len(policy)>1 else b['claims']),profile_sha256=profile_hash(),claims=claims)
    r['report_sha256']=digest(r)
    return r
def reachable_lineage(a, fields, allow, issues, ab):
    edges = a.get('parents', {})
    known = set(a.get('terminals', []))
    if ab == 'lineage':
        for field in set(fields) - allow:
            issues.add(X, 'lineage.source', field, 'forbidden terminal')
        return
    # Iterative Kosaraju: visit each reachable vertex/edge once, even on deep diamonds.
    seen, finished, reverse = set(), [], defaultdict(list)
    for root in fields:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(edges.get(root, ())))]
        while stack:
            node, children = stack[-1]
            parent = next(children, None)
            if parent is None:
                finished.append(node)
                stack.pop()
                continue
            reverse[parent].append(node)
            if parent not in seen:
                seen.add(parent)
                stack.append((parent, iter(edges.get(parent, ()))))
    assigned = set()
    for root in reversed(finished):
        if root in assigned:
            continue
        group, todo = [], [root]
        assigned.add(root)
        while todo:
            node = todo.pop()
            group.append(node)
            for child in reverse[node]:
                if child not in assigned:
                    assigned.add(child)
                    todo.append(child)
        if len(group) > 1 or root in edges.get(root, ()):
            issues.add(X, 'lineage.cycle', min(group), 'reachable cycle')
    for node in seen:
        if 'generated_empty_normal' in a.get('origins', {}).get(node, ()) and 'target_label' not in allow:
            issues.add(X, 'lineage.origin', node, 'generated_empty_normal')
        if not edges.get(node):
            if node in edges or node not in known:
                issues.add(U, 'lineage.source', node, 'unresolved terminal')
            elif node not in allow:
                issues.add(X, 'lineage.source', node, 'forbidden terminal')


def scope_obligations(scope, a, rows, issues, separation):
    maps = {}
    for name, pairs in a.get('crosswalk', {}).items():
        relation = maps[name] = defaultdict(set)
        for u, g in pairs:
            relation[u].add(g)
    images, splits = defaultdict(set), defaultdict(set)
    for r in rows:
        labels = splits[r['u']]
        if r.get('split') is not None:
            labels.add(r['split'])
        elif separation:
            issues.add(U, 'split.assignment', r['u'], 'missing split')
    for path in routes(a, scope):
        for unit in splits:
            current = {unit}
            for edge in path:
                next_images = set()
                for u in current:
                    dest = maps.get(edge, {}).get(u, set())
                    if not dest:
                        issues.add(U, 'scope.mapping', unit, compact([edge, u]))
                    if len(dest) > 1:
                        issues.add(X, 'scope.function', unit, compact([edge, u, *sorted(dest)[:2]]))
                    next_images.update(dest)
                current = next_images
            images[unit].update(current)
    groups = defaultdict(set)
    for unit, targets in images.items():
        if len(targets) > 1:
            issues.add(X, 'scope.agreement', unit, compact(sorted(targets)[:2]))
        if separation:
            for g in targets:
                groups[g].update(splits[unit])
    for g, labels in groups.items():
        if len(labels) > 1:
            issues.add(X, 'split.disjoint', g, compact(sorted(labels)[:2]))
    if separation and not a.get('complete'):
        issues.add(U, 'inventory.complete', 'all', 'open inventory')


def scoring(q, rows, issues, ab):
    terms, weighted, mass_samples = Counter(), [Counter(), Counter()], []
    mode = q.get('mass', 'unit')
    complete = bool(rows)
    for r in rows:
        u, y = r['u'], r.get('y')
        values = {}
        declared = 'm' in r
        count = r.get('m')
        lengths_ok = True
        if type(count) is int and count == 0 and all(
                isinstance(r.get(key), (tuple, list)) and not r[key] for key in ('scores', 'weights')):
            issues.add(U, 'scoring.views', u, 'zero views')
            complete = False
            continue
        for key in ('scores', 'weights'):
            raw = r.get(key)
            if raw is None:
                issues.add(U, 'scoring.' + key, u, 'missing')
                continue
            try:
                if not isinstance(raw, (tuple, list)):
                    raise ValueError
                if declared and (type(count) is not int or len(raw) != count):
                    issues.add(X, 'scoring.views', u, 'length mismatch')
                    lengths_ok = False
                if not raw and not declared:
                    raise ValueError
                parsed = list(map(rational, raw))
                if key == 'weights' and any(w <= 0 for w in parsed):
                    raise ValueError
                values[key] = parsed
            except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                issues.add(X, 'scoring.' + key, u, 'invalid')
        ws, ss = values.get('weights'), values.get('scores')
        if ws:
            samples = [sum(ws)] if mode == 'unit' else ws if mode == 'frame' else [v * len(ws) for v in ws]
            mass_samples.extend((u, i, str(w)) for i, w in enumerate(samples))
        if ws and ss and len(ws) != len(ss):
            issues.add(X, 'scoring.views', u, 'length mismatch')
        if not lengths_ok or not ws or not ss or len(ws) != len(ss) or y not in (0, 1):
            complete = False
            continue
        terms[y, tuple(sorted(Counter(ss).items()))] += 1
        for s, w in zip(ss, ws):
            weighted[y][s] += w
    if ab != 'mass' and mass_samples:
        first = min(mass_samples)
        other = min((v for v in mass_samples if v[2] != first[2]), default=None)
        if other is not None:
            issues.add(X, 'scoring.mass', mode, compact([first, other]))
    if {r.get('y') for r in rows} != {0, 1}:
        if ab != 'classes':
            issues.add(U, 'scoring.classes', 'target', 'binary classes unresolved')
        return None
    if not complete:
        return None
    threshold = rational(q.get('threshold', 4))
    scores = exact(terms, threshold, q.get('tie', 0))
    scores.update(supplied_ba=str(ba(weighted, threshold)), supplied_auroc=str(auc(weighted)))
    return scores


def decision(q, a, ab=None):
    kind, target = q['kind'], q.get('target', 'all')
    rows = [r for r in a['rows'] if target == 'all' or r.get('split') == target]
    scope = q.get('scope', 'release_unit')
    issues, scores = Issues(), None
    required = q.get('required_scope', scope)
    if required != scope and ab != 'scope' and (kind != 'split_separation' or scope != 'release_unit'):
        issues.add(U, 'scope.required', scope, required)
    if not rows and kind != 'cross_release_split_drift':
        issues.add(U, 'inventory.target', target, 'empty target')
    if kind == 'split_separation' or (required != 'release_unit' and ab != 'scope'):
        scope_obligations(required if ab != 'scope' else 'release_unit', a, rows, issues, kind == 'split_separation')
    if kind == 'cross_release_split_drift' and ab != 'drift':
        direction = q.get('direction')
        drift = Issues()
        for r in a['rows']:
            old, new = r.get('orig'), r.get('split')
            if target != 'all' and new not in (None, '', target):
                continue
            if old in (None, '') or new in (None, ''):
                drift.add(U, 'drift.endpoint', r['u'], 'missing split endpoint')
            elif old != new and (direction is None or [old, new] == direction):
                drift.add(X, 'split.drift', r['u'], compact([old, new]))
        closed_targets = a.get('closed_targets')
        covered = a.get('complete') is True or (isinstance(closed_targets, list) and
                  ('all' in closed_targets or target in closed_targets))
        if not covered and not drift.best:
            drift.add(U, 'drift.coverage', target, 'open inventory')
        for state, witness in drift.best.items():
            issues.add(state, *witness)
    elif kind in ('declared_inputs_lineage', 'observed_inputs_trace'):
        fields = q['fields']
        if kind == 'observed_inputs_trace':
            trace = a.get('trace')
            if trace is None:
                issues.add(U, 'trace.complete', 'trace', 'missing')
                fields = []
            else:
                if not trace.get('complete'):
                    issues.add(U, 'trace.complete', 'trace', 'incomplete')
                fields = trace['fields']
                for field in set(fields) - set(q['fields']):
                    issues.add(X, 'trace.declarations', field, 'undeclared field')
        reachable_lineage(a, fields, set(q['allow']), issues, ab)
    elif kind in ('exact_join_fact','named_associations','paired_payload_validation'):
        ref = q.get('role', 'inventory')
        for r in rows:
            u, c = r['u'], r.get(ref)
            closed = a.get('join_complete') or r.get('complete')
            if c is None:
                issues.add(U, 'join.count', u, ref + ':missing')
            elif type(c) != int or c < 0:
                issues.add(X, 'join.count', u, ref + ':invalid')
            elif kind == 'exact_join_fact' and not closed:
                issues.add(U, 'join.count', u, ref + ':open')
            elif kind != 'exact_join_fact' and c == 0:
                issues.add(X if closed else U, 'join.count', u, ref + ':zero')
            if kind == 'paired_payload_validation':
                for key in ('decoded', 'paired', 'sync'):
                    v = r.get(key)
                    if v is not True:
                        issues.add(X if v is False else U, 'payload.' + key, u,
                                   'false' if v is False else 'unresolved')
    elif kind == 'scoring_protocol':
        scores = scoring(q, rows, issues, ab)
    elif kind == 'target_class_support':
        if {r.get('y') for r in rows} != {0, 1} and ab != 'classes':
            issues.add(U, 'scoring.classes', 'target', 'binary classes unresolved')
    elif kind not in ('split_separation', 'cross_release_split_drift'):
        raise ValueError(kind)
    v, w = issues.verdict(ab)
    return dict(id=q['id'], support=v, scores=scores, canonical_witness=w)


def evaluate_claim(q, a, ab=None):
    r = decision(q, a, ab)
    return r['support'], r['scores']


def evaluate(b, ab=None):
    if 'audit' not in b:
        import task_evidence_contract_v3 as legacy
        report = legacy.evaluate(b, ablation=ab)
        if ab is None:
            claims = {q['id']: q for q in b['claims']}
            for row in report['claims']:
                row.update(legacy_semantic(claims[row['id']], row))
            report.pop('report_sha256')
            report['report_sha256'] = digest(report)
        return report
    valid = b.get('digest') == digest(b['audit'])
    rows = [decision(q, b['audit'], ab) if valid or ab == 'digest' else
            dict(id=q['id'], support=X, scores=None,
                 canonical_witness=['binding.digest', 'audit', 'snapshot digest mismatch'])
            for q in b['claims']]
    authorize(b, rows)
    return seal_report(b, rows)


def verify(b,report):
    if 'audit' not in b and all('claim_id' not in r for r in report.get('claims', [])):
        import task_evidence_contract_v3 as legacy
        return legacy.evaluate(b)==report
    return evaluate(b)==report
def scale(u,s,d,k):
    from workload import lineage
    import numpy as np
    h=uniform_terms(u,s);score=exact(h);parents,claims=lineage(d,k);checks=[]
    g=u['group'];ok=g>=0;ref=np.zeros((len(u),2),np.int32);np.add.at(ref,(g[ok],u['split'][ok]),1)
    conflict=int(((ref>0).all(axis=1)).sum());missing=int((~ok).sum())
    for name,f in claims.items():
        seen=set()
        while f in parents and f not in seen:seen.add(f);f=parents[f]
        checks.append(f=='rgb')
    batch=[];two_classes=len({key[0] for key in h})==2
    for i,allowed in enumerate(checks):
        v=[(X if conflict else U if missing else P) if i//8%2==0 else P,U,P if allowed else X,U,U,U,P if score['frame_ba'] is not None else U,P if two_classes else U][i%8]
        batch.append(v)
    return dict(scores=score,lineage=sum(checks),unmapped=missing,conflicts=conflict,claim_verdicts=batch)

