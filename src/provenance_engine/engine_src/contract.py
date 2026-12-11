"""Stable public claim fields and canonical evidence encodings."""
import json
from fractions import Fraction

P, U, X = 'SUPPORTED', 'NOT_EVALUABLE', 'UNSUPPORTED'
FIELDS = ('claim_id', 'support', 'action', 'selected_alternative', 'canonical_witness', 'scores')


def compact(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def rational(x):
    if isinstance(x, list) and len(x) == 2 and all(type(n) is int for n in x):
        return Fraction(*x)
    if type(x) not in (str, int, float, Fraction):
        raise ValueError('expected rational')
    return Fraction(str(x))


def rational_text(x):
    value = rational(x)
    return f'{value.numerator}/{value.denominator}'


def routes(a, scope):
    """Named relation lists, multiple declared routes, and endpoint-named crosswalks."""
    if scope == 'release_unit':
        return [()]
    paths = a.get('scope_paths', {})
    crosswalk = a.get('crosswalk', {})
    def declared(name):
        spec = paths.get(name, [])
        return [tuple(p) for p in spec] if spec and isinstance(spec[0], (tuple, list)) else [tuple(spec)] if spec else []
    result = set(declared(scope))
    if scope in crosswalk:
        result.add((scope,))
    # Endpoint-labelled relations can supplement explicit lists with direct or composed paths.
    endpoints = {'unit': 'release_unit', 'episode': 'site_episode', 'asset': 'physical_asset'}
    norm = lambda n: endpoints.get(n, n)
    edges = {}
    for name in crosswalk:
        if '_to_' in name:
            src, dst = name.split('_to_', 1)
            edges.setdefault(norm(src), []).append((norm(dst), (name,)))
    for name in paths:
        for path in declared(name):
            edges.setdefault('release_unit', []).append((norm(name), path))
    stack = [('release_unit', (), frozenset({'release_unit'}))]
    while stack:
        node, path, seen = stack.pop()
        for dst, segment in edges.get(node, ()):
            if dst in seen:
                continue
            if dst == norm(scope):
                result.add(path + segment)
            else:
                stack.append((dst, path + segment, seen | {dst}))
    return sorted(result or {(scope,)})


class Issues:
    def __init__(self):
        self.best = {}

    def add(self, state, obligation, key, detail):
        item = [obligation, str(key), detail]
        if state not in self.best or item < self.best[state]:
            self.best[state] = item

    def verdict(self, ab=None):
        order = (U, X) if ab == 'counterexample' else (X, U)
        for state in order:
            if state in self.best:
                return state, self.best[state]
        return P, None


def candidates(b, q):
    return set(q.get('alternatives', [])) | ({q['narrower_claim']} if 'narrower_claim' in q else set())


def approved(b, q, other):
    if [q['id'], other['id']] in b.get('approvals', []):
        return True
    return (q.get('narrower_claim') == other['id'] and q['kind'] == other['kind']
            and q.get('task_id') == other.get('task_id')
            and [q.get('scope'), other.get('scope')] in b.get('scope_reclassifications', []))


def authorize(b, rows):
    claims = {q['id']: q for q in b['claims']}
    if len(claims) != len(rows):
        raise ValueError('duplicate claim ID')
    support = {r['id']: r['support'] for r in rows}
    for r in rows:
        q = claims[r['id']]
        eligible = sorted(i for i in candidates(b, q) if i != q['id'] and support.get(i) == P
                          and approved(b, q, claims[i]))
        selected = eligible[0] if eligible and r['support'] != P else None
        r.update(claim_id=q['id'], selected_alternative=selected,
                 action='ALLOWED' if r['support'] == P else 'RECLASSIFY' if selected is not None else 'BLOCKED')


def semantic(r):
    return {k: r[k] for k in FIELDS}


# Legacy engines expose different names and granularities for the same check.
# Use the bound evidence role and claim scope as a stable key, retaining raw checks alongside.
_NAMES = {
    'inventory.owner':'inventory.view_owner', 'inputs.lineage':'inputs.source_policy',
    'runtime.declarations':'runtime.declared_fields', 'join.resolved':'join.coverage',
    'join.full_pairing':'join.coverage', 'join.exact_inventory':'join.coverage',
    'join.target_presence':'join.target_membership', 'payload.validation':'payload.paired_validity',
    'payload.unique':'payload.record_uniqueness', 'scoring.weight_alignment':'scoring.estimand_weights',
    'scoring.target_coverage':'scoring.records', 'scoring.predictions_schema':'scoring.records',
    'scoring.weights_schema':'scoring.records', 'scoring.complete_target':'scoring.target_complete',
    'scoring.schema':'scoring.mapping', 'scoring.two_classes':'scoring.classes',
    'scoring.exact_metric':'scoring.classes', 'scoring.constant_prediction':'scoring.aggregation',
    'scoring.scope':'scoring.unit_scope',
}


def legacy_semantic(q, r):
    from compare_sql_reference import metric_projection
    issues = Issues()
    for c in r['checks']:
        if not c.get('applicable', True):
            continue
        name = _NAMES.get(c['id'], c['id']).replace('.binding', '.integrity')
        for status in ([c['status']] if 'status' in c else [row['status'] for row in c['rows']]):
            if status in ('FAIL', 'UNKNOWN'):
                issues.add(X if status == 'FAIL' else U, name, q['id'],
                           compact([q.get('scope'), status]))
    state, witness = issues.verdict()
    if state != r['support']:
        raise ValueError(('legacy check aggregation', q['id'], state, r['support']))
    return dict(claim_id=r['id'], support=state, action=r['action'],
                selected_alternative=r.get('replacement_claim'), canonical_witness=witness,
                scores=metric_projection(r.get('score')))
