"""Claim-indexed maintenance for general audit bundles; rolling timing kernels live in pace_incremental."""
from collections import defaultdict
from copy import deepcopy

from contract import authorize, compact
from indexed_claims import ScopeSubscriptions
from pace_core import X, decision, digest, seal_report


class Delta:
    KEYS = {
        'split_separation': {'complete'},
        'cross_release_split_drift': {'rows.orig', 'complete', 'closed_targets'},
        'declared_inputs_lineage': {'origins', 'parents', 'terminals'},
        'observed_inputs_trace': {'origins', 'parents', 'terminals', 'trace'},
        'scoring_protocol': {'rows.scores', 'rows.weights', 'rows.y', 'rows.m'},
        'target_class_support': {'rows.y'},
    }

    def __init__(self, bundle):
        self.bundle = deepcopy(bundle)
        self.a = self.bundle['audit']
        self.original_digest = bundle.get('digest')
        self.valid = self.original_digest == digest(self.a)
        self.qs = {q['id']: q for q in self.bundle['claims']}
        self.map = {r['u']: i for i, r in enumerate(self.a['rows'])}
        self._keep_crosswalk = 'crosswalk' in self.a
        self._empty_relations = {k for k,pairs in self.a.get('crosswalk', {}).items() if not pairs}
        self.dep = defaultdict(set)
        for claim_id, claim in self.qs.items():
            kind = claim['kind']
            keys = self.KEYS.get(kind, {'join_complete', 'rows.complete', 'rows.' + claim.get('role', 'inventory')})
            if kind == 'paired_payload_validation':
                keys = keys | {'rows.decoded', 'rows.paired', 'rows.sync'}
            for key in keys | {'membership', 'rows.split'}:
                self.dep[key].add(claim_id)
        self.scopes = ScopeSubscriptions(self.a, self.qs.values())
        self.cache = {key: self._eval(q) for key, q in self.qs.items()}
        authorize(self.bundle, list(self.cache.values()))

    def _eval(self, claim):
        if self.valid:
            return decision(claim, self.a)
        return dict(id=claim['id'], support=X, scores=None,
                    canonical_witness=['binding.digest', 'audit', 'snapshot digest mismatch'])

    def _replace_row(self, row):
        unit = row['u']
        index = self.map.get(unit)
        rows = self.a['rows']
        if index is None:
            self.map[unit] = len(rows)
            rows.append(deepcopy(row))
            return self.dep['membership']
        old = rows[index]
        changed = {k for k in old.keys() | row.keys()
                   if k not in old or k not in row or compact(old[k]) != compact(row[k])}
        rows[index] = deepcopy(row)
        candidates = set().union(*(self.dep['rows.' + k] for k in changed))
        splits = (old.get('split'), row.get('split'))
        unknown_membership = any(split in (None, '') for split in splits)
        return {key for key in candidates
                if self.qs[key].get('target', 'all') in ('all', *splits)
                or (unknown_membership and self.qs[key]['kind'] == 'cross_release_split_drift')}

    def patch(self, rows=(), relations=None, crosswalk_add=(), crosswalk_del=()):
        affected = set()
        for row in rows:
            affected.update(self._replace_row(row))
        relations = relations or {}
        changed_edges = set()
        for name, value in relations.items():
            if name == 'crosswalk':
                old = self.a.get(name, {})
                changed_edges.update(k for k in old.keys() | value.keys() if old.get(k) != value.get(k))
                self._keep_crosswalk = True
                self._empty_relations = {k for k,pairs in value.items() if not pairs}
            elif name == 'rows':
                self.map = {r['u']: i for i, r in enumerate(value)}
                affected.update(self.qs)
            else:
                affected.update(self.dep.get(name, ()))
            self.a[name] = deepcopy(value)
        for add, edits in ((False, crosswalk_del), (True, crosswalk_add)):
            for name, source, target in edits:
                mapping = self.a.get('crosswalk', {})
                pairs = mapping.get(name, ())
                present = any(u == source and g == target for u, g in pairs)
                if add == present:
                    continue
                if add:
                    self.a['crosswalk'] = mapping
                    mapping.setdefault(name, []).append([source, target])
                else:
                    remaining = [pair for pair in pairs if tuple(pair) != (source, target)]
                    if remaining or name in self._empty_relations:
                        mapping[name] = remaining
                    else:
                        del mapping[name]
                    if not mapping and not self._keep_crosswalk:
                        del self.a['crosswalk']
                changed_edges.add(name)
        if changed_edges or 'scope_paths' in relations:
            after = ScopeSubscriptions(self.a, self.qs.values())
            affected.update(self.scopes.affected(after, changed_edges))
            self.scopes = after
        for key in affected:
            self.cache[key] = self._eval(self.qs[key])
        if affected:
            # Authorization can also change for untouched claims that refer to an edited alternative.
            authorize(self.bundle, list(self.cache.values()))
        return self.result()

    def result(self):
        return deepcopy(list(self.cache.values()))

    def report(self):
        if self.valid:
            self.bundle['digest'] = digest(self.a)
        return seal_report(self.bundle, self.result())
