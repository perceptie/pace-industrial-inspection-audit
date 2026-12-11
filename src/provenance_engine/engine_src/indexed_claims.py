"""Crosswalk edge subscriptions for canonical audit claims."""
from collections import defaultdict

from contract import routes


class ScopeSubscriptions:
    def __init__(self, audit, claims):
        self.by_edge = defaultdict(set)
        self.paths = {}
        for claim in claims:
            scope = claim.get('required_scope', claim.get('scope', 'release_unit'))
            if scope == 'release_unit':
                continue
            claim_id = claim['id']
            paths = routes(audit, scope)
            self.paths[claim_id] = paths
            # A named direct relation can first appear in a later patch.
            self.by_edge[scope].add(claim_id)
            for path in paths:
                for edge in path:
                    self.by_edge[edge].add(claim_id)

    def affected(self, after, changed_edges):
        ids = {key for key, paths in self.paths.items() if paths != after.paths[key]}
        for edge in changed_edges:
            ids.update(self.by_edge.get(edge, ()))
            ids.update(after.by_edge.get(edge, ()))
        return ids
