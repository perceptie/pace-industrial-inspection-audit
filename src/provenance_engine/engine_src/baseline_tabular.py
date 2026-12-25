"""Deequ-style declarative constraints over typed columns of the selected relation."""
from baseline_flat import project
from pace_core import P,X
def verdict(b,q):
    k,rr,fields,allow,trace,role=project(b,q)
    if k in ('declared_inputs_lineage','observed_inputs_trace'):
        sel=(trace or {}).get('fields') if k=='observed_inputs_trace' else fields
        return P if sel and len(sel)==len(set(sel)) and all(f in allow for f in sel) else X
    if not rr:return X
    keys=[r.get('view',r.get('u')) for r in rr]
    ok=all(keys) and len(keys)==len(set(keys))
    if k=='split_separation':ok &= all(r.get('split') in ('train','test','val','valid') for r in rr)
    elif k=='cross_release_split_drift':ok &= all(r.get('orig') and r.get('split') for r in rr)
    elif k in ('exact_join_fact','named_associations','paired_payload_validation'):
        ok &= all(type(r.get(role))==int and r[role]>=(0 if k=='exact_join_fact' else 1) for r in rr)
    elif k=='target_class_support':ok &= all(r.get('y') in (0,1) for r in rr)
    elif k=='scoring_protocol':ok &= all(r.get('scores') and r.get('weights') and len(r['weights'])==len(r['scores']) for r in rr)
    return P if ok else X

