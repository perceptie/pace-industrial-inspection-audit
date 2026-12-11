"""Fixed naive evaluator on manifest rows, visible column names and unweighted frame decisions."""
from collections import defaultdict
from fractions import Fraction as F
from pace_core import P,X
from collections import Counter
from metrics import ba,auc
TYPES={'split_disjointness':'split_separation','declared_input_policy':'declared_inputs_lineage','runtime_input_policy':'observed_inputs_trace','join_inventory_fact':'exact_join_fact','paired_header_coverage':'named_associations','paired_payload_evaluation':'paired_payload_validation'}
def project(b,q):
    if 'audit' in b:
        a=b['audit'];rr=[r for r in a['rows'] if q.get('target','all')=='all' or q['target']==r.get('split')]
        return q['kind'],rr,q.get('fields',[]),q.get('allow',[]),a.get('trace'),q.get('role','inventory')
    es={e['id']:e['payload'] for e in b['evidence']};ev={k:es.get(v,{}) for k,v in q['evidence'].items()};t=next(t for t in b['tasks'] if t['id']==q['task_id'])
    inv=ev.get('inventory',{}).get('rows',[]);joins={r.get('unit'):r for r in ev.get('joins',{}).get('records',[])}
    if q['kind']=='scoring_protocol':
        ps={x['view']:x.get('prediction') for x in ev.get('predictions',{}).get('rows',[])}
        ws={x['view']:x.get('weight') for x in ev.get('weights',{}).get('rows',[])}
        rr=[dict(u=r.get('unit'),view=r.get('view'),y=r.get('y'),scores=[ps[r['view']]] if r['view'] in ps else None,weights=[ws[r['view']]] if r['view'] in ws else None) for r in ev.get('units',{}).get('rows',[])]
    else:
        rr=[dict(u=r.get('unit'),view=r.get('view'),split=r.get('split'),y=r.get('label'),inventory=joins.get(r.get('unit'),{}).get('match_count')) for r in inv]
    return TYPES.get(q['kind'],q['kind']),rr,ev.get('manifest',{}).get('fields',[]),t.get('allowed_inputs',[]),ev.get('trace'), 'inventory'
def verdict(b,q):
    k,rr,fields,allow,trace,role=project(b,q)
    if k in ('observed_inputs_trace','declared_inputs_lineage'):return P if fields and set(fields)<=set(allow) else X
    if not rr:return X
    if k=='split_separation':
        seen=defaultdict(set)
        for r in rr:seen[r.get('view',r['u'])].add(r.get('split'))
        return P if all(len(v)==1 for v in seen.values()) else X
    if k in ('exact_join_fact','paired_payload_validation','named_associations'):
        vals=[r.get(role) for r in rr if r.get(role) is not None]
        return P if vals and (k=='exact_join_fact' or sum(vals)>0) else X
    if k=='scoring_protocol':
        frame=[(r.get('y'),p) for r in rr for p in (r.get('scores') or []) if p is not None]
        return P if frame else X
    return P if all(r.get('split') or r.get('y') is not None for r in rr) else X

def frame_metrics(b,q):
    """All available frame observations receive mass one, including duplicated unit decisions."""
    kind,rows,*_=project(b,q);hist=[Counter(),Counter()]
    if kind!='scoring_protocol':return None
    for row in rows:
        if row.get('y') not in (0,1):continue
        for score in row.get('scores') or []:
            if score is not None:hist[row['y']][F(score)]+=1
    threshold=q.get('threshold',4 if 'audit' in b else 1)
    a=ba(hist,threshold);u=auc(hist)
    return dict(frame_ba=str(a) if a is not None else None,frame_auroc=str(u) if u is not None else None)

