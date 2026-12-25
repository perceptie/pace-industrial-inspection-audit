from baseline_shacl import Graph,Shape
from baseline_flat import project
from pace_core import P,X
def shapes_for(b,q):
    k,rr,fields,allow,trace,role=project(b,q);g=Graph();shapes=[]
    def triples():
        yield 'bundle','a','Bundle'
        for j,r in enumerate(rr):
            key='u:'+str(r.get('u'));row='r:'+str(j);v='v:'+str(r.get('view',j))
            yield row,'a','Row';yield key,'a','Unit';yield v,'a','View';yield v,'owner',key;yield row,'unit',key;yield 'bundle','row',row
            for prop in ('split','orig','y',role):
                if r.get(prop) is not None:yield row,prop,r[prop]
            if r.get('split'):yield key,'split',r['split']
            if r.get('y') is not None:yield 'bundle','label',r['y']
            if r.get('scores'):
                for z in r['scores']:yield row,'score',str(z)
            if r.get('weights'):
                for z in r['weights']:yield row,'weight',str(z)
        if k in ('declared_inputs_lineage','observed_inputs_trace'):
            for f in ((trace or {}).get('fields',[]) if k=='observed_inputs_trace' else fields):yield 'bundle','field',f
    g.add(triples());g.seal()
    if k in ('declared_inputs_lineage','observed_inputs_trace'):
        shapes=[Shape('Bundle','field',1,allowed=tuple(allow))];extra=bool(allow)
    else:
        extra=True;shapes=[Shape('Bundle','row',1,value_class='Row'),Shape('Row','unit',1,1,'Unit'),Shape('View','owner',1,1,'Unit')]
        if k=='split_separation':shapes.append(Shape('Unit','split',1,1,allowed=('train','test','val','valid')))
        if k=='cross_release_split_drift':shapes.extend([Shape('Row',f,1,1,allowed=('train','test','val','valid')) for f in ('orig','split')])
        if k in ('exact_join_fact','named_associations','paired_payload_validation'):
            domain=tuple(sorted({r[role] for r in rr if type(r.get(role))==int and r[role]>=(0 if k=='exact_join_fact' else 1)}))
            shapes.append(Shape('Row',role,1,1,allowed=domain));extra=bool(domain)
        if k=='target_class_support':shapes.append(Shape('Bundle','label',2,2,allowed=(0,1)))
        if k=='scoring_protocol':shapes.extend([Shape('Row','score',1),Shape('Row','weight',1)])
    return g,shapes,extra
def verdict(b,q):
    g,shapes,extra=shapes_for(b,q)
    return P if extra and all(g.validate(sh) for sh in shapes) else X

