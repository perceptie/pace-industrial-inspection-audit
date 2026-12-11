"""Four-stage InspecSafe example with one explicitly simulated identity observation."""
from pathlib import Path
from fractions import Fraction as Q
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine/src'))
sys.path.insert(0,str(ROOT/'v2_calculus/minimax_kappa/solver_code'))
import pace
from pace_incremental import Delta
from pace_core import digest
from exact_tables import ba
def trace():
    data=np.load(ROOT/'v2_calculus/minimax_kappa/inspec.npz');y=data['y'];units=data['units'].tolist()
    models=data['models'].tolist();pair=['MV-AttnMIL-R50 / bag','ResNet-18-Frozen-LP / frame']
    h=[(data['p'][models.index(m)]>=.5)==y for m in pair];d=h[0].sum(0)-h[1].sum(0)
    s=data['S3'];ids=np.flatnonzero(s);suspects={units[i] for i in ids}
    ledger=ROOT/'inputs/release/vision/data/inspec_ledger.jsonl'
    unique={}
    with ledger.open() as stream:
        for row in map(json.loads,stream):
            if row['split']=='train' or row['unit'] in suspects:
                unique[row['unit']]=dict(u=row['unit'],split=row['split'],y=row['label'],scene=row['scene'])
    audit=dict(complete=True,rows=sorted(unique.values(),key=lambda r:r['u']),crosswalk={'physical_site':[]})
    bundle=dict(audit=audit,digest=digest(audit),claims=[dict(id='S3-physical-site-separation',kind='split_separation',scope='physical_site'),
                       dict(id='S3-test-site-mapping',kind='split_separation',scope='physical_site',target='test')])
    first=pace.run(bundle,'python');claim=first['claims'][0]
    assert claim['support']=='NOT_EVALUABLE' and claim['canonical_witness'][0]=='scope.mapping'
    mapping=first['claims'][1]
    assert mapping['support']=='NOT_EVALUABLE' and mapping['canonical_witness'][1] in suspects
    lower,w=ba(y,d,s,len(ids),1);upper,_=ba(y,d,s,len(ids),-1)
    bybudget=[ba(y,d,s,k,1) for k in range(4)]
    assert bybudget[2][0]>=0>bybudget[3][0]
    # For a fixed class and lock quota, locking larger correctness gaps
    # maximizes the minimum retained class mean by exchanging two units.
    def class_min(c,locked,deleted=()):
        fixed=set(locked);dropped=set(deleted)
        ix=np.flatnonzero((y==c)&~s);a=int(d[ix].sum())+sum(int(d[i]) for i in fixed);n=len(ix)+len(fixed)
        for i in ordered[c][::-1]:
            if i in fixed or i in dropped:continue
            v=int(d[i])
            if v*n>=a:break
            a+=v;n+=1
        return Q(a,10*n)
    ordered={c:sorted([int(i) for i in ids if y[i]==c],key=lambda i:(-d[i],i)) for c in (0,1)}
    mins=[[class_min(c,v[:k]) for k in range(len(v)+1)] for c,v in ordered.items()]
    tau=Q(1,10**9)
    feasible=[(i+j,i,j) for i,a in enumerate(mins[0]) for j,b in enumerate(mins[1]) if a+b>=tau]
    cost,i,j=min(feasible);locks=ordered[0][:i]+ordered[1][:j]
    assert ba(y,d,s&~np.isin(np.arange(len(y)),locks),len(ids),1)[0]==mins[0][i]+mins[1][j]
    # Score the unresolved pair under both observations. Equal signatures
    # have identical child intervals, so compute each once and tie-break by ID.
    width=upper-lower;cache={}
    for k in ids:
        sig=int(y[k]),int(d[k])
        if sig in cache:continue
        remaining=s.copy();remaining[k]=False
        children=[]
        for duplicate in (False,True):
            keep=np.ones(len(y),bool);keep[k]=not duplicate
            children.append([ba(y[keep],d[keep],remaining[keep],len(ids)-1,sg)[0] for sg in (1,-1)])
        score=min((width-(u-l))/width for l,u in children)
        cache[sig]=score,children
    # The repair plan supplies a concrete queue of proposed clean locks.
    # Verify the best candidate in this queue also maximizes VoI over all S3.
    score_key=lambda i:(cache[int(y[i]),int(d[i])][0],-i)
    k=int(max(locks,key=score_key));assert k==int(max(ids,key=score_key));u=units[k]
    # A synthetic field response explicitly identifies a training and test
    # unit at one site. Both endpoints are real release IDs in the same scene.
    train=next(r['u'] for r in audit['rows'] if r['split']=='train' and r['scene']==unique[u]['scene'] and r['y']==unique[u]['y'])
    site='demo-observed-physical-site';patch=[['physical_site',u,site],['physical_site',train,site]]
    delta=Delta(bundle);delta.patch(crosswalk_add=patch);after=delta.report()
    assert after['claims']==pace.run(delta.bundle,'python')['claims']
    new=after['claims'][0];assert new['support']=='UNSUPPORTED'
    sites=dict(delta.bundle['audit']['crosswalk']['physical_site']);train_sites={sites[r['u']] for r in audit['rows'] if r['split']=='train' and r['u'] in sites}
    dup={i for i in ids if sites.get(units[i]) in train_sites};assert dup=={k}
    keep=~np.isin(np.arange(len(y)),list(dup));l,h=[ba(y[keep],d[keep],s[keep],len(ids)-1,sg)[0] for sg in (1,-1)]
    score,children=cache[int(y[k]),int(d[k])]
    assert [l,h]==children[1] and lower<=l<=h<=upper and h-l<width
    actual=ba(y[keep],d[keep],np.zeros(int(keep.sum()),bool),0,1)[0]
    assert l<=actual<=h
    still_planned=set(locks)-dup
    planned_optional=(s&~np.isin(np.arange(len(y)),list(still_planned)))[keep]
    revised_plan_lower=ba(y[keep],d[keep],planned_optional,len(ids),1)[0]
    return dict(dataset='InspecSafe',scope='S3',pair=pair,metric='BA',verify=dict(snapshot_sha256=bundle['digest'],unknown=claim['support'],canonical_witness=claim['canonical_witness'],s3_mapping_witness=mapping['canonical_witness'],suspects=len(ids)),
             quantify=dict(outer=[str(lower),str(upper)],kappa=3,lower_at_2=str(bybudget[2][0]),gap_at_3=str(bybudget[3][0]),deleted_at_3=[units[i] for i in bybudget[3][1]]),
             repair=dict(threshold=str(tau),unlocked_margin_deficit=str(tau-lower),minimum_unit_locks=cost,locked_ids=[units[i] for i in locks],certified_lower=str(mins[0][i]+mins[1][j]),role='conditional retention plan; no observations have been committed'),
             act=dict(policy='PACE-VoI-Minimax, single unresolved BA pair',top_unit=u,normalized_worst_case_gain=str(score),candidate_was_proposed_lock=True,global_s3_argmax_verified=True,example_compatible_world_deleted=[u],example_compatible_world_gap=str(actual),revised_conditional_plan_lower=str(revised_plan_lower),revised_plan_deficit=str(max(0,tau-revised_plan_lower)),source='simulated concrete audit response for interface replay',crosswalk_add=patch,after_snapshot_sha256=delta.bundle['digest'],after_verdict=new['support'],witness=new['canonical_witness'],before_worlds='2^'+str(len(ids)),after_worlds='2^'+str(len(ids)-1),outer=[str(l),str(h)]))
if __name__=='__main__':print(json.dumps(trace(),indent=2))

