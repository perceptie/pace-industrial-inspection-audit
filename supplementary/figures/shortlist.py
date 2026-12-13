"""Construct and certify minimum strict BA plans for leader, membership and order.

The lower bound belongs to this panel. The verifier constructs adversarial
masks symbolically and checks the matching plans against every cross pair.
"""
from fractions import Fraction as F
from itertools import accumulate
from pathlib import Path
import json
import numpy as np
from case_frontier import data_root
from paired_budgets import profiles, solve


def require(condition,reason):
    if not condition:
        raise ArithmeticError(reason)


def worst(d, y, optional, seeds):
    vals=[]
    for c in (0,1):
        part=y==c
        total,n=int(d[part].sum()),int(part.sum())
        residual=sorted(map(int,d[part & optional]),reverse=True)
        vals.append(min(F(total-z,n-j) for j,z in enumerate(accumulate(residual,initial=0)) if j<n))
    return sum(vals)/(2*seeds)


def calculate(root,exclude_bytes=False,scope='S3'):
    with np.load(root/'suite_b_vision/panels/expanded/inspec.npz') as panel:
        y,s,units=panel['y'],panel[scope],panel['units']
        seeds=panel['p'].shape[1]
        data={str(k):((p>=.5)==y).sum(axis=0) for k,p in zip(panel['models'],panel['p'])
              if not k.startswith('Leaked')}
    removed=[]
    if exclude_bytes:
        audit=json.loads((root/'suite_b_vision/forensics/exp_a_visual_forensics.json').read_text())
        matches=audit['datasets']['inspec']['cross_split']['exact_raw_pairs']
        removed=sorted(set(Path(x[1]).parent.name for x in matches))
        keep=~np.isin(units,removed)
        require(len(removed)==int(sum(~keep))==7 and sum(s&~keep)==5,'Byte overlap')
        y,s,units=y[keep],s[keep],units[keep]
        data={k:v[keep] for k,v in data.items()}
    def ba(x):
        return sum(F(int(x[y==c].sum()),int((y==c).sum())) for c in (0,1))/(2*seeds)
    names=sorted(data,key=lambda k:-ba(data[k]))
    scores=[ba(data[k]) for k in names]
    require(len(scores)==15 and len(set(scores))==15,'Order must be strict')
    result=dict(order=names,scores=list(map(str,scores)))
    a=np.array([data[k] for k in names])
    tasks = [('top1',1,False),('top3',3,False)]
    if not exclude_bytes:
        tasks.append(('ordered3',3,True))
    for task,k,ordered in tasks:
        pairs=[(i,j) for i in range(k) for j in range(i+1 if ordered else k,len(names))]
        all_rows=np.array([a[i]-a[j] for i,j in pairs])
        active=[h for h,row in enumerate(all_rows) if worst(row,y,s,seeds)<=0]
        d=all_rows[active]
        keys=[pairs[h] for h in active]
        # Every common plan must have quotas feasible for every row separately.
        q=[]
        for row in d:
            u,v=[profiles(row[y==c],s[y==c])[1] for c in (0,1)]
            from bisect import bisect_right
            q.append([bisect_right(v,-p) for p in u])
        qmin=min((i+int(j),i,int(j)) for i,j in enumerate(np.max(q,axis=0))
                 if j<=int(sum(s&(y==1)))) if q else (0,0,0)
        certificate={'active_rank_pairs':[[i+1,j+1] for i,j in keys],
                     'quota_bound':qmin[0],'quota_split':list(qmin[1:])}
        if k==1 or exclude_bytes or scope!='S3':
            bound,n0,n1=qmin
            priority=np.zeros_like(y,dtype=bool)
        else:
            # Ranks 2 vs 4 (2 vs 3 for order): drop free nonnegative normal terms.
            # Ranks 3 vs 6: delete t conflicting normals and all free anomalies.
            p,b=a[1]-a[2 if ordered else 3],a[2]-a[5]
            ns,ps=s&(y==0),s&(y==1)
            nn,np1=int(sum(y==0)),int(sum(y==1))
            base0,base1=nn-int(ns.sum()),np1-int(ps.sum())
            p0,p1=int(sum(p[y==0])),int(sum(p[y==1]))
            b0,b1=int(sum(b[y==0])),int(sum(b[y==1]))
            neg=ns&(p<0)
            conflict=neg&(b>0)
            u=int(conflict.sum())
            require(p0<0<p1 and b1<0<b0 and np.all(b[ps]>=0),'Mask sign conditions')
            require(u>0 and base0>0 and base1>0,'Missing support')
            delta=int(b[conflict].min())
            c0=(-p0*np1)//p1+1-base0-int(neg.sum())
            require(c0>0 and b0>u*delta,'Degenerate count bound')
            cert=[]
            for t in range(u+1):
                r0=c0+u-t
                r1=max(0,(-b1*(nn-t))//(b0-delta*t)+1-base1)
                cert.append(dict(t=t,normal=r0,anomalous=r1,total=r0+r1))
            certificate.update(class_sums=[[p0,p1],[b0,b1]],nonnegative_normal_minimum=c0,
                               conflict_ids=list(map(str,units[conflict])),delta=delta,bounds=cert)
            bound,n0,n1=min((x['total'],x['normal'],x['anomalous']) for x in cert)
            priority=neg&~conflict
        # A deterministic construction. Only the exact checks below establish
        # that this ordering attains the lower bound on the released instance.
        lock=np.zeros_like(s)
        for c,n in enumerate((n0,n1)):
            candidates=np.flatnonzero(s&(y==c))
            if not n:
                continue
            initial=set(result['top3']['proposals']) if ordered else set()
            order=sorted(candidates,key=lambda h:(int(str(units[h]) not in initial),int(priority[h]),-int(d[:,h].max()),
                                                  -int(d[:,h].sum()),str(units[h])))
            lock[order[:n]]=True
        margins={f'{i+1}>{j+1}':worst(row,y,s&~lock,seeds) for (i,j),row in zip(pairs,all_rows)}
        require(len(margins)==len(pairs) and min(margins.values())>0,'Failed cross-pair certificate')
        require(int(sum(lock))==bound and not (lock&~s).any(),'Incorrect cardinality')
        defeat=min((z for row in d if (z:=solve(y,s,row,seeds)['kappa']) is not None),default=None)
        if ordered:
            previous=set(result['top3']['proposals'])
            require(previous<=set(units[lock]),'Ordered list must extend the membership plan')
            allowed=s&~np.isin(units, list(previous))
            diff=a[1]-a[2]
            witness=np.zeros_like(s)
            for c in (0,1):
                idx=sorted(np.flatnonzero(allowed & (y==c)),key=lambda h:(-int(diff[h]),str(units[h])))
                total,n=int(diff[y==c].sum()),int((y==c).sum())
                _,j=min((F(total-z,n-j),j) for j,z in enumerate(accumulate(map(int,diff[idx]),initial=0)) if j<n)
                witness[idx[:j]]=True
            gap=sum(F(int(diff[(y==c)&~witness].sum()),int(sum((y==c)&~witness))) for c in (0,1))/(2*seeds)
            require(gap==worst(diff,y,allowed,seeds)<0,'Internal order witness')
            certificate.update(extra=sorted(set(map(str,units[lock]))-previous),
                               swap_2_3=dict(exclude=list(map(str,units[witness])),gap=str(gap)))
        certificate.update(minimum=bound,normal=n0,anomalous=n1,first_defeat=defeat,proposals=list(map(str,units[lock])),
                           exact_floors={key:str(v) for key,v in margins.items()})
        result[task]=certificate
    if exclude_bytes:
        result.update(removed=removed,test=len(units),candidates=int(s.sum()))
        return result
    if scope!='S3':
        return result
    from boundary_checks import first_loss, agreements, tolerance
    result['leader_witness']=first_loss(a,y,s,units,seeds,worst,result['top1']['first_defeat'])
    result['unanimity']=agreements(a,y,s,units,seeds,result,worst)
    result['tolerance']=tolerance(a,y,s,units,seeds,worst)
    # An alternative optimal membership list has a different extension cost.
    # Replace the unique +5 anomaly for 2 vs 3 with a free neutral anomaly.
    current=np.isin(units,result['top3']['proposals'])
    desired=np.isin(units,result['ordered3']['proposals'])
    delta=a[1]-a[2]
    out, = np.flatnonzero(s & (y==1) & (delta>0))
    require(current[out] and desired[out], 'Expected the unique positive candidate')
    for added in np.flatnonzero(s & ~current & (y==1) & (delta==0)):
        other=current.copy()
        other[out]=False
        other[added]=True
        tested=[worst(a[i]-a[j],y,s&~other,seeds) for i in range(3) for j in range(3,len(names))]
        if min(tested)>0:
            break
    else:
        raise ArithmeticError('No alternative shortlist found')
    singleton=np.zeros_like(s)
    singleton[out]=True
    swap=worst(delta,y,singleton,seeds)
    required_normal=min(v['normal'] for v in result['ordered3']['bounds']
                        if v['total']==result['ordered3']['minimum'])
    larger=[worst(a[i]-a[j],y,s&~(other|desired),seeds) for i in range(3) for j in range(i+1,len(names))]
    require(swap<0 and int((other & (y==1)).sum())+1+required_normal > result['ordered3']['minimum'],
            'No forced excess anomaly')
    require(min(larger)>0 and int((other|desired).sum())==result['ordered3']['minimum']+1,
            'Failed alternate extension')
    result['alternative']=dict(replace=str(units[out]),with_unit=str(units[added]),
        min_membership=str(min(tested)),single_gap_2_3=str(swap),min_ordered=str(min(larger)),
        confirmations_for_order=int((other|desired).sum()))
    result['tighter_screens']={key:calculate(root,scope=key) for key in ('S1','S2')}
    result['byte_sensitivity']=calculate(root,exclude_bytes=True)
    # Re-use the same simulated site match as the archived single-pair trace.
    trace=json.loads((root/'suite_cde_calculus/demo_trace_output.json').read_text())
    excluded=trace['act']['top_unit']
    keep=units!=excluded
    require(keep.sum()==len(y)-1 and excluded in result['top1']['proposals'],'Unexpected trace')
    y,s,units,a=y[keep],s[keep],units[keep],a[:,keep]
    revised=[ba(row) for row in a]
    order=sorted(range(len(names)),key=lambda h:-revised[h])
    require(order[0]==0 and revised[2]<revised[3],'Unexpected updated order')
    endangered=[]
    for j in range(1,len(names)):
        diff=a[0]-a[j]
        if worst(diff,y,s,seeds)<=0:
            endangered.append((j,solve(y,s,diff,seeds)))
    require(len(endangered)==1,'Expected one unresolved boundary comparison')
    j,sol=endangered[0]
    diff=a[0]-a[j]
    lock=np.zeros_like(s)
    for c,n in enumerate((sol['normal'],sol['anomalous'])):
        ids=sorted(np.flatnonzero(s&(y==c)),key=lambda h:(-int(diff[h]),str(units[h])))
        lock[ids[:n]]=True
    floors=[worst(a[0]-x,y,s&~lock,seeds) for x in a[1:]]
    require(min(floors)>0 and min(floors)==sol['floor'],'Revised leader plan')
    result['feedback']=dict(excluded=excluded,top_ranks=[i+1 for i in order[:3]],
                            updated_gap_3_4=str(revised[2]-revised[3]),
                            leader_confirmations=int(lock.sum()),proposals=list(map(str,units[lock])),
                            previous=str(sol['previous']),lower=str(min(floors)),rival=j+1,
                            floors=list(map(str,floors)))
    return result


if __name__=='__main__':
    result=calculate(data_root())
    Path(__file__).with_name('shortlist.json').write_text(json.dumps(result,indent=2)+'\n')
    for task in ('top1','top3','ordered3'):
        plan=result[task]
        print(task,plan['minimum'],min(map(F,plan['exact_floors'].values())))
