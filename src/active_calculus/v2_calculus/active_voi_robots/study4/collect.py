from support import *

from collections import defaultdict
from part_a import specs,policies,objs
def collect_a():
    path=ROOT/'work/active';rows=[json.loads((path/f'{i:05d}.json').read_text()) for i,_ in enumerate(specs())];groups=defaultdict(list)
    for r in rows:groups[r['regime'],r['eps'],r['policy'],r['objective']].append(r)
    summary=[];by_target={}
    for (reg,e,p,t),rr in groups.items():
        v=dict(regime=reg,eps=e,policy=p,objective=t,replicates=len(rr))
        for k in rr[0]['events']:v[k]=stats(r['events'][k] for r in rr)
        for k in ('BA_auc','joint_auc'):v[k]=stats(r[k] for r in rr)
        v['initial']=rr[0]['initial'];assert all(r['initial']==v['initial'] for r in rr)
        v['latency_ms']=stats(x for r in rr for x in r['latency_ms'])
        v['final']={m:{label:stats(r['final'][m][label] for r in rr) for label in rr[0]['final'][m]} for m in rr[0]['final']}
        summary.append(v);d=by_target.setdefault((reg,e,p),dict(regime=reg,eps=e,policy=p))
        keys={'top1':['top1'],'BA':['BA90','BA100','BA_auc'],'joint':['joint90','joint100','joint_auc']}[t]
        for k in keys:d[k]=v[k]
        if t=='joint':d['initial_BA_Brier_F1']=v['initial']
        d[t+'_latency_ms']=v['latency_ms'];d[t+'_final']=v['final']
    check=Counter()
    for r in rows:check.update(r['rational'])
    output=dict(eps=EPS,models=models,unit_index=units,primary_pairs=pairs,obligation_index=[key(o) for o in allobs],S1=np.flatnonzero(masks['S1']).tolist(),S2=np.flatnonzero(masks['S2']).tolist(),S3=ids.tolist(),model_seeds=list(range(42,47)),policies=policies,
        design='Separate Top1, BA(34) and joint(102) target runs. Each ends at target completion or 383 audits. First-certified verdict is frozen for planning; final verdict freshly re-evaluated with strict priority. Direct eight-rival Top1. First audited unit at index 0. Trajectory curves contain t, BA, Brier, F1 only at changes. AUC trapezoids /383 including initial certified fraction, with terminal plateau for BA and joint. Excess minimax included at zero. Pair_issuance rows [t,obligation index,1|-1|2] where 2 means eps tie. Sample SD n=1 stored as 0 by convention.',
        initial_by_eps={str(e):next(v['initial'] for v in summary if v['eps']==e and v['objective']=='joint') for e in EPS},by_target=list(by_target.values()),summaries=summary,runs=rows,checks=dict(rational=check,pair_state_checks=sum(r['pair_state_checks'] for r in rows),top_state_checks=sum(r['top_state_checks'] for r in rows),false=sum(r['false'] for r in rows),states=sum(len(r['audits'])+1 for r in rows)))
    save('part_a_eps_active_certification.json',output)

if __name__=='__main__':
    collect_a()
