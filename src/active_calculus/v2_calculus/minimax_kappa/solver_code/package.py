import json,sys,collections,itertools,platform,hashlib
from pathlib import Path
import numpy as np
from analyze import status
from prepare import read
from solvers import linear
def get(f):return json.loads(Path(f).read_text())
def put(f,d):Path(f).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False))
metrics=['BA','Brier','F1','AUROC']
def ladders(d,scope,metric,rgb):
    nodes=[m for m in d['models'] if not rgb or not m.startswith('Leaked')]
    edges=set();counts=collections.Counter();samples=[]
    for p in d['pairs']:
        if rgb and not p['rgb']:continue
        r=p['exclusion'][scope][metric];c=p['bootstrap'][metric];sig=c[0]*c[1]>0
        counts['pairs']+=1
        if r['baseline']==0 or r.get('kappa') is None:counts['tie']+=1;continue
        l,h=r['kappa'];counts['sig']+=sig
        if h is not None:
            counts['possible_flip']+=1;counts['sig_and_witness']+=sig
            for k in [5,10]:counts['within_'+str(k)]+=h<=k
            if sig:samples.append([h,p['a'],p['b'],c])
        elif l is None:counts['no_flip']+=1;counts['sig_and_no_flip']+=sig
        else:counts['unresolved_flip']+=1
        if l!=h:counts['inexact_kappa']+=1
        t=r['budgets'][str(len(d['sets'][scope]))]['outer'];strict=t[0]>1e-12 or t[1]<-1e-12
        if strict:
            counts['strict']+=1;a,b=p['a'],p['b']
            if (metric=='Brier')==(r['baseline']>0):a,b=b,a
            edges.add((a,b))
    reach=set(edges)
    for v in nodes:
        reach|={(a,b) for a,i in reach for j,b in reach if i==j==v}
    assert not any((n,n) in reach for n in nodes)
    covers=sorted((a,b) for a,b in reach if not any((a,x) in reach and (x,b) in reach for x in nodes))
    return dict(counts=dict(counts),nodes=nodes,strict_direct=sorted(edges),certified_transitive_closure=sorted(reach),hasse_covers=covers,significant_with_witness=sorted(samples))
def package():
    d=get('inspec_anchored.json');last=get('auc_completion.json')
    for p in d['pairs']:
        if [p['a'],p['b']]==[last['a'],last['b']]:
            r=p['exclusion']['all']['AUROC'];status(r,[last['kappa']]*2);r['exact_closure']=last
    updates={(x['a'],x['b']):x for x in get('neutral_merge.json')}
    for p in d['pairs']:
        if (p['a'],p['b']) in updates:
            x=updates[p['a'],p['b']];z=p['merge']['cos97']['F1'];status(z,x['kappa']);z['neutral_state_certificate']=x
    assert len(d['pairs'])==43 and sum(p['rgb'] for p in d['pairs'])==34
    def band_update(ds,obj):
        by_pair={(v['a'],v['b']):v for v in list(obj['single_models'].values())+obj['pairs']}
        for a,b,sk,outer,att in get(ds+'_bands.json'):
            v=by_pair[a,b]['exclusion'][sk]['F1']['budgets'][str(len(obj['sets'][sk]))]
            v.update(outer=outer,attained=att)
    from precise import tables
    tables('inspec',d)
    band_update('inspec',d)
    d['dominance']={sc:{m:{stratum:ladders(d,sc,m,stratum=='rgb') for stratum in ('all','rgb')} for m in metrics} for sc in d['sets']}
    d['top_BA_RGB']=get('top.json')
    d['rankings']={s:{k:sorted(v,key=lambda m:v[m][k] if k=='Brier' else -v[m][k]) for k in metrics+['AP']} for s,v in {'official':d['baseline'],**d['collapse']}.items()}
    d['definitions']=dict(seed_order=[42,43,44,45,46],positive='anomaly',score='mean of available RGB view probabilities by release unit; threshold >= 0.5; arithmetic mean of separate seed metrics',gap='raw A minus B; Brier loss lower is better',suspects='any SAME raw-byte-distinct train/test image pair qualifies. S1 cos>=.99 and dHash<=6, S2 cos>=.97 and dHash<=6, S3 cos>=.97, all unrestricted',budget='at most B decisions; class-preserving for deletion',kappa='first strict sign reversal; directed tolerance 1e-12; [lo,hi], null endpoint means infinity; baseline tie means undefined',bounds='outer encloses all worlds, attained are achievable objective endpoints, exact when endpoints agree within evaluation precision. Additional kappa proofs can sharpen sign without sharpening all endpoints.',merge='one whole nontrivial same-class connected component per decision. Component contributes one total unit of weight spread uniformly; F1 uses weighted confusion, rank metrics compare weighted source scores (0.5 ties).',missing='append 0..171 previously unseen test units; common label and IDs, arbitrary independent model endpoint predictions. all_normal fixes y=0. 171 actual missing images are training normals. No observed test omissions assumed.',bootstrap='2000 ordinary IID release-ID multinomial resamples with replacement, shared across models and seeds, fixed fitted seeds, percentile 95%, PCG64 seed 20261202, pointwise. No class stratification.',curves='The certified_curves archives contain [a,b,threat,scope,metric,outer,attained]. Null attained means equal to outer. Records combine direct evaluations, later certificates and budget monotonicity. See solver_code/REPRODUCE.md.')
    d['runtime']=get('runtime.json');put('exp_inspecsafe_kappa_landscape.json',d)
    iad={ds:get(ds+'_anchored.json') for ds in ['MPDD','AeBAD']}
    for ds,val in iad.items():
        assert len(val['pairs'])==10
        tables(ds,val)
        band_update(ds,val)
    z=iad['AeBAD']['pairs'][-1]['exclusion']['all']['F1']
    closure=get('aebad_closure.json');l,h=closure['kappa']
    filtered=get('aebad_filtered.json') if Path('aebad_filtered.json').is_file() else []
    if Path('aebad_fixing.json').is_file():filtered+=get('aebad_fixing.json')
    for row in filtered:
        if row['decision'] is True:l=max(l,row['B']+1)
        if row['decision'] is False:h=min(h,row['B'])
    assert l<=h;status(z,[l,h]);z['final_search']={'unfiltered':closure,'filtered':filtered}
    put('exp_mpdd_aebad_kappa.json',dict(definitions=d['definitions'],datasets=iad))
    z=get('exp_minimax_verification.json');z['additional_world_checks']=get('extra_gate.json');z['endpoint_relaxation_checks']=get('endpoint_gate.json');z['integer_linear_kappa_check']=get('integer_linear_gate.json');put('exp_minimax_verification.json',z)
if __name__=='__main__':
    # Only the R1 build is a publication entry point. The historical assembly
    # function above documents the checkpoint inputs used by legacy_tables.
    import rebuild_round1
    rebuild_round1.main()


