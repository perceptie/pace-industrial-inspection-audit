from study1 import *
from study3 import SCHED,SCENES,ROBOTS,FAMILIES,sites,idx,metadata,ground,scene,plat,service,travel,home,Rank,suite,ledger
import highspy,sys,subprocess,os,platform
from collections import defaultdict
def stats(vals):
    vals=[x for x in vals if x is not None]
    if not vals:return None
    x=np.asarray(vals)
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else 0.,median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)),min=float(x.min()),max=float(x.max()))
def ingest1():
    rec=[]
    for rg,sd,p,obj in specifications():
        v=json.loads((ROOT/'s1runs'/f'{rg}_{sd}_{p}_{obj}.json').read_text());rec.append(v)
        ids_a=v['audits'];assert len(set(ids_a))==len(ids_a)==len(v['per_step_ms']) and set(ids_a)<=set(ids)
        assert set(v['oracle_duplicates'])==set(np.flatnonzero(world(rg,sd)))
        c=v['certified_curve'];assert len(c)==len(ids_a)+1
        v['observed_curve_steps']=len(c);v['certified_curve']=c+[c[-1]]*(384-len(c));assert len(v['certified_curve'])==384
        for k,col,th in [('BA90',0,31),('BA100',0,34),('joint90',1,92),('joint100',1,102)]:
            t=next((i for i,x in enumerate(c) if x[col] is not None and x[col]>=th),None);assert v['events'][k]==t
        assert all(x[0]<=z[0] and (x[1] is None or x[1]<=z[1]) for x,z in zip(c,c[1:]))
    summary=[]
    for rg,p,t in itertools.product(('G1','G2','G3','G4'),POLICIES,TASKS):
        rr=[v for v in rec if (v['regime'],v['policy'],v['objective'])==(rg,p,t)]
        summary.append(dict(regime=rg,policy=p,objective=t,**{k:stats(v['events'][k] for v in rr) for k in rr[0]['events']},
                    auc_BA=stats(v['auc_BA'] for v in rr),auc_joint=stats(v['auc_joint'] for v in rr),latency_ms=stats(x for v in rr for x in v['per_step_ms'])))
    save('study1_active_certification.json',dict(schema='Each audit index references units. certified_curve[t] lists direct RGB BA and joint strict certifications after t audits; plateau filled after completion. Certification events contain t, pair key, sign, lower, upper. Signs positive when the first model is better, including negative Brier. Rank uses all 36 RGB pairs and transitive closure. Objective top1 falls back to cross-model BA after the winner is certified.',units=units,models=models,model_fit_seeds=list(range(42,47)),cosine=cos.tolist(),S1=np.flatnonzero(masks['S1']).tolist(),S2=np.flatnonzero(masks['S2']).tolist(),S3=ids.tolist(),metrics=METRICS,rgb_pairs=pairs,initial_intervals={key(k):v.tolist() for k,v in official.items()},summaries=summary,runs=rec,sign_checks=sum(v['sign_checks'] for v in rec),interval_truth_checks=sum(v['interval_truth_checks'] for v in rec),executed_audits=sum(len(v['audits']) for v in rec),evaluated_states=sum(v['observed_curve_steps'] for v in rec),false_certifications=sum(v['false'] for v in rec)))
def validate3(v):
    seed=v['seed'];n=len(sites);ok,dup=ground(seed);encoded=np.array(v['visit_trace_robot_times_N_plus_site'])
    j=encoded%n;r=encoded//n
    assert np.array_equal(r,plat[j]) and len(j)==v['visits']==len(v['per_visit_ms'])
    expected_visit=0.
    for b in range(2):
        a=j[r==b];cost=travel(np.r_[home[b],a[:-1]],a).sum();assert abs(cost-v['robot_cost'][b][0])<1e-7
        assert abs(service[a].sum()-v['robot_cost'][b][1])<1e-7
    order=np.argsort(j,kind='stable');sortedj=j[order];ix=np.arange(len(j));start=np.maximum.accumulate(np.where(np.r_[True,sortedj[:-1]!=sortedj[1:]],ix,0));occ=np.empty(len(j),int);occ[order]=ix-start
    tape=np.random.default_rng(490100+seed).random((32,n));success=tape[occ,j]>=v['retry']
    assert sum(~success)==v['transient_failures'] and len(np.unique(j[success]))==sum(success)
    for t,s,m,ver,site in v['claim_events']:
        ss=(scene[j]==s)&success
        assert j[t-1]==site and ver==v['scene_verdicts'][m][s] and ver==(1 if ok[m,scene==s].all() else -1)
        if ver<0:assert np.flatnonzero(ss & ~ok[m,j])[0]+1==t
        else:assert ss[:t].sum()==sum(scene==s) and ss[:t-1].sum()==sum(scene==s)-1
    assert len(v['claim_events'])==10
    lookup={idx[units[k]]:k for k in ids}
    for name,t in v['rank_events'].items():
        for stop,expected in ((t,True),(t-1,False)):
            st=init()
            for site in j[:stop][success[:stop]]:
                if site in lookup:
                    k=lookup[site];st[k]=-1 if dup[k] else 1
            cert={o:s for o in obs_all if o[2]=='BA' and (s:=sign(eng[o].solve(st)[0]))}
            _,top,three=graph(cert);assert bool(len(top if name=='top1' else three))==expected
    assert 0<=v['first_sufficient_cost']<=v['total_cost']+1e-7
def ingest3():
    policies=[*SCHED,'PACE-ClosedLoop-NoRankVoI']
    rec=[];summary=[];abl=[]
    for seed,rt,p in itertools.product(range(20),[0.,.15,.30],policies):
        v=json.loads((ROOT/('s3runs_'+os.environ['RHO'])/f'{seed}_{rt}_{p}.json').read_text());validate3(v);rec.append(v)
    for rt,p in itertools.product([0.,.15,.30],policies):
        rr=[v for v in rec if v['retry']==rt and v['policy']==p]
        ref=[v for v in rec if v['retry']==rt and v['policy']==SCHED[0]]
        vals={k:stats(v[k] for v in rr) for k in ['travel','acquisition','total_cost','visits','transient_failures','first_sufficient_cost','first_sufficient_committed_visits','makespan','offline_route_ms','setup_ms']}
        vals.update(latency_ms=stats(x for v in rr for x in v['per_visit_ms']),mean_paired_percent_saved_by_closed=stats(100*(1-a['total_cost']/b['total_cost']) for a,b in zip(ref,rr)),ratio_of_mean_costs_percent_saved_by_closed=100*(1-np.mean([a['total_cost'] for a in ref])/np.mean([b['total_cost'] for b in rr])),top1_visit=stats(v['rank_events']['top1'] for v in rr),top3_visit=stats(v['rank_events']['top3'] for v in rr))
        summary.append(dict(retry=rt,policy=p,**vals))
    for rt in [0.,.15,.30]:
        m={k:np.array([v['total_cost'] for v in rec if v['policy']==k and v['retry']==rt]) for k in policies}
        delta={'initial_provenance_route_vs_nearest':m[SCHED[2]]-m[SCHED[1]],'immediate_universal_pruning_fixed_route':m[SCHED[1]]-m[SCHED[4]],'adaptive_remaining_gain_vs_static_prune':m[SCHED[4]]-m[SCHED[0]],'joint_closed_vs_nearest':m[SCHED[2]]-m[SCHED[0]],'rank_voi_matched_closed_loop':m[policies[-1]]-m[SCHED[0]],'dynamic_scene_pruning_and_completion_vs_adaptive_no_scene_prune':m[SCHED[5]]-m[SCHED[0]]}
        assert np.allclose(sum(list(delta.values())[:3]),delta['joint_closed_vs_nearest'])
        abl.append(dict(retry=rt,paired_differences={k:dict(**stats(d),by_seed=d.tolist()) for k,d in delta.items()}))
    save('study3_heterogeneous_robot_sim_'+os.environ['RHO']+'.json',dict(sites=sites,scenes=SCENES,platforms=ROBOTS,sensor_families=FAMILIES,observed_platform_capabilities=suite.astype(int).tolist(),decoded_rgb_ledger_unique=len(ledger),full_release_units=len(sites),header_only_unknown=2233,missing=1001,metadata=metadata(),required_schedulers=SCHED[:4],ablations=policies[4:],summaries=summary,attribution=abl,runs=rec,simulation_only=True,feedback_model='FULL_SYNC tests fresh acquisition across the platform suite. PAIRED_SENSOR tests fresh Visible+Log. True worlds use two fully reacquirable scenes, one scene where only the pair can be completely reacquired, and two scenes with persistent failure in both claims. Per-site transient draws are shared across policies. Historic payload synchronization remains unobserved.',verified_execution_traces=len(rec),false_certifications=sum(v['false'] for v in rec),checked_new_signs_and_scene_verdicts=sum(v['sign_checks'] for v in rec)))
if __name__=='__main__':
    if sys.argv[1]=='s1':ingest1()
    else:ingest3()

