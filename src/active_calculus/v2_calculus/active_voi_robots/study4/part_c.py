from support import *
from itertools import combinations
import csv
RHO=float(os.environ.get("RHO","1"))
BA=allobs[:36];dv,_=arrays(BA)
lib=ctypes.CDLL(str(ROOT/'engine.so'));series=lib.ba_series
series.argtypes=[ctypes.c_int]*3+[I]*5+[D];series.restype=None
def replay():
    src=json.loads(gzip.decompress((CALCULUS/('active_voi_robots/study3_heterogeneous_robot_sim_'+str(RHO)+'.json.gz')).read_bytes()))
    sites=src['sites'];n=len(sites);index={u:i for i,u in enumerate(sites)}
    fold=RELEASE/'engine/inputs/evidence/revision_20261010/metadata'
    rec={r['unit']:r for r in csv.DictReader((fold/'reconstructed_units.csv').open())}
    raw={r['unit']:r for r in map(json.loads,(fold/'release_unit_availability.jsonl').open())}
    sc=np.array([src['scenes'].index(rec[u]['scene']) for u in sites]);pl=np.array([src['platforms'].index(rec[u]['platform']) for u in sites])
    seq=np.array([int(u.split('-')[-1]) for u in sites]);way=np.full(n,-1,'i');way[[index[units[i]] for i in ids]]=ids
    header=np.array([[f in raw[u]['sensor_types'] for f in src['sensor_families']] for u in sites]);suite=np.array(src['observed_platform_capabilities'])
    service=(1+suite@np.array([.8,.7,.5,1.4,.3]))[pl]+.65*(way>=0)
    factor=np.where(pl==0,RHO,1.); service*=factor
    missing=1-header.sum(1)/suite[pl].sum(1);home=[np.flatnonzero((sc==r)&(pl==r))[0] for r in (0,1)]
    def ground(seed):
        rng=np.random.default_rng(733100+seed);ok=np.ones((2,n),bool)
        for k,s in enumerate(rng.permutation(5)[:3]):
            el=np.flatnonzero(sc==s);sel=el[rng.random(len(el))<.018+.14*missing[el]]
            if not len(sel):sel=np.array([rng.choice(el)])
            ok[0,sel]=False
            if k<2:
                f=sel[rng.random(len(sel))<.4];ok[1,f if len(f) else sel[:1]]=False
        return ok
    refs={(d['seed'],d['retry']):d['total_cost'] for d in src['runs'] if d['policy']=='PACE-OpenLoop-NoPrune'}
    relative=[.05,.10,.15,.20,.25,.30,.40,.50,.60,.75,.90,1.]
    absolute=[1000,2000,3000,4000,5000,7500,10000,12500,15000]
    singleton=[(i,) for i in range(9)];triple=list(combinations(range(9),3));rows=[]
    pidx=[i for i,o in enumerate(BA) if o[:2] in pairs];flags=Counter()
    def edges(groups):
        return np.array([[(a,b) for a in g for b in range(9) if b not in g] for g in groups]).transpose(2,0,1)
    edges1,edges3=map(edges,(singleton,triple));pa,pb=np.array(allpairs).T-1
    for d in src['runs']:
        sd=d['seed'];retry=d['retry'];ref=refs[sd,retry];trace=np.array(d['visit_trace_robot_times_N_plus_site']);r,j=np.divmod(trace,n)
        N=len(j);ix=np.arange(N);assert np.array_equal(r,pl[j]);leg=np.zeros(N);clock=np.zeros(N);totals=[]
        for robot in (0,1):
            s=j[r==robot];last=np.r_[home[robot],s[:-1]];dist=np.minimum(1,abs(seq[s]-seq[last])/250)
            tr=np.where(sc[s]==sc[last],1+2*dist,10+abs(sc[s]-sc[last])+dist);tr=tr*factor[s];leg[r==robot]=tr+service[s];clock[r==robot]=np.cumsum(tr+service[s]);totals.append([tr.sum(),service[s].sum()])
        assert np.array_equal(np.lexsort((r,clock)),ix) and abs(clock[-1]-d['makespan'])<1e-7
        cost=np.r_[0,np.cumsum(leg)];err=abs(cost[-1]-d['total_cost']);assert err<1e-7 and np.max(abs(np.array(totals)-d['robot_cost']))<1e-7
        order=np.argsort(j,kind='stable');sj=j[order];start=np.maximum.accumulate(np.where(np.r_[True,sj[:-1]!=sj[1:]],ix,0));occ=np.empty_like(ix);occ[order]=ix-start
        succ=np.random.default_rng(490100+sd).random((32,n))[occ,j]>=retry
        assert (~succ).sum()==d['transient_failures'] and len(set(j[succ]))==succ.sum()
        audit=succ&(way[j]>=0);ar=way[j[audit]];dup=world('G3',sd);stidx=np.r_[0,np.cumsum(audit)]
        ends=np.empty((len(ar)+1,36,2));series(len(y),36,len(ar),y,dv,init(),np.ascontiguousarray(ar,'i'),dup.astype('i'),ends)
        truth=np.array([float(exact(o,1,pack(np.where(dup,-1,1)))) for o in BA]);assert np.all(ends[:,:,0]<=truth+1e-12) and np.all(ends[:,:,1]>=truth-1e-12)
        mark=np.zeros(N+1,'i');events=[];ok=ground(sd)
        for ss in range(5):
            successful=np.flatnonzero(succ&(sc[j]==ss))
            for mode in (0,1):
                fault=successful[~ok[mode,j[successful]]]
                if len(fault):ev=fault[0];ver=-1
                else:assert len(successful)==sum(sc==ss);ev=successful[-1];ver=1
                assert ver==(1 if ok[mode,sc==ss].all() else -1)
                mark[ev+1]+=1;events.append([int(ev+1),ss,mode,ver,int(j[ev])])
        assert sorted(events)==sorted(d['claim_events']);scene_pct=10*np.cumsum(mark)
        record=dict(seed=sd,retry=retry,policy=d['policy'],cost=float(cost[-1]),visits=N,ref_openloop_cost=ref,max_cost_error=err,epsilon={})
        for e in EPS:
            lo,hi=ends.transpose(2,0,1);win=lo>1e-12;lose=hi< -1e-12;tie=~win&~lose&(e>0)&(lo>=-e+1e-12)&(hi<=e-1e-12)
            assert np.all(~win|(truth>0)) and np.all(~lose|(truth<0)) and np.all(~tie|(abs(truth)<=e))
            ba=(win|lose|tie)[:,pidx].sum(1)*100/34
            g=np.zeros((len(ar)+1,9,9),bool);g[:,pa,pb]=lo>=-e+1e-12 if e else win;g[:,pb,pa]=-hi>=-e+1e-12 if e else lose
            actual=np.zeros((9,9));actual[pa,pb]=truth;actual[pb,pa]=-truth
            att=[];first={};verified=0
            for label,ids_,ed in [('top1',singleton,edges1),('top3',triple,edges3)]:
                a,b=ed;cert=g[:,a,b].all(2);trueok=(actual[a,b]>=-e).all(1) if e else (actual[a,b]>0).all(1)
                assert np.all(~cert|trueok);verified+=int(cert[stidx].sum());yes=cert.any(1)[stidx];att.append(yes*100)
                at=np.flatnonzero(yes)
                if len(at):
                    t=int(at[0]);first[label]=dict(visits=t,cost=float(cost[t]),sets=[[v+1 for v in ids_[ii]] for ii in np.flatnonzero(cert[stidx[t]])])
                else:first[label]=None
                if not e:flags[label+'_matches']+=int(first[label] is not None and first[label]['visits']==d['rank_events'][label])
            values=np.column_stack([*att,ba[stidx],scene_pct])
            def snap(b):
                return values[np.searchsorted(cost,b+1e-8,side='right')-1].tolist()
            def area(v):return float(np.dot(np.diff(np.minimum(cost,ref)),v[:-1])/ref+max(0,ref-cost[-1])*v[-1]/ref)
            record['epsilon'][str(e)]=dict(first=first,relative=[snap(b*ref) for b in relative],absolute=[snap(b) for b in absolute],BA_auc_pct=area(values[:,2]),scene_auc_pct=area(scene_pct),pair_state_checks=int((win|lose|tie)[stidx].sum()),rank_set_state_checks=verified,false=0)
        rows.append(record)
    flags.update(cost_matches=len(rows),chronology_matches=len(rows),claim_event_matches=len(rows))
    summaries=[]
    for (p,rt,e) in itertools.product(sorted({d['policy'] for d in rows}),(0.,.15,.30),list(map(str,EPS))):
        rr=[d for d in rows if (d['policy'],d['retry'])==(p,rt)];v=[d['epsilon'][e] for d in rr]
        summ=dict(policy=p,retry=rt,eps=float(e),total_cost=stats(d['cost'] for d in rr))
        for name,grid in [('relative',relative),('absolute',absolute)]:
            summ[name]=[[stats(x[name][h][k] for x in v) for k in range(4)] for h in range(len(grid))]
        for name in ('BA_auc_pct','scene_auc_pct'):summ[name]=stats(x[name] for x in v)
        for rank in ('top1','top3'):
            for name in ('cost','visits'):summ[rank+'_'+name]=stats(x['first'][rank][name] for x in v if x['first'][rank])
        summaries.append(summ)
    save(('part_c_anytime_robot_pareto_'+str(RHO)+'.json'),dict(relative=relative,absolute=absolute,columns=['Top1 seeds percent','Top3 seeds percent','34 BA certified percent','10 scene resolved percent'],cost='sum of completed travel and service, right-continuous; terminal state carried to paired open-loop horizon; AUC is mean percent, 0..100',top3='all insiders vs all outsiders one-sided eps margin on direct BA intervals; any qualifying 3-set',rows=rows,summaries=summaries,parity=dict(flags),false=0))
if __name__=='__main__':replay()
