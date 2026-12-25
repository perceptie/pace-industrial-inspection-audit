from common import *
from study1 import graph,world
import csv,heapq
from collections import Counter,deque
from functools import lru_cache
SCENES=['coal_conveyor','metallurgy','oil_chemical','power','tunnel']
ROBOTS=['SuspendedRail','Wheeled']
FAMILIES=['visible_video','infrared_video','audio','point_cloud_bag','sensor_log']
SCHED=['PACE-VoI-ClosedLoop','PACE-OpenLoop-NoPrune','Nearest-Neighbor-Patrol','Random-Feasible','PACE-Static-Prune','PACE-Adaptive-NoScenePrune']
meta=RELEASE/'engine/inputs/evidence/revision_20261010/metadata'
records={r['unit']:r for r in map(json.loads,(meta/'release_unit_availability.jsonl').open())}
recon={r['unit']:r for r in csv.DictReader((meta/'reconstructed_units.csv').open())}
ledger={r['unit']:r for r in map(json.loads,(RELEASE/'vision/data/inspec_ledger.jsonl').open())}
audit=next(r for r in json.loads((RELEASE/'engine/results/exp1_ecosystem_audit.json').read_text())['releases'] if r['release']=='InspecSafe-V1')
assert set(records)==set(recon) and set(ledger)<=set(recon) and len(records)==audit['units']==3234
for k,r in ledger.items():assert all(recon[k][f]==r[f] for f in ('scene','platform','split'))
for f,h in audit['source_hashes'].items():
    if f.endswith(('reconstructed_units.csv','release_unit_availability.jsonl')):assert hashlib.sha256((RELEASE/'engine'/f).read_bytes()).hexdigest()==h
sites=sorted(records);idx={u:i for i,u in enumerate(sites)};n=len(sites)
scene=np.array([SCENES.index(recon[u]['scene']) for u in sites]);plat=np.array([ROBOTS.index(recon[u]['platform']) for u in sites]);serial=np.array([int(u.split('-')[-1]) for u in sites])
header=np.array([[f in records[u]['sensor_types'] for f in FAMILIES] for u in sites])
present=header.any(1);assert (~present).sum()==audit['no_sensor_header_units']==1001 and present.sum()==2233
assert all(records[u]['synchronized'] is None and records[u]['payload_validated'] is None for u in sites)
for row in audit['sensor_header_coverage']:
    if row['split']!='pooled' or row['header_family'] not in FAMILIES:continue
    ids_label=np.array([records[u]['label']==row['label'] for u in sites])
    assert int(header[ids_label,FAMILIES.index(row['header_family'])].sum())==int(row['matched_unique_units'])
suite=np.stack([header[plat==r].any(0) for r in range(2)])
costsensor=1.0+suite@np.array([.8,.7,.5,1.4,.3])
missing=1-header.sum(1)/suite[plat].sum(1)
way=np.full(n,-1,int);way[[idx[units[i]] for i in ids]]=ids
sus_site=way>=0
RHO=float(os.environ.get('RHO','1')); factors=np.where(plat==0,RHO,1.);service=(costsensor[plat]+.65*sus_site)*factors
initial_risk=.015+.14*missing+.23*~present
sizes=np.bincount(scene,minlength=5)
home=[int(np.flatnonzero((scene==k)&(plat==k))[0]) for k in range(2)]
def travel(last,j):
    same=scene[j]==scene[last]
    distance=np.minimum(1,abs(serial[j]-serial[last])/250)
    return factors[j]*np.where(same,1+2*distance,10+abs(scene[j]-scene[last])+distance)
def ground(seed):
    rng=np.random.default_rng(733100+seed);ok=np.ones((2,n),bool)
    # Two fully reacquirable scenes. Of the other three, one preserves the pair.
    broken=rng.permutation(5)[:3]
    for k,s in enumerate(broken):
        eligible=np.flatnonzero(scene==s);sel=eligible[rng.random(len(eligible))<.018+.14*missing[eligible]]
        if not len(sel):sel=np.array([rng.choice(eligible)])
        ok[0,sel]=False
        if k<2:
            pairfail=sel[rng.random(len(sel))<.40]
            if not len(pairfail):pairfail=sel[:1]
            ok[1,pairfail]=False
    return ok,world('G3',seed)
class Rank:
    def __init__(self,dup):
        self.state=init();self.dup=dup;self.signs={};self.active=[(i,j,'BA') for i,j in allpairs]
        self.truth={o:eng[o].truth(~dup) for o in self.active}
        self.checks=0;self.update(True)
    def update(self,policy):
        rem=[];self.values=np.zeros(len(y));info={}
        for o in self.active:
            z,_,ch=eng[o].solve(self.state,policy)
            assert z[0]-1e-11<=self.truth[o]<=z[1]+1e-11
            sg=sign(z)
            if sg:
                self.signs[o]=sg;assert self.truth[o]*sg>0;self.checks+=1
            else:rem.append(o);info[o]=(z,ch)
        self.active=rem;possible,t,three=graph(self.signs)
        self.top=list(map(int,t));self.three=list(map(int,three));self.done=bool(self.top and self.three)
        if self.top:assert all(self.truth[min(self.top[0],b),max(self.top[0],b),'BA']*(1 if self.top[0]<b else -1)>0 for b in rgb if b!=self.top[0])
        if self.three:assert all(self.truth[min(a,b),max(a,b),'BA']*(1 if a<b else -1)>0 for a in self.three for b in rgb if b not in self.three)
        if policy and not self.done:
            # Prospective top-three contenders have fewer than three certified superiors.
            above=Counter(b if v>0 else a for (a,b,m),v in self.signs.items())
            for o,(z,ch) in info.items():
                if min(above[o[0]],above[o[1]])>=3:continue
                gain=(z[1]-z[0])-(ch[:,1]-ch[:,0])
                self.values+=((1-prior)*gain[0]+prior*gain[1])/max(1e-12,z[1]-z[0])*(2 if o[0] in possible or o[1] in possible else 1)
    def visit(self,i,policy):
        if self.done or i<0:return False
        self.state[i]=-1 if self.dup[i] else 1
        self.update(policy)
        return True
def leverage(rank):
    v=np.zeros(n);v[sus_site]=np.maximum(0,rank.values[way[sus_site]])
    return v
@lru_cache(maxsize=24)
def routes(kind,seed):
    tic=perf_counter();rk=Rank(np.zeros(len(y),bool));v=leverage(rk);rows=[]
    rng=np.random.default_rng(814000+seed)
    for r in range(2):
        avail=np.flatnonzero(plat==r);last=home[r];order=[]
        if kind=='random':order=rng.permutation(avail).tolist()
        else:
            while len(avail):
                tr=travel(last,avail)
                if kind=='near':k=np.argmin(tr)
                else:k=np.argmax((2*initial_risk[avail]+13*v[avail]+2/sizes[scene[avail]])/(tr+service[avail]))
                last=int(avail[k]);order.append(last);avail=np.delete(avail,k)
        rows.append(order)
    return rows,(perf_counter()-tic)*1000
def simulation(seed,retry,policy):
    tic=perf_counter();ok,dup=ground(seed);rank=Rank(dup);v=leverage(rank);initial=v.copy()
    fulltruth=np.stack([ok[:,scene==s].all(1) for s in range(5)],axis=1)
    truth_states=fulltruth.astype(int)*2-1
    known=np.zeros((2,5),dtype=int);remain=np.tile(sizes,(2,1));good=np.zeros(n,bool)
    attempts=np.zeros(n,'i');busy=np.zeros(n,bool);last=home.copy();fleet_cost=np.zeros((2,2));visitcount=[0,0]
    ablate_rank=policy=='PACE-ClosedLoop-NoRankVoI'
    adaptive=policy in (SCHED[0],SCHED[5]) or ablate_rank;prune=policy in (SCHED[0],SCHED[4]) or ablate_rank
    kind='near' if policy==SCHED[2] else 'random' if policy==SCHED[3] else 'pace'
    offline_ms=0
    if not adaptive:
        order,offline_ms=routes(kind,seed if kind=='random' else 0);queue=[deque(vv) for vv in order]
    ss=scene;seen=[];lat=[];settlements=[];when={};hist=[]
    certified_cost=None;certified_visits=None;false_checks=0
    setup_ms=(perf_counter()-tic)*1000
    # A keyed, site-specific retry tape couples all schedulers and retry levels.
    # Independent uniform(0,1) draws indexed by site and attempt number.
    tape=np.random.default_rng(490100+seed).random((32,n))
    def demand(j):
        return ((known[:,ss[j]]==0).any(0) | (sus_site[j]& (not rank.done if adaptive else True))) if prune else np.ones_like(j,dtype=bool)
    def dispatch(r,now):
        start=perf_counter();site=None
        if adaptive:
            avail=np.flatnonzero((plat==r)&~busy&~good)
            if len(avail):
                avail=avail[demand(avail)]
            if len(avail):
                tr=travel(last[r],avail);s=scene[avail]
                active=(known[:,s]==0) if prune else np.ones((2,len(s)),bool)
                u=(initial_risk[avail]*active.sum(0)+(active/np.maximum(1,remain[:,s])).sum(0)+13*(v[avail] if not rank.done and not ablate_rank else 0))
                k=np.argmax(u/(tr+service[avail]));site=int(avail[k]);travel_cost=float(tr[k])
        else:
            q=queue[r]
            while q:
                candidate=q.popleft()
                if not prune or (known[:,scene[candidate]]==0).any() or sus_site[candidate]:site=candidate;break
            if site is not None:travel_cost=float(travel(last[r],site))
        if site is not None:
            t=travel_cost+service[site]
            heapq.heappush(hist,(now+t,r,site,travel_cost));busy[site]=True;last[r]=site
        return (perf_counter()-start)*1000
    initial_dispatch_ms=sum(dispatch(r,0) for r in range(2))
    while hist:
        finish,r,j,tr=heapq.heappop(hist);start=perf_counter()
        busy[j]=False;attempt=int(attempts[j]);attempts[j]+=1
        assert attempt<len(tape)
        succ=tape[attempt,j]>=retry
        visitcount[r]+=1;fleet_cost[r]+=[tr,service[j]]
        if succ:
            good[j]=True;s=int(ss[j])
            for m in (0,1):
                if known[m,s]:continue
                remain[m,s]-=1
                decision=(-1 if not ok[m,j] else 1 if remain[m,s]==0 else 0)
                if decision:
                    known[m,s]=decision;assert decision==truth_states[m,s];false_checks+=1
                    settlements.append([sum(visitcount),s,m,decision,int(j)])
            if rank.visit(way[j],adaptive):
                if adaptive:v=leverage(rank)
            if rank.top:when.setdefault('top1',sum(visitcount))
            if rank.three:when.setdefault('top3',sum(visitcount))
        elif not adaptive:queue[r].append(j)
        nowdone=bool(known.all() and rank.done)
        if nowdone and certified_cost is None:
            # Include the complete cost of already committed concurrent visits.
            certified_cost=float(fleet_cost.sum()+sum(h[3]+service[h[2]] for h in hist))
            certified_visits=sum(visitcount)+len(hist)
        update_ms=(perf_counter()-start)*1000
        # The closed-loop policy stops once its mission is certified. Fixed no-prune
        # baselines finish their initial plan. All provide the common stopping checkpoint.
        plan_ms=0 if (nowdone and (policy==SCHED[0] or ablate_rank)) else dispatch(r,finish)
        lat.append(round(update_ms+plan_ms,5));seen.append(r*n+j)
    assert np.array_equal(known,truth_states) and rank.done and certified_cost is not None
    return dict(seed=seed,retry=retry,policy=policy,travel=float(fleet_cost[:,0].sum()),acquisition=float(fleet_cost[:,1].sum()),total_cost=float(fleet_cost.sum()),robot_cost=fleet_cost.tolist(),visits=sum(visitcount),robot_visits=visitcount,transient_failures=int(attempts.sum()-good.sum()),unique_visits=int(good.sum()),first_sufficient_cost=certified_cost,first_sufficient_committed_visits=certified_visits,makespan=float(finish),scene_verdicts=known.tolist(),claim_events=settlements,rank_events=when,top1=rank.top,top3=rank.three,sign_checks=rank.checks+false_checks,false=0,per_visit_ms=lat,initial_online_ms=initial_dispatch_ms,setup_ms=setup_ms,offline_route_ms=offline_ms,visit_trace_robot_times_N_plus_site=seen)
def metadata():
    out=[]
    for s,name in enumerate(SCENES):
        for r,p in enumerate(ROBOTS):
            mask=(scene==s)&(plat==r);cnt=int(mask.sum());counts=header[mask].sum(0)
            out.append(dict(scene=name,platform=p,units=cnt,decoded_ledger_units=sum(u in ledger for u,k in zip(sites,mask) if k),header_counts=counts.tolist(),header_rates=(counts/cnt).tolist() if cnt else [None]*5,missing=int(sum(mask&~present)),header_unknown=int(sum(mask&present))))
    return out
def main():
    dd=ROOT/('s3runs_'+str(RHO));dd.mkdir(exist_ok=True)
    for seed in [int(os.environ['ROBOT_SEED'])]:
        for retry in [0.,.15,.30]:
            for p in [*SCHED,'PACE-ClosedLoop-NoRankVoI']:
                path=dd/f'{seed}_{retry}_{p}.json'
                if not path.exists():save(path,simulation(seed,retry,p))
        print('seed',seed,flush=True)
if __name__=='__main__':main()

