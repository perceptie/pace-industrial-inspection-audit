from common import *
import argparse,os,platform
from collections import Counter
try:
    from numpy import trapezoid
except ImportError:  # NumPy 1.x
    from numpy import trapz as trapezoid

POLICIES=['PACE-VoI-Minimax','PACE-VoI-Expected','PACE-WitnessFreq','Similarity-Greedy','Uncertainty-Sampling','Random']
TASKS=['top1','BA','joint']
obs_all=list(eng)
official={o:eng[o].solve(init())[0] for o in obs_all}
width={o:max(np.ptp(z),1e-12) for o,z in official.items()}
# Agreement among hard decisions of 9 RGB models, averaged over their seeds.
votes=hard[rgb].mean((0,1))
entropy=-(votes*np.log(np.clip(votes,1e-15,1))+(1-votes)*np.log(np.clip(1-votes,1e-15,1)))
def world(reg,seed):
    rng=np.random.default_rng(616100+seed);dup=np.zeros(len(y),bool)
    if reg in ('G1','G2'):return masks['S1' if reg=='G1' else 'S2'].copy()
    if reg=='G3':dup[ids]=rng.random(len(ids))<prior[ids]
    else:dup[rng.choice(ids,size=(len(ids)+1)//2,replace=False)]=True
    return dup
def graph(cert):
    beat=np.eye(len(rgb),dtype=bool)
    for (a,b,m),v in cert.items():
        if m=='BA':
            if v<0:a,b=b,a
            beat[a-1,b-1]=True
    # Sound transitive closure for ranking only. Pair counts are direct.
    for k in range(len(rgb)):beat|=beat[:,k,None]&beat[k]
    assert int(np.sum(beat & beat.T))==len(rgb)
    possible=np.flatnonzero(beat.sum(0)==1)+1
    top=np.flatnonzero(beat.sum(1)==len(rgb))+1
    three=np.flatnonzero(beat.sum(1)>=len(rgb)-2)+1
    if len(three)!=3:three=[]
    return possible,top,three
def step_run(reg,seed,policy,objective):
    state=init();dup=world(reg,seed)
    observations=[o for o in obs_all if objective=='joint' or o[2]=='BA']
    truth={o:eng[o].truth(~dup) for o in observations}
    rng=np.random.default_rng(861400+seed);rand=rng.random(len(y))
    cert={o:sign(official[o]) for o in observations if sign(official[o])}
    initial=dict(cert);newcert=[];sequence=[];lat=[];counts=[];events={};checks=0;contain=0
    last_choice=None;last_pairbounds=None
    # All 36 BA comparisons support ranking; 34 predeclared cross-model edges are scored.
    moving=[o for o in observations if o not in cert]
    for t in range(len(ids)+1):
        start=perf_counter()
        intervals={};witness={};extras={};active=[]
        # Actual state evaluation is part of per-audit latency. Selective all-candidate
        # evaluation below reuses the same state and never uses the hidden oracle.
        for o in moving:
            if t==0:z=official[o]
            else:
                z,wi,_=eng[o].solve(state)
                witness[o]=wi
                if last_pairbounds is not None and o in last_pairbounds:
                    ex=last_pairbounds[o][int(dup[last_choice]),:,last_choice]
                    assert np.max(abs(z-ex))<2e-11
            assert z[0]-2e-11<=truth[o]<=z[1]+2e-11;contain+=1
            s=sign(z);intervals[o]=z
            if s:
                cert[o]=s;newcert.append([t,key(o),s,*z])
            else:active.append(o)
        moving=active
        assert all(v*truth[o]>0 for o,v in cert.items());checks+=len(cert)
        possible,top,three=graph(cert)
        ba=sum((a,b,'BA') in cert for a,b in pairs)
        joint=sum((a,b,m) in cert for a,b in pairs for m in METRICS) if objective=='joint' else None
        counts.append([ba,joint]); 
        for k,ok in [('top1',len(top)>0),('top3',len(three)==3),('BA90',ba>=31),('BA100',ba==34),('joint90',joint is not None and joint>=92),('joint100',joint==102)]:
            if ok:events.setdefault(k,t)
        if len(top):
            assert all(eng[min(top[0],b),max(top[0],b),'BA'].truth(~dup)*(1 if top[0]<b else -1)>0 for b in rgb if b!=top[0]) if events['top1']==t else True
        if len(three) and events['top3']==t:
            assert all(truth[min(a,b),max(a,b),'BA']*(1 if a<b else -1)>0 for a in three for b in rgb if b not in three)
        if t==len(ids) or not moving: 
            terminal_ms=(perf_counter()-start)*1000;break
        focus=[o for o in moving if o[:2] in pairs]
        if objective=='top1' and not len(top):
            focus=[o for o in moving if o[2]=='BA' and (o[0] in possible or o[1] in possible)]
        if not focus:focus=moving
        score=np.zeros(len(y));choices=state==0;last_pairbounds=None
        if policy.startswith('PACE-VoI'):
            gain=np.zeros((2,len(y)))
            for o in focus:
                z,_,child=eng[o].solve(state,True);extras[o]=child
                shrink=(z[1]-z[0]-(child[:,1]-child[:,0]))/width[o]
                assert shrink[:,choices].min()>-1e-8
                gain+=shrink
            score=gain.min(0) if policy.endswith('Minimax') else (1-prior)*gain[0]+prior*gain[1]
            last_pairbounds=extras
        elif policy=='PACE-WitnessFreq':
            for o in focus:
                wi=witness[o] if o in witness else eng[o].solve(state)[1]
                score+=wi[0 if eng[o].truth(state>=0)>=0 else 1]
        elif policy=='Similarity-Greedy':score=cos
        elif policy=='Uncertainty-Sampling':score=entropy
        else:score=rand
        # Stable index tie break, with 1e-12 tolerance for endpoint roundoff.
        avail=np.flatnonzero(choices);i=avail[np.flatnonzero(score[avail]>=score[avail].max()-1e-12)[0]]
        lat.append(round((perf_counter()-start)*1000,5)); sequence.append(int(i))
        state[i]=-1 if dup[i] else 1;last_choice=i
    full=counts+[counts[-1]]*(len(ids)+1-len(counts))
    def auc(col,den):return float(trapezoid([v[col]/den for v in full],dx=1/len(ids)))
    return dict(regime=reg,seed=seed,policy=policy,objective=objective,oracle_duplicates=np.flatnonzero(dup).tolist(),
                audits=sequence,certified_curve=counts,plateau_through=383,events={k:events.get(k) for k in ('top1','top3','BA90','BA100','joint90','joint100')},
                initial_certified={key(o):v for o,v in initial.items()},certification_events=newcert,terminal_top1=list(map(int,top)),terminal_top3=list(map(int,three)),auc_BA=auc(0,34),auc_joint=auc(1,102) if objective=='joint' else None,
                per_step_ms=lat,terminal_check_ms=terminal_ms,sign_checks=checks,interval_truth_checks=contain,false=0)
def specifications():
    for reg in ('G1','G2','G3','G4'):
        for p in POLICIES:
            seeds=range(20) if reg in ('G3','G4') or p=='Random' else [0]
            for seed in seeds:
                for t in TASKS:yield reg,seed,p,t
def main():
    import sys
    dest=ROOT/'s1runs';dest.mkdir(exist_ok=True)
    for n,(reg,seed,p,t) in enumerate(specifications()):
        if n%int(sys.argv[2])!=int(sys.argv[1]):continue
        path=dest/f'{reg}_{seed}_{p}_{t}.json'
        if path.exists():continue
        d=step_run(reg,seed,p,t);save(path,d)
        if n%20<2:print(n,reg,seed,p,t,d['events'],flush=True)
if __name__=='__main__':main()

