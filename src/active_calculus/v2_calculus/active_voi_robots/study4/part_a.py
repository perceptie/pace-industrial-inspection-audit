from support import *
import argparse
try:
    from numpy import trapezoid
except ImportError:  # NumPy 1.x
    from numpy import trapz as trapezoid

lib=ctypes.CDLL(str(ROOT/'engine.so'))
fn=lib.trajectory_exact;fn.argtypes=[ctypes.c_int]*5+[ctypes.c_double]+[I]*5+[I,I,I,D,D,D]+[I]*5+[D,I];fn.restype=ctypes.c_int
policies=['PACE-VoI-Minimax-eps','PACE-VoI-Expected-eps','PACE-VoI-Excess-eps','Uncertainty-Sampling','Similarity-Greedy','Random']
objs=['top1','BA','joint']
votes=hard[rgb].mean((0,1));entropy=-(votes*np.log(np.clip(votes,1e-15,1))+(1-votes)*np.log(np.clip(1-votes,1e-15,1)))
@lru_cache(None)
def args(joint):
    obs=allobs if joint else allobs[:36];a,v=arrays(obs,exact_values=True)
    return obs,[np.array([METRICS.index(o[2]) for o in obs],'i'),np.array([o[:2] for o in obs],'i'),np.array([o[:2] in pairs for o in obs],'i'),a,v]
@lru_cache(160)
def truthvec(reg,sd,joint):
    return np.array([eng[o].truth(~world(reg,sd)) for o in args(joint)[0]])
def one(reg,sd,pi,ob,e):
    obs,arg=args(ob==2);k=len(obs);dup=world(reg,sd);tv=truthvec(reg,sd,ob==2)
    order=np.zeros(383,'i');curve=np.zeros((384,3),'i');issued=np.full((2,k),-1,'i');end=np.zeros(k,'i');top=np.full(10,-1,'i');lat=np.zeros(383);checks=np.zeros(3,'i')
    static=entropy if pi==3 else cos if pi==4 else np.random.default_rng(861400+sd).random(len(y))
    t=fn(len(y),k,len(ids),ob,pi,e,y,*arg,init(),dup.astype('i'),prior,static,tv,order,curve,issued,end,top,lat,checks)
    assert 0<=t<=383 and checks[0]==0
    assert len(set(order[:t]))==t and set(order[:t])<=set(ids)
    events=sorted((int(ti),j,int(issued[1,j])) for j,ti in enumerate(issued[0]) if ti>=0)
    top_events=sorted((int(ti),i) for i,ti in enumerate(top) if ti>=0)
    verify=Counter();st=init();prev=0;oracle=pack(np.where(dup,-1,1))
    for when in sorted(set([a for a,_,_ in events]+[a for a,_ in top_events]+[t])):
        ix=order[prev:when];st[ix]=np.where(dup[ix],-1,1);s=pack(st);prev=when
        for step,j,ver in events+([(t,j,int(v)) for j,v in enumerate(end) if v] if when==t else []):
            if step==when:
                chk(obs[j],ver,e,s);chk(obs[j],ver,e,oracle);verify[obs[j][2]]+=1
        for step,model in top_events:
            if step!=when:continue
            for rival in rgb:
                if rival==model:continue
                o=min(rival,model),max(rival,model),'BA';sg=1 if model<rival else -1
                for key_ in (s,oracle):
                    zz=exact(o,sg,key_)
                    assert zz>=-frac(e) if e else zz>0
                verify['top_directed']+=1
    ba=curve[:t+1,0];joint=curve[:t+1].sum(1)
    def hit(x,cut):
        ix=np.flatnonzero(x>=cut);return int(ix[0]) if len(ix) else None
    def auc(x,d):return float(trapezoid(np.pad(x,(0,383-t),'edge')/d,dx=1/383)) if ob!=0 else None
    return dict(regime=reg,seed=sd,policy=policies[pi],objective=objs[ob],eps=e,audits=order[:t].tolist(),top_issuance=top_events,pair_issuance=events,curve_changes=[[i,*map(int,curve[i])] for i in range(t+1) if not i or np.any(curve[i]!=curve[i-1])],events=dict(top1=min((a for a,_ in top_events),default=None),BA90=hit(ba,31),BA100=hit(ba,34),joint90=hit(joint,92) if ob==2 else None,joint100=hit(joint,102) if ob==2 else None),BA_auc=auc(ba,34),joint_auc=auc(joint,102) if ob==2 else None,initial=curve[0].tolist(),final={m:dict(strict_winner=sum(int(abs(v)==1) for o,v in zip(obs,end) if o[2]==m and o[:2] in pairs),eps_tie=sum(int(v==2) for o,v in zip(obs,end) if o[2]==m and o[:2] in pairs)) for m in METRICS if ob==2 or m=='BA'},latency_ms=np.round(lat[:t],5).tolist(),rational=dict(verify),pair_state_checks=int(checks[1]),top_state_checks=int(checks[2]),false=int(checks[0]))
def specs():
    for reg in ('G1','G2','G3','G4'):
        for sd in range(20):
            for e in EPS:
                for p in range(6):
                    if (sd and reg in ('G1','G2') and p!=5):continue
                    for ob in range(3):yield reg,sd,p,ob,e
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,default=0);ap.add_argument('--total',type=int,default=1);z=ap.parse_args()
    root=ROOT/'work'/'active';root.mkdir(parents=True,exist_ok=True)
    for ix,spec in enumerate(specs()):
        if ix%z.total!=z.shard:continue
        dst=root/('%05d.json'%ix)
        if not dst.exists():save(dst,one(*spec))
if __name__=='__main__':main()
