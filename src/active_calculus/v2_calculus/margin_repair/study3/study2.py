from common import *
import highspy
from milp import MILP
from collections import Counter

def solve(A,c,detail=False):
    K,M=A.shape
    assert A.any(1).all() and min(c)>0
    t=perf_counter();mod=MILP()
    for v in c:mod.var(0,1,int(v),True)
    for row in A:mod.row(1,np.inf,[(int(i),1) for i in np.flatnonzero(row)])
    solver=mod.solve(60);info=solver.getInfo();status=solver.modelStatusToString(solver.getModelStatus())
    exact=np.flatnonzero(np.asarray(solver.getSolution().col_value)>.5)
    t_ilp=(perf_counter()-t)*1000
    t=perf_counter();unhit=np.ones(K,bool);gs=[]
    while unhit.any():
        gain=A[unhit].sum(0);i=int(np.argmax(gain/c));assert gain[i]>0
        gs.append(i);unhit &= ~A[:,i]
    t_g=(perf_counter()-t)*1000
    t=perf_counter();cs=np.unique(np.argmin(np.where(A,c[None],1e15),axis=1))
    t_u=(perf_counter()-t)*1000
    def total(x):assert A[:,x].any(1).all();return int(c[x].sum())
    opts=total(exact);g=total(gs);u=total(cs);assert opts<=g and opts<=u if status=='Optimal' else True
    result=dict(K=K,M=M,incidences=int(A.sum()),status=status,incumbent=opts,bound=float(info.mip_dual_bound),mip_gap=float(info.mip_gap),
                exact_cost=opts if status=='Optimal' else None,greedy_cost=g,uncoupled_cost=u,
                greedy_ratio=g/opts if status=='Optimal' else None,uncoupled_ratio=u/opts if status=='Optimal' else None,
                ms=[t_ilp,t_g,t_u],nodes=int(info.mip_node_count),selected=[exact.tolist(),gs,cs.tolist()])
    return result
def synth(K,M,seed):
    rng=np.random.default_rng(998103+100000*K+100*M+seed)
    # Regional evidence with occasional long-range shared links. Anchor every claim
    # to a nearby atom before drawing the random additional connections.
    A=np.zeros((K,M),bool);order=rng.permutation(K)
    centers=(np.arange(M)*K//M+rng.integers(0,max(2,K//M+1),M))%K
    for i,c in enumerate(centers):
        radius=max(2,int(np.ceil(K/M)))+rng.integers(1,5)
        local=(c+np.arange(-radius,radius+1))%K
        A[order[local[rng.random(len(local))<.47]],i]=True
        if rng.random()<.09:A[rng.integers(K),i]=True
        A[order[c],i]=True
    for j in range(K):A[order[j],min(M-1,j*M//K)]=True
    costs=rng.integers(1,31,M)
    return A,costs
def real():
    a=[];oblig=[];nom=np.ones(len(y),bool)
    for (i,j),m in itertools.product(pairs,METRICS):
        o=i,j,m;e=eng[o];z,w,_=e.solve(init())
        if sign(z):continue
        direction=1 if e.truth(nom)>0 else -1
        keep=~w[0 if direction>0 else 1].astype(bool)
        assert direction*e.truth(keep)<=1e-12
        # Repeat restoration until each remaining deletion is necessary for this witness.
        while True:
            changed=False
            for ii in np.flatnonzero(~keep):
                keep[ii]=True
                if direction*e.truth(keep)<=1e-12:changed=True
                else:keep[ii]=False
            if not changed:break
        assert all(direction*e.truth(keep | (np.arange(len(y))==ii))>1e-12 for ii in np.flatnonzero(~keep))
        a.append(~keep[ids]);oblig.append(key(o))
    A=np.array(a);assert len(a)==22
    scene_cost={'coal_conveyor':2,'metallurgy':4,'oil_chemical':5,'power':3,'tunnel':4}
    c=np.array([scene_cost[units[i].split('-')[0]]+(2 if 'Wheeled' in units[i] else 1)+int(units[i].split('-')[-1])%3 for i in ids])
    d=solve(A,c,True);post=[]
    for picked in d['selected']:
        st=init();st[ids[picked]]=1
        post.append(sum(bool(sign(eng[parse(o)].solve(st)[0])) for o in oblig))
    return dict(**d,obligations=oblig,sites=[units[i] for i in ids],costs=c.tolist(),witnesses=[np.flatnonzero(row).tolist() for row in A],clean_replay_newly_certified=post)
def main():
    rr=real();print('real',rr['exact_cost'],rr['greedy_ratio'],flush=True)
    ds=[]
    for K in (10,25,50,100,250):
        for M in (50,100,250,500,1000):
            for seed in range(10):
                A,c=synth(K,M,seed);d=solve(A,c);d['seed']=seed
                ds.append(d)
            print(K,M,Counter(x['status'] for x in ds[-10:]),flush=True)
            save('s2_partial.json',ds)
    controls=[]
    for K,M in [(10,50),(25,100),(50,250),(100,500),(250,1000)]:
        A=np.zeros((K,M),bool);A[np.arange(M)%K,np.arange(M)]=True
        c=np.random.default_rng(211+K).integers(1,31,M)
        d=solve(A,c);assert d['exact_cost']==d['greedy_cost']==d['uncoupled_cost'];controls.append(d)
    save('study2_complexity_repair.json',dict(real=rr,synthetic=ds,disjoint_controls=controls,highs=highspy.Highs().version(),ms_order=['ILP including construction','weighted greedy','independent union'],generator_seed='998103+100000*K+100*M+seed',solver='threads=1, gap=0, time_limit=60s; optimal only when status Optimal',cost_model='scene access + platform service + numeric release ID modulo 3. Positive simulated integer costs; no measured travel times.'))
if __name__=='__main__':main()

