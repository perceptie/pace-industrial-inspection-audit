import itertools,time
import sys
from pathlib import Path
import numpy as np
import highspy as hs
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'minimax_kappa/solver_code'))
from milp import MILP
INF=np.inf
def cover(model,g,r,scale=1):
    model.row(r*scale,INF,[(i,w*scale) for i,w in enumerate(g) if w])
def minclass(free,fixed):
    n=len(fixed);total=float(sum(fixed))
    for d in sorted(free):
        if d*n>=total:break
        total+=d;n+=1
    return total/n
def build(rows,c,tau):
    mod=MILP()
    for val in c:mod.var(0,1,int(val),True)
    for metric,d,lab,mask in rows:
        f=d[~mask];s=d[mask]
        if metric=='Brier':
            a=s-tau;cover(mod,np.maximum(a,0),-sum(f-tau)-np.minimum(a,0).sum(),10000);continue
        theta=[]
        for h in (0,1):
            fc=d[(~mask)&(lab==h)];ix=np.flatnonzero(lab[mask]==h);v=s[ix]
            L=minclass(v,fc);U=(fc.sum()+v.sum())/(len(fc)+len(v))
            if U<L and L-U<1e-13:U=L
            a=mod.var(L,U);theta.append(a);z={}
            for i,w in zip(ix,v):
                if w<=L:continue
                b=mod.var(min(0,L),max(0,U));z[i]=b
                # z >= Lx, z <= Ux, z >= theta - U(1-x), z <= theta - L(1-x).
                mod.row(0,INF,[(b,1),(i,-L)]);mod.row(-INF,0,[(b,1),(i,-U)])
                mod.row(-U,INF,[(b,1),(a,-1),(i,-U)]);mod.row(-INF,-L,[(b,1),(a,-1),(i,-L)])
            for threshold in np.unique(np.r_[-1.0001,v]):
                kept=(v<=threshold)|(v<=L)
                coeff=[(a,-len(fc)-int(kept.sum()))]
                for i,w in zip(ix[~kept],v[~kept]):coeff.extend(((int(i),w),(z[i],-1)))
                mod.row(-fc.sum()-v[kept].sum(),INF,coeff)
        mod.row(2*tau*1e5,INF,[(i,1e5) for i in theta])
    return mod
def solve(mod,M,sec=120,warm=None):
    clock=time.perf_counter();h=hs.Highs()
    for k,v in [('output_flag',False),('threads',int(__import__('os').getenv('PACE_MIP_THREADS','4'))),('parallel','on'),('time_limit',float(sec)),('mip_rel_gap',0.),('mip_abs_gap',0.),('mip_feasibility_tolerance',1e-9),('primal_feasibility_tolerance',1e-9),('random_seed',41)]:assert h.setOptionValue(k,v)==hs.HighsStatus.kOk
    assert h.addCols(len(mod.lo),mod.cost,mod.lo,mod.hi,0,[],[],[])==hs.HighsStatus.kOk
    h.changeColsIntegrality(len(mod.integer),mod.integer,np.ones(len(mod.integer),'u1'))
    h.addRows(len(mod.rl),mod.rl,mod.ru,len(mod.a),mod.start,mod.i,mod.a)
    if warm is not None:
        x=np.zeros(M);x[warm]=1;h.setSolution(M,np.arange(M,dtype='i'),x)
    h.run();info=h.getInfo();s=h.getSolution();status=h.modelStatusToString(h.getModelStatus())
    x=np.flatnonzero(np.array(s.col_value[:M])>.5).tolist() if s.value_valid and info.primal_solution_status==hs.SolutionStatus.kSolutionStatusFeasible else None
    def finite(a):return float(a) if np.isfinite(a) else None
    return dict(status=status,incumbent=finite(info.objective_function_value) if x is not None else None,bound=finite(info.mip_dual_bound),gap=finite(info.mip_gap) if x is not None else None,nodes=int(info.mip_node_count),cols=len(mod.lo),rows=len(mod.rl),runtime_ms=(time.perf_counter()-clock)*1000,x=x)
def stats_cost(rows,mask):
    return np.array([np.mean(d[mask]) if m=='Brier' else .5*sum(np.mean(d[mask&(y==b)]) for b in (0,1)) for m,d,y,_ in rows])
def verify_small():
    rng=np.random.default_rng(680217);results=[]
    for metric,seed in itertools.product(('Brier','BA'),range(15)):
        M=(8,10,12)[seed%3];fixed=8;n=M+fixed;mask=np.arange(n)>=fixed;lab=np.arange(n)%2
        subsets=np.arange(1<<M);X=(subsets[:,None]>>np.arange(M)&1).astype(bool)
        c=rng.integers(1,12,M);tau=(-.025,.005,.025)[seed%3]
        rows=[]
        for k in range(1+seed%3):
            while True:
                d=rng.integers(-5,6,n)/5
                full=stats_cost([(metric,d,lab,mask)],np.ones(n,bool))[0]
                if full>tau+.01 and minclass(d[mask],d[~mask])<tau-.01:break
            rows.append((metric,d,lab,mask))
        # Worlds indexed by retained suspects. A subset-min transform takes the
        # minimum over every world containing each lock set, independently of cuts.
        worlds=np.c_[np.ones((len(X),fixed),bool),X];truth=np.array([stats_cost(rows,x) for x in worlds])
        worst=truth.copy()
        for h in range(M):
            i=subsets[(subsets&(1<<h))==0];worst[i]=np.minimum(worst[i],worst[i|(1<<h)])
        from fractions import Fraction
        q=Fraction(str(tau));brute=np.ones(len(X),bool)
        for met,vals,labs,_ in rows:
            units=np.rint(5*vals).astype('int64');assert np.array_equal(units/5,vals)
            if met=='Brier':num=worlds@units;den=5*worlds.sum(1)
            else:
                n0,n1=(worlds[:,labs==c].sum(1) for c in (0,1));s0,s1=(worlds[:,labs==c]@units[labs==c] for c in (0,1))
                num=s0*n1+s1*n0;den=10*n0*n1
            brute&=num*q.denominator>=den*q.numerator
        for h in range(M):
            i=subsets[(subsets&(1<<h))==0];brute[i]&=brute[i|(1<<h)]
        assert np.array_equal(brute,(worst>=tau-1e-13).all(1))
        cost=X@c;opt=cost[brute].min()
        # Independently project the *assembled* solver rows for every binary X.
        # Continuous theta attains the smallest prefix upper bound, with z=theta*x.
        mod=build(rows,c,tau);vec=np.zeros((len(X),len(mod.lo)));vec[:,:M]=X;j=M
        for m,d,l,s in rows:
            if m=='Brier':continue
            for h in (0,1):
                f=d[(~s)&(l==h)];ix=np.flatnonzero(l[s]==h);vals=d[s][ix];L=mod.lo[j];theta=j;j+=1
                ts=[]
                for th in np.unique(np.r_[-1.0001,vals]):
                    always=(vals<=th)|(vals<=L);optix=ix[~always]
                    ts.append((f.sum()+vals[always].sum()+X[:,optix]@vals[~always])/(len(f)+always.sum()+X[:,optix].sum(1)))
                vec[:,theta]=np.minimum(np.min(ts,axis=0),mod.hi[theta])
                for ii in ix[vals>L]:vec[:,j]=vec[:,theta]*X[:,ii];j+=1
        assert j==len(mod.lo)
        feasible=np.ones(len(X),bool);starts=mod.start+[len(mod.a)]
        for k,(lo,hi) in enumerate(zip(mod.rl,mod.ru)):
            sl=slice(starts[k],starts[k+1]);v=vec[:,mod.i[sl]]@mod.a[sl];feasible&=(v>=lo-1e-8)&(v<=hi+1e-8)
        mismatch=int(sum(feasible!=brute));sol=solve(mod,M)
        assert not mismatch and sol['status']=='Optimal' and sol['incumbent']==opt,(metric,seed,sol,opt,mismatch)
        results.append(dict(metric=metric,seed=seed,obligations=len(rows),suspects=M,subsets=len(X),feasible=int(brute.sum()),disagreements=mismatch,optimal_cost=int(opt),solver=sol))
    return results
