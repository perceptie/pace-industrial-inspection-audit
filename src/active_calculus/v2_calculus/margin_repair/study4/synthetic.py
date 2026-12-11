from support import *
from cover_model import MILP,cover,solve
import itertools
def solve_cover(g,r,c,sec,warm=None):
    m=MILP()
    for val in c:m.var(0,1,int(val),True)
    for a,b in zip(g,r):cover(m,a,b)
    return solve(m,len(c),sec,warm)
def greed(g,r,c):
    rem=r.copy();chosen=[];free=np.ones(len(c),bool)
    while np.any(rem>0):
        gain=(np.minimum(g,np.maximum(rem,0)[:,None])/r[:,None]).sum(0)/c
        i=int(np.argmax(np.where(free,gain,-np.inf)));chosen.append(i);free[i]=False;rem-=g[:,i]
    for i in sorted(chosen.copy(),key=lambda i:-c[i]):
        if np.all(rem+g[:,i]<=0):chosen.remove(i);rem+=g[:,i]
    return chosen
def run(positive_background=True):
    out=ROOT/'work'/('synthetic' if positive_background else 'synthetic_sparse_pilot');out.mkdir(parents=True,exist_ok=True)
    for j,(k,m) in enumerate(itertools.product((10,25,50),(100,383))):
        for seed in range(8+(j<2)):
            path=out/f'{k}_{m}_{seed}.json'
            if path.exists() or seed!=int(__import__('os').environ['SYNSEED']):continue
            rng=np.random.default_rng(410500+k*10000+100*m+seed)
            # Five regional portfolios, with shared local utility and sparse remote links.
            a=rng.integers(0,5,k);b=rng.integers(0,5,m);local=(a[:,None]==b)
            g=(rng.integers(1,12,(k,m))+rng.integers(1,10,m))*np.where(local,np.ones((k,m),bool),rng.random((k,m))<.055)
            if positive_background:g=g+1
            r=np.maximum(1,np.ceil(.11*g.sum(1))).astype(int);c=rng.integers(1,31,m)
            start=perf_counter();x=greed(g,r,c);t_g=(perf_counter()-start)*1000;start=perf_counter()
            single=[solve_cover(a[None],np.array([bb]),c,15) for a,bb in zip(g,r)]
            assert all(s['status']=='Optimal' for s in single)
            u=sorted(set().union(*(s['x'] for s in single)));t_u=(perf_counter()-start)*1000
            s=solve_cover(g,r,c,600,x)
            assert all((g[:,pick].sum(1)>=r).all() for pick in (x,u))
            if s['x'] is not None:assert (g[:,s['x']].sum(1)>=r).all()
            save(path,dict(K=k,M=m,seed=seed,greedy=int(c[x].sum()),union=int(c[u].sum()),greedy_ms=t_g,union_ms=t_u,exact=s,greedy_x=x,union_x=u,single_proven=len(single)))
if __name__=='__main__':run()
