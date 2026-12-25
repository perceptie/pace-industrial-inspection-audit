from functools import lru_cache
from study2 import *
def mask_dp(A,c):
    start=perf_counter();K,M=A.shape;goal=(1<<K)-1
    masks={}
    for j in range(M):
        mask=sum(1<<int(i) for i in np.flatnonzero(A[:,j]))
        if mask and (mask not in masks or c[j]<masks[mask]):masks[mask]=int(c[j])
    opts=[[m for m in masks if m>>i&1] for i in range(K)]
    seq=sorted(range(K),key=lambda i:len(opts[i]))
    @lru_cache(None)
    def solve(done):
        if done==goal:return 0
        i=next(i for i in seq if not done>>i&1)
        return min(masks[m]+solve(done|m) for m in opts[i])
    best=solve(0)
    return dict(cost=best,states=solve.cache_info().currsize,ms=(perf_counter()-start)*1000)
def main():
    path='study2_complexity_repair.json';res=json.loads((ROOT/path).read_text());r=res['real']
    A=np.zeros((r['K'],r['M']),bool)
    for i,w in enumerate(r['witnesses']):A[i,w]=True
    r['independent_exact_mask_dp']=mask_dp(A,np.array(r['costs']));assert r['independent_exact_mask_dp']['cost']==r['exact_cost']
    for d in res['disjoint_controls']:
        K,M=d['K'],d['M'];c=np.random.default_rng(211+K).integers(1,31,M)
        start=perf_counter();dp=[0]
        for i in range(K):dp.append(min(dp[-1]+int(v) for v in c[i::K]))
        d['separable_dp']={'cost':dp[-1],'ms':(perf_counter()-start)*1000,'states':len(dp)}
        assert dp[-1]==d['exact_cost']
    for d in res['synthetic']:
        if d['K']!=10:continue
        A,c=synth(d['K'],d['M'],d['seed']);d['independent_exact_mask_dp']=mask_dp(A,c)
        assert d['exact_cost']==d['independent_exact_mask_dp']['cost']
    save(path,res)
if __name__=='__main__':main()

