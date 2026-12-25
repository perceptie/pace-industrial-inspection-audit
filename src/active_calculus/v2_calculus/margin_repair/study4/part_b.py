from support import *
from cover_model import build,solve,cover,MILP
from collections import defaultdict
import sys
src=json.loads((CALCULUS/'margin_repair/study2_real.json').read_text())['real']
ob=[parse(k) for k in src['obligations']];assert len(ob)==22 and len(ids)==len(src['costs'])
scene_cost={'coal_conveyor':2,'metallurgy':4,'oil_chemical':5,'power':3,'tunnel':4}
assert src['sites']==[units[i] for i in ids]
assert src['costs']==[scene_cost[u.split('-')[0]]+(2 if 'Wheeled' in u else 1)+int(u.split('-')[-1])%3 for u in src['sites']]
sg={o:1 if eng[o].truth(np.ones(len(y),bool))>0 else -1 for o in ob}
full=pack(np.ones(len(y),'i'))
assert all(exact(o,sg[o],full)>0 for o in ob)
bundles={'Brier':[o for o in ob if o[2]=='Brier'],'BA':[o for o in ob if o[2]=='BA'],'BA+Brier':[o for o in ob if o[2]!='F1'],'BA+Brier+F1':ob}
ind=ctypes.CDLL(str(ROOT/'independent.so')).independent;ind.argtypes=[ctypes.c_int,I,I,ctypes.c_int,D];ind.restype=ctypes.c_longlong
def state(x):
    st=init();st[ids[x]]=1;return st
def constraint_rows(obs):return [(o[2],(np.asarray(linear(o)[0],float)/linear(o)[1])*sg[o],y,sus) for o in obs]
def margin(o,st):
    z,_,_=eng[o].solve(st);return z[0] if sg[o]==1 else -z[1]
def feasible(o,st,ta):return margin(o,st)>=ta
def greedy(obs,c,ta):
    st=init();xs=[];scales={o:max(ta-margin(o,st),0) for o in obs}
    while True:
        deficit=0.;gain=np.zeros(len(ids));avail=st[ids]==0
        for o in obs:
            v=margin(o,st)
            if v>=ta:continue
            deficit+=ta-v
            _,_,ch=eng[o].solve(st,True);new=ch[0,0 if sg[o]>0 else 1,ids]*sg[o]
            gain+=np.maximum(0,np.minimum(ta,new)-v)/max(scales[o],1e-15)
        if not deficit:break
        score=np.where(avail,gain/c,-np.inf);best=score.max();i=int(np.flatnonzero(score>=best-1e-13)[0]);xs.append(i);st[ids[i]]=1
    for i in sorted(xs.copy(),key=lambda i:(-c[i],-xs.index(i))):
        st[ids[i]]=0
        if all(feasible(o,st,ta) for o in obs):xs.remove(i)
        else:st[ids[i]]=1
    return sorted(xs)
def checked(obs,x,c,ta):
    if x is None:return None
    st=state(x);s=pack(st);v={};nodes=0
    for o in obs:
        f=exact(o,sg[o],s);z=margin(o,st);assert abs(float(f)-z)<1e-11
        if o[2]=='F1':
            r=np.zeros(1);nodes+=ind(len(y),eng[o].code,st,sg[o],r);assert abs(r[0]-float(f))<1e-12,(o,r,f)
        v[key(o)]=f
    ft=Fraction(str(ta)) if not isinstance(ta,Fraction) else ta
    return dict(x=x,cost=int(c[x].sum()),units=len(x),certified=sum(z>=ft for z in v.values()),strict=sum(z>0 for z in v.values()),obligations=len(v),min_margin=str(min(v.values())),margin_decimal=float(min(v.values())),rational_margins={k:str(z) for k,z in v.items()},independent_f1_nodes=nodes)
def onehit(c,witnesses,sec=10,warm=None):
    m=MILP()
    for a in c:m.var(0,1,int(a),True)
    for w in witnesses:m.row(1,np.inf,[(int(i),1) for i in w])
    return solve(m,len(c),sec,warm)
def witness(o,st,ta):
    z,wi,_=eng[o].solve(st);w=wi[int(sg[o]<0)].astype(bool)&(st==0);keep=~w
    assert sg[o]*eng[o].truth(keep)<ta
    # Compute exact integer confusion counts, or additive Brier contributions.
    # Greedy restoration continues until every single restoration breaks violation.
    i,j,m=o;hh=np.concatenate([hard[i],hard[j]]).astype(int)
    tp=hh*y;den=hh+y
    if m=='F1':
        T=tp[:,keep].sum(1);D=den[:,keep].sum(1)
    else:
        values=eng[o].v*sg[o];cats=y if m=='BA' else np.zeros_like(y);nc=2 if m=='BA' else 1
        sums=np.bincount(cats[keep],weights=values[keep],minlength=nc);counts=np.bincount(cats[keep],minlength=nc)
    def restore(k,commit=False):
        if m=='F1':
            a=T+tp[:,k];b=D+den[:,k];vv=2*a/b;val=sg[o]*(vv[:5].mean()-vv[5:].mean())
            if commit:T[:]=a;D[:]=b
        else:
            cl=cats[k];s=sums.copy();n=counts.copy();s[cl]+=values[k];n[cl]+=1;val=np.mean(s/n)
            if commit:sums[:]=s;counts[:]=n
        return val
    while True:
        cnt=0
        for k in np.flatnonzero(w):
            if restore(k)<ta:restore(k,True);w[k]=False;cnt+=1
        if not cnt:break
    assert all(restore(k)>=ta for k in np.flatnonzero(w))
    x=np.flatnonzero(w[ids]).tolist()
    assert x and exact(o,sg[o],pack(np.where(w,-1,1)))<Fraction(str(ta))
    return x
def benders(c,ta,start):
    # P3 witnesses can lose validity at positive epsilon. Seed with its solution
    # and retain only cuts whose actual adversarial deletion world violates tau.
    master=set()
    for o,w in zip(ob,src['witnesses']):
        s=np.ones(len(y),'i');s[ids[w]]=-1
        if exact(o,sg[o],pack(s))<Fraction(str(ta)):master.add(tuple(w))
    x=start;history=[];lb=0
    for round_ in range(51):
        st=state(x);bad=[o for o in ob if not feasible(o,st,ta)]
        if not bad or round_==50:break
        for o in bad:master.add(tuple(witness(o,st,ta)))
        # Full locking is a feasible start for every hitting-set master.
        ans=onehit(c,sorted(master),2,list(range(len(c))));lb=max(lb,ans['bound'] or 0)
        if ans['x'] is None:break
        x=ans['x'];history.append(dict(round=round_+1,violating_before=len(bad),cuts=len(master),**ans))
    return x,dict(rounds=len(history),history=history,lower_bound=lb,master_seconds_per_round=2)
def run_case(tag,e):
    assert len(json.loads((ROOT/'small.json').read_text()))==30
    c=np.array(src['costs'] if tag=='realistic' else [1]*len(ids));ft=Fraction(1,10**9)-frac(e);ta=float(ft)
    dst=ROOT/'work'/'repair';dst.mkdir(parents=True,exist_ok=True)
    def checkpoint(p,call):
        f=dst/(tag+'_'+str(e)+'_'+p+'.json')
        if not f.exists():save(f,call())
        return json.loads(f.read_text())
    sgl={};gd={}
    for o in ob:
        clock=perf_counter();x=greedy([o],c,ta);gd[o]=(x,(perf_counter()-clock)*1000)
        if o[2]!='F1':
            def single(o=o,x=x):
                m=build(constraint_rows([o]),c,ta);ans=solve(m,len(c),120,x)
                ans['verification']=checked([o],ans['x'],c,ft);return ans
            sgl[o]=checkpoint('single_'+key(o).replace('/','-'),single)
    naive=src['selected'][0] if tag=='realistic' else onehit(c,src['witnesses'])['x']
    output={}
    for bundle,obs in bundles.items():
        def calc():
            clock=perf_counter();g=greedy(obs,c,ta);t_g=(perf_counter()-clock)*1000
            rec={}
            def put(name,x,t,**extra):rec[name]=dict(verification=checked(obs,x,c,ft),method_ms=t,**extra)
            put('PACE-MarginRepair-Greedy',g,t_g)
            clock=perf_counter()
            if bundle!='BA+Brier+F1':
                rows=constraint_rows(obs);model=build(rows,c,ta);sec=600
                a=solve(model,len(c),sec,g);elapsed=(perf_counter()-clock)*1000
                method={'BA':'Exact-BA-MarginCover-MILP','Brier':'Exact-MarginCover-ILP','BA+Brier':'Exact-Joint-MILP'}[bundle]
                put(method,a['x'],elapsed,solver=a);seq=[sgl[o]['x'] for o in obs]
                if all(v is not None for v in seq):
                    put('Uncoupled-Optimal-Union',sorted(set().union(*seq)),sum(sgl[o]['runtime_ms'] for o in obs),all_proven=all(sgl[o]['status']=='Optimal' for o in obs),components={key(o):sgl[o] for o in obs})
            else:
                u,details=benders(c,ta,naive);put('Iterative-1Hit-Benders',u,(perf_counter()-clock)*1000,**details)
                put('Uncoupled-Greedy-Union',sorted(set().union(*(gd[o][0] for o in obs))),sum(gd[o][1] for o in obs))
            put('Naive-1Hit-SetCover',naive,src['ms'][0] if tag=='realistic' else naive_uniform_ms)
            return rec
        output[bundle]=checkpoint(bundle,calc)
    return output
if __name__=='__main__':
    uniform_clock=perf_counter();onehit(np.ones(len(ids),'i'),src['witnesses']);naive_uniform_ms=(perf_counter()-uniform_clock)*1000
    for e in EPS:
        for tag in ('realistic','uniform'):
            p=ROOT/'work'/('case_'+tag+'_'+str(e)+'.json')
            if not p.exists():save(p,run_case(tag,e))
