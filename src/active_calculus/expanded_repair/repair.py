from support import *
import sys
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
