"""Exact mass/count DP for simultaneous component collapses in BA and Brier."""
from fractions import Fraction as Q
from math import lcm
import numpy as np

def ranges(y,values,groups,metric,scale,keys):
    labels=np.asarray(y) if metric=='BA' else np.zeros_like(y)
    classes=sorted(set(labels.tolist()));D=lcm(*(len(g) for g in groups))
    parts=[];cap=max(keys);small=max((k for k in keys if k<cap),default=0)
    for c in classes:
        base=D*sum(int(values[i]) for i in np.flatnonzero(labels==c));n=int(np.sum(labels==c))
        items=[(i,len(g)-1,(len(g)-1)*(D//len(g))*sum(int(values[j]) for j in g)) for i,g in enumerate(groups) if len(g)>1 and labels[g[0]]==c]
        directions=[]
        for sg in (1,-1):
            dp=[{0:(0,0)}]+[{} for _ in range(small)]
            for idx,mass,val in items:
                bit=1<<idx
                for k in reversed(range(1,small+1)):
                    row=dp[k]
                    for old,(score,bits) in dp[k-1].items():
                        m=old+mass;v=score+sg*val
                        if m not in row or v>row[m][0]:row[m]=v,bits|bit
            best=[]
            for k,row in enumerate(dp):
                cand=[(Q(sg*base-v,(n-m)*D*scale),bits) for m,(v,bits) in row.items()]
                if k:cand.append(best[-1])
                best.append(min(cand))
            # At unlimited budget each collapsed unit removes mass at its
            # component's mean. A sorted prefix realizes the sharp minimum.
            ordered=sorted(items,key=lambda x:Q(sg*x[2],x[1]),reverse=True)
            left=sg*base;mass=n;bits=0;value=Q(left,mass*D*scale);bestfull=value,bits
            for idx,m,v in ordered:
                left-=sg*v;mass-=m;bits|=1<<idx
                qq=Q(left,mass*D*scale)
                if qq<bestfull[0]:bestfull=qq,bits
            directions.append((best,bestfull))
        parts.append(directions)
    out={}
    for k in keys:
        sides=[]
        for side,sg in enumerate((1,-1)):
            if k==cap:
                vals=[p[side][1] for p in parts];v=sum(q[0] for q in vals);bits=0
                for _,mask in vals:bits|=mask
            elif len(parts)==1:v,bits=parts[0][side][0][k]
            else:
                a,b=(p[side][0] for p in parts)
                v,bits=min((a[i][0]+b[k-i][0],a[i][1]|b[k-i][1]) for i in range(k+1))
            q=sg*v/len(classes);w=[i for i in range(len(groups)) if bits>>i&1]
            sides.append((q,q,w))
        out[k]=sides
    return out

