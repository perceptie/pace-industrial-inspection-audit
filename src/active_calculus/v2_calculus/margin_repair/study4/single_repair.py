from part_b import *
from cover_model import minclass
def compact(o,c,tau,warm):
    # Bounded binary expansion applies to identical class, value and cost.
    # Counts in each signature can realize every integer between zero and its multiplicity.
    m=MILP();d=np.rint(eng[o].v*5).astype(int)*sg[o]/5
    buckets=defaultdict(list)
    for i,unit in enumerate(ids):buckets[(int(y[unit]),float(d[unit]),int(c[i]))].append(i)
    atoms=[];blocks=[]
    for (h,val,price),g in sorted(buckets.items()):
        start=0;weight=1;indices=[]
        while start<len(g):
            mult=min(weight,len(g)-start);a=m.var(0,1,price*mult,True);atoms.append((h,val,mult,a));indices.append((a,mult));start+=mult;weight*=2
        blocks.append((g,indices))
    M=len(atoms);theta=[]
    for h in (0,1):
        fc=d[(~sus)&(y==h)];u=d[sus&(y==h)]
        L=minclass(u,fc);U=np.mean(np.r_[fc,u]);U=max(L,U);th=m.var(L,U);theta.append(th)
        z={}
        for cl,val,_,i in atoms:
            if cl!=h or val<=L:continue
            b=m.var(min(0,L),max(0,U));z[i]=b
            m.row(0,np.inf,[(b,1),(i,-L)]);m.row(-np.inf,0,[(b,1),(i,-U)])
            m.row(-U,np.inf,[(b,1),(th,-1),(i,-U)]);m.row(-np.inf,-L,[(b,1),(th,-1),(i,-L)])
        for v in np.unique(np.r_[-1.0001,u]):
            fixed=(u<=v)|(u<=L);cf=[(th,-len(fc)-int(fixed.sum()))]
            for cl,val,mult,i in atoms:
                if cl==h and val>max(v,L):cf.extend(((i,val*mult),(z[i],-mult)))
            m.row(-fc.sum()-u[fixed].sum(),np.inf,cf)
    m.row(float(2*tau)*1e5,np.inf,[(j,1e5) for j in theta])
    picks=set(warm);wx=[]
    for g,indices in blocks:
        count=sum(i in picks for i in g)
        for a,mult in reversed(indices):
            if mult<=count:wx.append(a);count-=mult
        assert count==0
    s=solve(m,M,120,wx)
    if s['x'] is not None:
        subset=set(s['x']);s['x']=sorted(i for g,indices in blocks for i in g[:sum(mult for a,mult in indices if a in subset)])
    return s
def upgrade():
    for e,tag in itertools.product(EPS,('realistic','uniform')):
        path=ROOT/'work'/f'case_{tag}_{e}.json'
        if not path.exists():continue
        cases=json.loads(path.read_text());c=np.array(src['costs'] if tag=='realistic' else [1]*len(ids));tau=Fraction(1,10**9)-frac(e)
        for metric in ('BA','Brier'):
            row=cases[metric]['Uncoupled-Optimal-Union'];comps=row['components']
            for k,v in list(comps.items()):
                if v['status']=='Optimal' and v['verification']['certified']==1:continue
                o=parse(k);assert o[2]=='BA';s=compact(o,c,tau,v['x']);s['verification']=checked([o],s['x'],c,tau);s['original_attempt']=v
                if s['status']=='Optimal' and s['verification']['certified']==1:
                    comps[k]=s;cases['BA+Brier']['Uncoupled-Optimal-Union']['components'][k]=s
                else:
                    v['compact_attempt']=s
        for b in ('BA','Brier','BA+Brier'):
            row=cases[b]['Uncoupled-Optimal-Union'];comps=row['components']
            x=sorted(set().union(*(s['x'] for s in comps.values())))
            row['all_proven']=all(s['status']=='Optimal' and s['verification']['certified']==1 for s in comps.values())
            row['method_ms']=sum(s['runtime_ms']+s.get('original_attempt',{}).get('runtime_ms',0) for s in comps.values())
            row['verification']=checked(bundles[b],x,c,tau)
        save(path,cases)
if __name__=='__main__':upgrade()
