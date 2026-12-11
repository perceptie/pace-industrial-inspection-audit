"""Rebuild outward finite-budget bands and replayable attained worlds from NPZ inputs."""
import argparse,ctypes,gzip,hashlib,itertools,json,math
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from exact_tables import ba,brier,hasse,outward
from integer_gate import integer_brier
from recertify_f1 import ROOT,library,I,L,gap,regression
from r2_auroc_certs import verified as verified_auroc
from auc import kernel,one_direction
from merge_linear_exact import ranges
from merge_enclosures import Bounds

NAMES=['BA','Brier','F1','AUROC']
INS='exp_inspecsafe_kappa_landscape.json';EXT='exp_mpdd_aebad_kappa.json'
def put(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False))
def old(name):
    checkpoint=json.loads(gzip.decompress((ROOT/'legacy_tables'/(name+'.gz')).read_bytes()))
    if isinstance(checkpoint,list):return checkpoint
    def restore(row):
        if 'pre_r1_numeric_pair' in row:row['outer']=row.pop('pre_r1_numeric_pair')
        if 'pre_r1_attained_estimate' in row:row['attained']=row.pop('pre_r1_attained_estimate')
        return row
    return json.loads(json.dumps(checkpoint['historical_table']),object_hook=restore)
def model(p,y):
    h=(p>=.5).astype(int);ls,den=integer_brier(p,y)
    neg=p[:,y==0];pos=p[:,y==1]
    ties=[(int((neg==0).sum()),int((pos==1).sum())),(int(2*(neg<1).sum()+(neg==1).sum()),int(2*(pos>0).sum()+(pos==0).sum()))]
    K=kernel(y,p)
    return dict(loss_sum=sum(ls),ties=ties,auc_sum=int(K.sum()),h=h,t=h@y,f=h@(1-y),loss=ls,den=den,k=K,p=p)
def quot(n,d):return Q(int(n),int(d))
def wire(q):return f'{q.numerator}/{q.denominator}'

class Pair:
    def __init__(self,y,a,b):
        self.y=y;self.a=a;self.b=b;self.h=a['h'];self.z=b['h'] if b else np.zeros_like(self.h)
        self.d=(self.h==y).sum(0)-((self.z==y).sum(0) if b else 0)
        self.den=max(a['den'],b['den'] if b else 1)
        self.loss=[v*(self.den//a['den']) for v in a['loss']]
        if b:self.loss=[v-u*(self.den//b['den']) for v,u in zip(self.loss,b['loss'])]
        self.K=a['k']-(b['k'] if b else 0)
        self.p=int(y.sum());self.n=len(y)-self.p
        self.nom=dict(BA=sum(quot(self.d[y==c].sum(),10*sum(y==c)) for c in (0,1)),
                      Brier=Q(sum(self.loss),5*self.den*len(y)),F1=gap(y,self.h,self.z),
                      AUROC=quot(self.K.sum(),10*self.p*self.n))
    def weighted(self,groups):
        # Use a common exact integer weight. Object arithmetic is used for the
        # weighted pair kernel when the integer products could exceed int64.
        den=math.lcm(*(len(g) for g in groups)) if groups else 1
        w=np.full(len(self.y),den,dtype=object)
        for g in groups:w[g]=den//len(g)
        y=self.y;ww=[w[y==c] for c in (0,1)];mass=[int(z.sum()) for z in ww]
        def fscore(h):
            t=h@(w*y);d=h@w+mass[1]
            return sum(quot(2*a,b) for a,b in zip(t,d))/5
        if den**2*len(y)**2*10<2**62:auc=ww[1].astype('i8')@self.K@ww[0].astype('i8')
        else:auc=ww[1]@self.K@ww[0]
        return dict(BA=sum(quot(wi@self.d[y==c],10*mass[c]) for c,wi in enumerate(ww)),
                    Brier=quot(w@self.loss,5*self.den*sum(mass)),F1=fscore(self.h)-fscore(self.z),
                    AUROC=quot(auc,10*mass[0]*mass[1]))
    def added(self,i,j,good):
        # Scores of 0 and 1 (including exact endpoint ties) simultaneously
        # minimize or maximize all seeds. Brier has the opposite orientation.
        def arm(a,ok):
            p=self.p+i;n=self.n+j;t=a['t']+i*ok;f=a['f']+j*(1-ok)
            pr,nr=a['ties'][ok]
            auc=a['auc_sum']+i*pr+j*nr+10*ok*i*j
            return (quot(t.sum(),10*p)+quot(5*n-f.sum(),10*n),
                    Q(a['loss_sum']+5*a['den']*(i+j)*(1-ok),5*a['den']*(p+n)),
                    sum(quot(2*x,p+x+z) for x,z in zip(t,f))/5,quot(auc,10*p*n))
        u=arm(self.a,good);v=arm(self.b,1-good) if self.b else [0]*4
        return dict(zip(NAMES,[x-z for x,z in zip(u,v)]))

def paths(ids,code,description):
    p,n,x,z=map(int,description);selected=[]
    for y,k,prefer,both in [(1,p,2,x),(0,n,1,z)]:
        groups=[ids[code[ids]==4*y+j].tolist() for j in range(4)]
        first=min(len(groups[prefer]),k);neutral=min(k-first,len(groups[0])+len(groups[3]))
        selected+=groups[prefer][:first]+groups[3][:both]+groups[0][:neutral-both]+groups[3-prefer][:k-first-neutral]
    assert len(selected)==p+n
    return sorted(selected)

def f1bands(lib,pair,s,tab):
    y=pair.y;A=pair.h;B=pair.z;ids=np.flatnonzero(s)
    maxk=len(ids);budgets=sorted(map(int,tab['F1']['budgets']));single={k:[{},{}] for k in budgets};mean={k:[{},{}] for k in budgets}
    fn=lib.single_curve;fn.argtypes=[I,I,ctypes.c_int,I,L];fn.restype=None
    for side,(aa,bb,sg) in enumerate(((A,B,1),(B,A,-1))):
        for j in range(5):
            code=4*y+2*aa[j]+bb[j];t=np.bincount(code,minlength=8).astype('i4');ss=np.bincount(code[s],minlength=8).astype('i4')
            info=np.zeros((maxk+1,4),'i4');v=np.empty((maxk+1,2),'i8')
            fn(t,ss,maxk,info.ravel(),v.ravel())
            for k in budgets:
                q=sg*quot(*v[k]);w=paths(ids,code,info[k])
                assert q==gap(y,A[j:j+1],B[j:j+1],w)
                single[k][side][j]=(q,w)
        # Relax to independent per-seed worlds but keep a common total
        # deletion quota and class allocation (stronger than separate budgets).
        pp=min(int(y[s].sum()),int(y.sum())-1);nn=min(int((1-y[s]).sum()),int((1-y).sum())-1)
        grid=np.zeros((pp+1,nn+1),'i8');cost=np.arange(pp+1)[:,None]+np.arange(nn+1)
        for a,b in zip(aa,bb):
            z=4*y+2*a+b;g=np.zeros_like(grid)
            lib.exact_grid(np.bincount(z,minlength=8).astype('i4'),np.bincount(z[s],minlength=8).astype('i4'),pp,nn,maxk,g.ravel());grid+=g
        for k in budgets:
            ws=[[]]+[w for q,w in single[k][side].values()]
            q,w=min(((sg*gap(y,A,B,w),w) for w in ws),key=lambda t:t[0])
            outer=max(Q(-1 if pair.b else (0 if sg>0 else -1)),Q(int(grid[cost<=k].min()),5*(1<<45)))
            mean[k][side]=(sg*outer,sg*q,w)
    return single,mean

def aucbands(pair,s,keys):
    y=pair.y;P,N=pair.K.shape;r=s[y==1];c=s[y==0];ids=[np.flatnonzero(y==z) for z in (1,0)]
    out={k:[] for k in keys}
    for sg in (1,-1):
        mat=sg*pair.K;low=np.maximum(one_direction(mat,r,c),one_direction(mat.T,c,r).T).astype('i8')
        i,j=np.indices(low.shape);cost=i+j;den=10*(P-i)*(N-j)
        low=np.maximum(low,(den//10)*int(mat.min()))
        # Monotone nearest rounding cannot reverse the ordering. Resolve all
        # equal rounded minima by exact cross multiplication.
        approx=low/den;p0=P;n0=N;u=int(mat.sum());a=mat.sum(1);b=mat.sum(0);rp=r.copy();cn=c.copy()
        path=[];best=(Q(u,10*P*N),0);att={}
        for k in range(max(keys)+1):
            if k in keys:att[k]=(best[0],sorted(path[:best[1]]))
            if k==max(keys):break
            m=np.argmax(np.where(rp,a,-10**12));n=np.argmax(np.where(cn,b,-10**12))
            qa=quot(u-a[m],10*(p0-1)*n0) if rp.any() and p0>1 else None
            qb=quot(u-b[n],10*p0*(n0-1)) if cn.any() and n0>1 else None
            if qa is None and qb is None:continue
            if qb is None or (qa is not None and qa<=qb):
                u-=int(a[m]);rp[m]=False;b-=mat[m];p0-=1;path.append(int(ids[0][m]));q=qa
            else:
                u-=int(b[n]);cn[n]=False;a-=mat[:,n];n0-=1;path.append(int(ids[1][n]));q=qb
            if q<best[0]:best=q,len(path)
        for k in keys:
            sel=cost<=k;value=approx[sel].min();candidates=np.flatnonzero(sel&(approx==value))
            # If reduced numerators are exactly constant all tied fractions
            # have the same value (products fit signed 64 bits here).
            jj=candidates[0];ns=low.flat[jj];ds=den.flat[jj]
            diff=low.ravel()[candidates]*ds-ns*den.ravel()[candidates]
            q=quot(ns,ds) if not (diff<0).any() else min(quot(low.flat[j],den.flat[j]) for j in candidates[diff<0])
            av,w=att[k];keep=np.ones(len(y),bool);keep[w]=False
            assert av==quot(mat[np.ix_(keep[y==1],keep[y==0])].sum(),10*np.sum(keep&(y==1))*np.sum(keep&(y==0)))
            out[k].append((sg*q,sg*av,w))
    return out

def process(ds,data,lib,cert,stats):
    zz=np.load(ROOT/(ds+'.npz'));y=zz['y'].astype(int);models={k:model(p,y) for k,p in zip(zz['models'],zz['p'])}
    worldpool={}
    def ref(world):
        if not world:return 'nominal'
        key=hashlib.sha256(json.dumps(world,separators=(',',':')).encode()).hexdigest()[:20]
        assert worldpool.setdefault(key,world)==world
        return key
    def install(row,entries,nom,tag,record_pair=False):
        prev=None;oldprev=None;oldinv=miss=0
        for k in sorted(entries):
            z=row['budgets'][str(k)];oldinv+=int(z['outer'][0]>z['outer'][1]);original=z['outer']
            ol,ou=map(Q,original);oa,ob=map(Q,z['attained'])
            stats['before_attained_violations']+=int(not ol<=oa<=ob<=ou)
            stats['before_max_inversion']=max(stats['before_max_inversion'],float(ol-ou))
            if oldprev:stats['before_nesting_violations']+=int(ol>oldprev[0] or ou<oldprev[1])
            oldprev=ol,ou
            if k==0:
                miss=int(not Q(original[0])<=nom<=Q(original[1]))
                if record_pair:
                    target=stats['paired_b0_max_error'].setdefault(ds,{})
                    target[tag]=max(target.get(tag,0.),float(max(Q(0),ol-nom,nom-ou)))
                z['exact_b0']=wire(nom);sides=[(nom,nom,[]),(nom,nom,[])]
            else:sides=entries[k]
            # Make every published nested envelope include smaller budgets.
            if prev:
                for j,sg in enumerate((1,-1)):
                    q,a,w=sides[j];pq,pa,pw=prev[j]
                    if sg*pq<sg*q:q=pq
                    if sg*pa<sg*a:a,w=pa,pw
                    sides[j]=(q,a,w)
            prev=sides
            outer=[outward(v[0],bool(j)) for j,v in enumerate(sides)]
            attained=[float(v[1]) for v in sides]
            assert Q(outer[0])<=sides[0][1]<=sides[1][1]<=Q(outer[1])
            assert outer[0]<=attained[0]<=attained[1]<=outer[1]
            stats['changed_attained']+=int(z['attained']!=attained)
            z.update(outer=outer,attained=attained,attained_exact=[wire(v[1]) for v in sides],worlds=[ref(v[2]) for v in sides])
            stats['rows']+=1;stats['changed_outer']+=int(outer!=original)
            if k and (outer[0]<original[0]-1e-10 or outer[1]>original[1]+1e-10):stats['widened_over_1e_minus10']+=1
        stats['old_inverted']+=oldinv;stats['old_b0_missed']+=miss;stats['b0']+=1
        if record_pair:
            v=stats['paired_deletion'].setdefault(ds,dict(b0=0,old_missed=0,old_inverted=0))
            v['b0']+=1;v['old_missed']+=miss;v['old_inverted']+=oldinv
    for r in list(data['single_models'].values())+data['pairs']:
        a,b=r['a'],r['b'];pair=Pair(y,models[a],models[b] if b else None)
        for scope,tab in r['exclusion'].items():
            s=zz[scope];keys=sorted(map(int,tab['F1']['budgets']))
            single,mean=f1bands(lib,pair,s,tab)
            for j,row in enumerate(tab['F1_by_seed']):
                entries={k:[(q,q,w) for q,w in (side[j] for side in single[k])] for k in keys}
                install(row,entries,entries[0][0][0],None)
            row=cert.get((ds,a,b,scope))
            if row and row.get('witness_deleted') is not None:
                w=row['witness_deleted'];q=gap(y,pair.h,pair.z,w)
                for k in keys:
                    if len(w)<=k:
                        for j,sg in enumerate((1,-1)):
                            l,v,ww=mean[k][j]
                            if sg*q<sg*v:mean[k][j]=(l,q,w)
            if row and row.get('adverse_minimum',{}).get('status')=='exact':
                adverse=row['adverse_minimum'];j=int(Q(row['exact_nominal'])<0);sg=1-2*j
                q=Q(adverse['exact_minimum']);w=adverse['deleted']
                for k in keys:
                    l,v,ww=mean[k][j]
                    if k<=adverse['budget']:l=sg*max(sg*l,q)
                    if len(w)<=k and q<sg*v:v,ww=sg*q,w
                    mean[k][j]=l,v,ww
            if row:
                tab['F1'].update(r1_original_kappa=row['before'],kappa=row['after'],status=row['status'])
                if row['after'] is not None:
                    lk=row['after'][0];j=int(Q(row['exact_nominal'])<0);sg=1-2*j
                    for k in keys:
                        if (lk is None or k<lk) and k:
                            l,v,w=mean[k][j];mean[k][j]=(sg*max(0,sg*l),v,w)
            for metric in NAMES:
                if metric not in tab:continue
                if metric=='F1':entries=mean
                elif metric=='AUROC':
                    if ds=='inspec' and b:
                        evidence=verified_auroc()[a,b,scope]
                        tab[metric].update(kappa=evidence['kappa'].copy(),status=evidence['status'])
                    entries=aucbands(pair,s,keys)
                else:
                    entries={}
                    for k in keys:
                        sides=[]
                        for sg in (1,-1):
                            q,w=ba(y,pair.d,s,k,sg) if metric=='BA' else brier(y,pair.loss,5*pair.den,s,k,sg)
                            keep=np.ones(len(y),bool);keep[w]=False
                            rex=(sum(quot(pair.d[keep&(y==c)].sum(),10*np.sum(keep&(y==c))) for c in (0,1)) if metric=='BA'
                                 else Q(sum(pair.loss[i] for i in np.flatnonzero(keep)),5*pair.den*int(keep.sum())))
                            assert rex==q
                            sides.append((q,q,w))
                        entries[k]=sides
                install(tab[metric],entries,pair.nom[metric],metric,bool(b))
        for scope,tab in r['merge'].items():
            groups=data['graph_components'][scope];nontrivial=[i for i,g in enumerate(groups) if len(g)>1]
            keys=sorted(map(int,tab['BA']['budgets']))
            rows={m:{} for m in NAMES}
            for k in keys:
                # Exact reachable representatives, selected by component size
                # and independently by each model's signed correctness/loss.
                orders=[sorted(nontrivial,key=lambda i:-len(groups[i]))]
                for v in (pair.d,pair.loss):
                    rank=sorted(nontrivial,key=lambda i:Q(sum(int(v[j]) for j in groups[i])*(len(groups[i])-1),len(groups[i])))
                    orders.extend([rank,rank[::-1]])
                worlds={tuple(sorted(rr[:k])) for rr in orders}|{()}
                candidates=[(pair.weighted([groups[i] for i in w]),list(w)) for w in sorted(worlds)]
                # A collapse reduces each class mass by at most the sum of
                # its k largest reductions. For a normalized mean of range R,
                # removing mass fraction alpha changes its mean by <= R*alpha.
                removed=[sum(sorted((len(groups[i])-1 for i in nontrivial if y[groups[i][0]]==c),reverse=True)[:k]) for c in (0,1)]
                frac=[quot(removed[0],pair.n),quot(removed[1],pair.p)]
                R=2 if b else 1;lower_limit=-1 if b else 0
                changes=dict(BA=R*sum(frac)/2,Brier=quot(R*sum(removed),len(y)),
                             AUROC=R*(1-(1-frac[0])*(1-frac[1])))
                # F1 is a normalized weighted mean of 2TP/D, with mass
                # D=y+prediction. Each arm and seed has its own denominator.
                fchg=Q(0)
                for arm in (pair.a,pair.b):
                    if arm is None:continue
                    for h in arm['h']:
                        dn=h+y
                        loss=sorted((Q((len(groups[i])-1)*int(dn[groups[i]].sum()),len(groups[i])) for i in nontrivial),reverse=True)
                        fchg+=sum(loss[:k])/int(dn.sum())/5 if k else Q(0)
                changes['F1']=fchg
                for m in NAMES:
                    vals=[(v[m],w) for v,w in candidates]
                    l,lw=min(vals);h,hw=max(vals)
                    rows[m][k]=[(max(Q(lower_limit),pair.nom[m]-changes[m]),l,lw),(min(Q(1),pair.nom[m]+changes[m]),h,hw)]
            solver=Bounds(pair,groups,lib)
            for m in ('F1','AUROC'):
                for k in keys:solver.tighten(m,k,rows[m][k],tab[m]['budgets'][str(k)]['outer'])
            for m,values,den in [('BA',pair.d,5),('Brier',pair.loss,5*pair.den)]:
                rows[m]=ranges(y,values,groups,m,den,keys)
            for m in NAMES:install(tab[m],rows[m],pair.nom[m],m)
        for scope,tab in r['missing'].items():
            keys=sorted(map(int,tab['BA']['budgets']));rows={m:{} for m in NAMES}
            for k in keys:
                # Endpoints weakly improve when another favorable extreme
                # observation is added. The full k suffices, including ties.
                values=[(pair.added(i,k-i,good),[i,k-i,good]) for i in (range(k+1) if scope=='arbitrary_labels' else [0]) for good in (0,1)]
                for m in NAMES:
                    vals=[(v[m],w) for v,w in values];l,lw=min(vals);h,hw=max(vals)
                    rows[m][k]=[(l,l,lw),(h,h,hw)]
            for m in NAMES:install(tab[m],rows[m],pair.nom[m],m)
    data['r1_worlds']=worldpool
    if ds=='inspec':
        data['dominance']['S1']['BA']['rgb_complete']=hasse(zz)
        data['dominance']['S1']['BA']['rgb_distinct_model']=data['dominance']['S1']['BA']['rgb']
    return data
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--lib',required=True);ap.add_argument('--certs',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();lib=library(Path(args.lib));rows=json.loads(args.certs.read_bytes())['rows']
    cert={(r['dataset'],r['a'],r['b'],r['scope']):r for r in rows}
    stats=dict(rows=0,changed_outer=0,changed_attained=0,before_max_inversion=0.,before_attained_violations=0,before_nesting_violations=0,paired_b0_max_error={},old_inverted=0,old_b0_missed=0,b0=0,widened_over_1e_minus10=0,paired_deletion={})
    docs={INS:old(INS),EXT:old(EXT)}
    for ds,data in [('inspec',docs[INS]),*docs[EXT]['datasets'].items()]:
        process(ds,data,lib,cert,stats);print(ds,stats,flush=True)
    for name,data in docs.items():
        data['definitions'].update(curves='Top RGB BA dense rows contain model IDs, threat, scope, metric, directed outer arrays, nearest-float attainable arrays and exact rational endpoint metadata. Other budgets reside in the two landscape tables.',kappa='For five-seed F1 deletion, exact strict opposite sign; null/null means infinity and null kappa means nominal tie. InspecSafe paired exclusion AUROC uses strict integer pair-numerator reversal. Other threat searches retain their historic status semantics.',
             bounds='Exact outward binary64 outer bounds. attained_exact contains rational values of common worlds. worlds references r1_worlds or nominal; arrays encode deleted NPZ indices, collapsed component indices, or [new positives, new negatives, A correct]. Merge nonlinear bands may be conservative.')
        put(args.output/name,data)
    put(args.output/'c02_stats.json',stats)
if __name__=='__main__':main()

