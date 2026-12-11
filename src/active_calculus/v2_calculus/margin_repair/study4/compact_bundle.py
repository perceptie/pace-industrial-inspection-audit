from part_b import *
from cover_model import minclass
import itertools
def optimize(tag,e):
 c=np.array(src['costs'] if tag=='realistic' else [1]*len(ids));tau=Fraction(1,10**9)-frac(e);obs=bundles['BA']
 t=perf_counter();warm=greedy(obs,c,float(tau));M=MILP()
 values=np.stack([linear(o)[0]*sg[o] for o in obs])
 groups=defaultdict(list)
 for j,k in enumerate(ids):groups[int(c[j]),int(y[k]),tuple(values[:,k])].append(j)
 atoms=[];decode=[]
 for (cost,h,v),sites in groups.items():
  k0=0;b=1;block=[]
  while k0<len(sites):
   n=min(b,len(sites)-k0);ix=M.var(0,1,cost*n,True);atoms.append((ix,n,h,v));block.append((ix,n));k0+=n;b*=2
  decode.append((block,sites))
 num=len(atoms);ws=[]
 for block,sites in decode:
  n=len(set(warm).intersection(sites))
  for i,b in reversed(block):
   if n>=b:ws.append(i);n-=b
  assert n==0
 for j,o in enumerate(obs):
  theta=[]
  for h in (0,1):
   fixed=values[j,(y==h)&~sus].astype(int);opt=values[j,(y==h)&sus].astype(int)
   L=minclass(opt,fixed);U=max(L,(sum(fixed)+sum(opt))/(len(fixed)+len(opt)));v=M.var(L,U);theta.append(v)
   terms=[]
   for i,n,cl,vec in atoms:
    a=int(vec[j])
    if cl!=h or a<=L:continue
    u=M.var(min(0,L),max(0,U))
    M.row(0,np.inf,[(u,1),(i,-L)]);M.row(-np.inf,0,[(u,1),(i,-U)]);M.row(-U,np.inf,[(u,1),(v,-1),(i,-U)]);M.row(-np.inf,-L,[(u,1),(v,-1),(i,-L)])
    terms.append((i,n,a,u))
   for q in np.unique(np.r_[-6,opt]):
    fixed_optional=opt[(opt<=L)|(opt<=q)]
    cf=[(v,-len(fixed)-len(fixed_optional))]
    for i,n,a,u in terms:
     if a>q:cf.extend(((i,a*n),(u,-n)))
    M.row(-sum(fixed)-sum(fixed_optional),np.inf,cf)
  M.row(float(10*tau)*1e5,np.inf,[(j,1e5) for j in theta])
 sol=solve(M,num,600,ws);sol['binary_signature_variables']=num;sol['signatures']=len(groups)
 if sol['x'] is not None:
  selected=set(sol['x']);sol['x']=sorted(i for block,sites in decode for i in sites[:sum(n for j,n in block if j in selected)])
 sol['verification']=checked(obs,sol['x'],c,tau);sol['joint_verification']=checked(bundles['BA+Brier'],sol['x'],c,tau)
 save(f'compact_{tag}_{e}.json',sol)
if __name__=='__main__':optimize(sys.argv[1],float(sys.argv[2]))
