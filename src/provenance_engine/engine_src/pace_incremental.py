"""Indexed state for rolling two-view records and dependency-local evaluation for general evidence bundles."""
from collections import Counter, defaultdict
from copy import deepcopy
import numpy as np
from delta import Delta
from metrics import exact
from workload import U
def signature(code):
    y=code//64;a,b=divmod(code%64,8)
    return y,tuple(sorted(Counter([a,b]).items()))
def mmap_verdict(missing,conflicts):return 'UNSUPPORTED' if conflicts else 'NOT_EVALUABLE' if missing else 'SUPPORTED'
class State:
    def __init__(self,u,s,reserve):
        self.n=len(u);self.u=np.empty(reserve,U);self.u[:self.n]=u
        self.s=np.empty((reserve,2),dtype='u1');self.s[:self.n]=s.reshape(-1,2)
        self.refs=np.zeros((reserve,2),np.int32)
        self.bins=np.zeros(128,np.int64);self.missing=0;self.conflicts=0
        self._adjust(np.arange(self.n),1)
    def _adjust(self,i,sign,group_only=False):
        if not len(i):return
        y=self.u['y'][i].astype(np.int32);g=self.u['group'][i];split=self.u['split'][i]
        present=g>=0;groups=np.unique(g[present])
        before=np.count_nonzero((self.refs[groups]>0).all(axis=1))
        np.add.at(self.refs,(g[present],split[present]),sign)
        self.conflicts+=int(np.count_nonzero((self.refs[groups]>0).all(axis=1))-before)
        self.missing+=sign*int(np.count_nonzero(~present))
        if not group_only:
            codes=y*64+self.s[i,0].astype(np.int32)*8+self.s[i,1]
            self.bins+=sign*np.bincount(codes,minlength=128)
    def apply(self,i,kind,trial):
        if kind=='arrivals':
            j=np.arange(self.n,self.n+len(i));self.u[j]=self.u[i];self.u['group'][j]=j
            self.s[j]=self.s[i];self.n+=len(i);self._adjust(j,1)
        elif kind=='crosswalk':
            self._adjust(i,-1,True); self.u['group'][i]=(i+1)%self.n;self._adjust(i,1,True)
        else:
            self._adjust(i,-1);self.s[i,0]=(self.s[i,0]+1+trial)%8;self._adjust(i,1)
    def result(self):
        t=Counter({signature(i):0 for i in range(128)})
        for i,f in enumerate(self.bins):
            if f:t[signature(i)]+=int(f)
        return dict(scores=exact(t),split=mmap_verdict(self.missing,self.conflicts),unmapped=self.missing,conflicts=self.conflicts)
def full(u,s):
    # Rebuild from raw updated arrays; no maintained aggregate is reused.
    y=u['y'].astype(np.int32)
    a=s.reshape(-1,2);codes=(y*8+a[:,0])*8+a[:,1]
    terms=Counter()
    for i,f in enumerate(np.bincount(codes,minlength=128)):
        if f:terms[signature(i)]+=int(f)
    g=u['group'];ok=g>=0;count=np.zeros((len(u),2),np.int32)
    np.add.at(count,(g[ok],u['split'][ok]),1)
    missing=int((~ok).sum());conflict=int(((count>0).all(axis=1)).sum())
    return dict(scores=exact(terms),split=mmap_verdict(missing,conflict),unmapped=missing,conflicts=conflict)
class ClaimIndex:
    """Track legacy evidence dependencies and retain the full authorization context on replacement."""
    def __init__(self,bundle,run):
        self.bundle=deepcopy(bundle);self.run=run;self.dependencies=defaultdict(set)
        self.rows={r['id']:r for r in self.run(self.bundle)['claims']}
        for c in self.bundle['claims']:
            for eid in c.get('evidence',{}).values():self.dependencies[eid].add(c['id'])
    def update(self,replacements):
        by={e['id']:e for e in replacements}; self.bundle['evidence']=[by.pop(e['id'],e) for e in self.bundle['evidence']]+list(by.values())
        affected=set().union(*(self.dependencies[e['id']] for e in replacements))
        if affected:
            # Authorization can also change for claims that refer to an edited alternative.
            self.rows={r['id']:r for r in self.run(self.bundle)['claims']}
        return [self.rows[c['id']] for c in self.bundle['claims']]

