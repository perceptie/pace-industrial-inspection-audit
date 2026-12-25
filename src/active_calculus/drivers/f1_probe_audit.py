from landscape import *
L=W/'f1_audit';L.mkdir(exist_ok=True)
def replay(f):
 r=json.loads(f.read_bytes());p=r['proof'];k=p['after'][0];z=dataset(r['dataset'],'expanded');y=z['y'].astype(int);m=z['models'].tolist();a,b=[(z['p'][m.index(r[s])]>=.5).astype(int) for s in ('a','b')];mask=z[r['scope']]
 if Q(p['exact_nominal'])<0:a,b=b,a
 assert gap(y,a,b)>0
 w=p.get('witness_deleted')
 if k is not None:assert len(w)==len(set(w))==k and np.all(mask[w]) and gap(y,a,b,w)<0
 budget=int(mask.sum()) if k is None else k-1
 for limit in (100,600,2500):
  yes,w0,n,_=search(ctypes.CDLL(str(C/'oracle.so')),y,a,b,mask,budget,limit)
  if yes is not None:break
 d=dict(status=yes,budget=budget,limit=limit,nodes=n,witness_verified=w is not None)
 assert yes is not False,(f,w0)
 (L/f.name).write_text(json.dumps(d))
if __name__=='__main__':
 files=[]
 for f in O.glob('expanded*F1.json'):
  p=json.loads(f.read_bytes())['proof']
  if p.get('unresolved_allocations') or p.get('nodes',0)>40000:files.append(f)
 with ProcessPoolExecutor(24) as ex:list(ex.map(replay,files))
