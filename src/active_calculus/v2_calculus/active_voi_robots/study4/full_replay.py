from part_a import *
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
def replay(t):
 i,spec=t
 old=json.loads((ROOT/'work/active'/f'{i:05d}.json').read_text())
 new=json.loads(json.dumps(one(*spec)))
 for r in (old,new):r.pop('latency_ms')
 assert old==new,(i,spec)
 return sha256(json.dumps(new,sort_keys=True,separators=(',',':')).encode()).hexdigest()
if __name__=='__main__':
 with ProcessPoolExecutor(32) as pool:hashes=list(pool.map(replay,enumerate(specs()),chunksize=4))
 save('trajectory_replay.json',dict(algorithm='SHA-256 of normalized full JSON excluding wall-clock latency only',count=len(hashes),mismatches=0,hashes_in_spec_order=hashes))
