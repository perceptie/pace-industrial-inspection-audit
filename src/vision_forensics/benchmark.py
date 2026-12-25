from runtime import *
import types
import ctypes
from numpy.ctypeslib import ndpointer
def main():
    dest=OUT/'canonical'
    dest.mkdir(exist_ok=True)
    for src in (OUT/'predictions').rglob('*.jsonl.gz'):
        if src.name.startswith(('ConvNeXt','ViT','Swin')):
            continue
        path=dest/src.relative_to(OUT)
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            path.symlink_to(os.path.relpath(src,path.parent))
    assert len(list((dest/'predictions').rglob('*.jsonl.gz')))==400
    source=OUT/'code'/'benchmark_stats.py'
    mod=types.ModuleType('benchmark_functions')
    mod.__file__=str(source)
    src=source.read_text().replace('from numba import njit','def njit(**opts): return lambda f:f')
    exec(compile(src,str(source),'exec'),mod.__dict__)
    mod.ROOT=dest
    mod.RESULTS=dest/'predictions'
    mod.ledger=lambda ds:{r['path']:r for r in ledger(ds)}
    so=OUT/'code'/'benchmark_kernel.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(OUT/'code'/'benchmark_kernel.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    lib.compute_cells.argtypes=[ctypes.c_int]*3+[ndpointer(dtype=x,flags='C_CONTIGUOUS') for x in ['i8','i8','f8','i8','i8','f8','i2','f8']]
    lib.compute_cells.restype=None
    def kernel(order,starts,score,truth,grp,base,counts):
        out=np.empty((len(counts),3))
        args=[np.ascontiguousarray(x,dtype=t) for x,t in zip((order,starts,score,truth,grp,base,counts),('i8','i8','f8','i8','i8','f8','i2'))]
        lib.compute_cells(len(counts),counts.shape[1],len(starts)-1,*args,out)
        return out
    rng=np.random.default_rng(20261209)
    sc=np.array([.2,.5,.5,.8,.8,.1])
    tt=np.array([0,1,0,0,1,1])
    gp=np.array([0,1,0,2,1,3])
    w=np.array([1.,.5,.5,1.,.5,1.])
    cnt=rng.integers(1,5,(20,4),dtype=np.int16)
    args=(np.argsort(sc,kind='stable'),np.r_[0,np.where(np.diff(np.sort(sc))!=0)[0]+1,len(sc)],sc,tt,gp,w,cnt)
    np.testing.assert_array_equal(mod.compute(*args),kernel(*args))
    mod.compute=kernel
    mod.expa()
    mod.expb()
if __name__=='__main__':
    main()
