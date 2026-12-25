"""Exercise the real interval builder and audit under an in-memory legacy corruption."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from r1_intervals import INS, ROOT, library, old, process


def main():
    pair=old(INS)['pairs'][0]
    cell=pair['exclusion']['S3']['AUROC']
    assert pair['a'].startswith('Leaked-Meta+R18') and pair['b'].startswith('MV-AttnMIL')
    assert cell['kappa']==[43,43]
    cell.update(kappa=[0,0],status='mutated')
    pair['exclusion']={'S3':pair['exclusion']['S3']}
    pair['merge']={};pair['missing']={}
    data=dict(single_models={},pairs=[pair],dominance={'S1':{'BA':{'rgb':{}}}})
    stats=dict(before_attained_violations=0,before_max_inversion=0,before_nesting_violations=0,
               paired_b0_max_error={},changed_attained=0,rows=0,changed_outer=0,
               widened_over_1e_minus10=0,old_inverted=0,old_b0_missed=0,b0=0,paired_deletion={})
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as temp:
        so=Path(temp)/'signcell.so'
        subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O3','-fPIC','-shared',str(here/'signcell.cpp'),'-o',str(so)],check=True)
        process('inspec',data,library(so),{},stats)
    assert cell['kappa']==[43,43] and cell['status']=='exact_finite'
    print('PASS r1_intervals.process: corrupted S3 AUROC [0, 0] / mutated -> [43, 43] / exact_finite',flush=True)
    p=subprocess.run([sys.executable,'-B',str(here/'audit_round1.py'),'--mutate-auroc'],capture_output=True,text=True)
    assert p.returncode!=0 and 'AUROC mismatch' in p.stderr and '[0, 0] != [43, 43]' in p.stderr
    print('PASS audit_round1.py rejected mutation; exit',p.returncode,p.stderr.splitlines()[-1],flush=True)


if __name__=='__main__':main()
