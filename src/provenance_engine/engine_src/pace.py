"""Command-line entry points for PACE verification and incremental replay."""
import argparse,json,subprocess,sys
from pathlib import Path
import pace_core,pace_sql
from workload import ROOT,build_hash
from pace_incremental import ClaimIndex, Delta
def read(p):return json.loads(Path(p).read_text())
def invoke(command,data):
    return json.loads(subprocess.run([ROOT/'pace_cpp',command],input=json.dumps(data,ensure_ascii=False)+'\n',text=True,capture_output=True,check=True).stdout)
def run(b,backend):
    if backend=='python':return pace_core.evaluate(b)
    if backend=='sql':return pace_sql.evaluate(b)
    if backend=='cpp':return dict(bundle_sha256=pace_core.digest(b),build_sha256=build_hash('cpp'),claims=invoke('audit',b))
    if 'audit' in b:return Delta(b).report()
    idx=ClaimIndex(b,pace_core.evaluate);return dict(bundle_sha256=pace_core.digest(b),claims=idx.update([]))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluate','replay','delta']);p.add_argument('bundle');p.add_argument('--backend',choices=['python','cpp','sql','incremental'],default='python')
    p.add_argument('--report');p.add_argument('--patch');p.add_argument('--output');args=p.parse_args();b=read(args.bundle)
    if args.action=='delta':
        if not args.patch:p.error('--patch is required')
        patch=read(args.patch)
        if args.backend=='cpp':
            if patch.get('relations') or patch.get('crosswalk_del'):p.error('native deltas accept rows and crosswalk_add')
            result=invoke('delta',dict(before=b,patch=patch))
        elif args.backend in ('python','incremental'):
            if 'audit' in b:
                engine=Delta(b)
                engine.patch(patch.get('rows',[]), patch.get('relations'),
                             patch.get('crosswalk_add',[]), patch.get('crosswalk_del',[]))
                result=engine.report()
            else:result=ClaimIndex(b,pace_core.evaluate).update(patch.get('evidence',[]))
        else:p.error('use evaluate for SQLite full recomputation')
    else:
        if args.action=='replay':
            if not args.report:p.error('--report is required')
            saved=read(args.report)
            result=dict(valid=pace_sql.replay(b,saved) if args.backend=='sql' else saved==run(b,args.backend))
        else:result=run(b,args.backend)
    out=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if args.output:Path(args.output).write_text(out)
    else:print(out,end='')
    return int(args.action=='replay' and not result['valid'])
if __name__=='__main__':raise SystemExit(main())

