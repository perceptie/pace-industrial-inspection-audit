from fractions import Fraction as F
from copy import deepcopy
from pace_core import P,U,X,digest
def fresh():
    return dict(complete=True,rows=[dict(u='n',y=0,split='train',orig='train',scores=[1],weights=['1']),dict(u='p',y=1,split='test',orig='test',scores=[6],weights=['1'])],
                terminals=['rgb','mask','label'],parents={'alias':['middle'],'middle':['mask']},origins={})
def cases():
    out=[]
    def emit(id,a,k,state,meta=None,**kwargs):
        q=dict(kind=k,id=id,**kwargs);b=dict(audit=a,claims=[q],digest=digest(a));out.append(dict(id=id,bundle=b,expected_support=state,**(meta or {})));return b
    for m in (2,3,4,5,7,11):
        for tau in (0,1):
            a=fresh()
            for r in a['rows']:
                y=r['y'];margin=m//2 if m%2==0 and y==tau else m//2+1
                correct=6 if y else 1;wrong=1 if y else 6
                r.update(scores=[correct]*margin+[wrong]*(m-margin),weights=[str(F(1,m))]*m)
            emit(f'majority_m{m}_tie{tau}',a,'scoring_protocol',P,dict(gap=str(F(m-1,2*m))),mass='inverse',tie=tau)
    for model in (0,1):
        a=fresh();a['rows']=[]
        for y in (0,1):
            for i,m in enumerate((1,1,6)):
                succeeds=(i!=2) if not model else (i==2)
                s=6 if y==succeeds else 1
                a['rows'].append(dict(u=f'{y}-{i}',y=y,split='test',scores=[s]*m,weights=[str(F(1,m))]*m))
        emit(f'inversion_model_{model}',a,'scoring_protocol',P,mass='inverse')
    for i in range(12):
        a=fresh();pair=[['test','train'],['train','test']][i%2];r=a['rows'][0]
        variant=i//2;r.update(orig=[pair[0],pair[1],None,pair[0],'val',None][variant],split=[pair[1],pair[1],pair[1],'val',pair[1],pair[0]][variant])
        if variant==5:a['rows'][1].update(orig=pair[0],split=pair[1])
        emit(f'drift_{i}',a,'cross_release_split_drift',[X,P,U,P,P,X][variant],direction=pair)
    for i in range(12):
        a=fresh();t=i%6;depth=2+i//6
        a['parents']={f'f{k}':[f'f{k+1}'] for k in range(depth)};leaf=f'f{depth}'
        a['parents'][leaf]=[['mask'],['rgb'],['unknown'],['f0'],['rgb','label'],['mask']][t]
        a['origins']={'mask':['generated_empty_normal'] if t==0 else ['native_mask']};allow=['rgb','mask']
        emit(f'origin_dag_{i}',a,'declared_inputs_lineage',[X,P,U,X,X,P][t],fields=['f0'],allow=allow)
    for i in range(12):
        a=fresh();scope=['mission','physical_asset'][i//6];t=i%6
        a['rows'].append(dict(u='z',y=0,split='train'));a['crosswalk']={scope:[
            [('n','g'),('p','g')],[('n','g')],[('n','a'),('n','b')],[('n','g'),('p','h'),('z','g')],[],[('n','g'),('p','g'),('z','h')]][t]}
        if i>=6:
            a['scope_paths']={scope:['unit_to_run','run_to_asset']}
            a['crosswalk']={'unit_to_run':[(u,'run_'+u) for u in ('n','p','z')],'run_to_asset':[('run_'+u,g) for u,g in a['crosswalk'][scope]]}
        emit(f'crosswalk_{i}',a,'split_separation',[X,U,X,P,U,X][t],scope=scope)
    for i in range(8):
        a=fresh();t=i%4
        if t in (0,1):a['rows'][1-t]['y']=t
        target='all' if i<4 else 'test'
        if t==3:a['rows'].append(dict(u='other',y=0,split='test'))
        emit(f'class_support_{i}',a,'target_class_support',P if (t>=2 and target=='all') or (t==3) else U,target=target)
    for i in range(8):
        a=fresh();before=deepcopy(a)
        if i<2:
            a['rows'][0]['scores']=[4+i,2];a['rows'][0]['weights']=['1/2','1/2'];k='scoring_protocol';params={'mass':'inverse'};st=P
        elif i<4:
            a['rows'][1]['weights']=[str(i)];k='scoring_protocol';params={'mass':'inverse'};st=X
        elif i<6:
            a['rows'].append(dict(u=f'new{i}',y=1,split='test',orig='train' if i==4 else 'test'));k='cross_release_split_drift';params={'direction':['train','test']};st=X if i==4 else P
        else:
            a['crosswalk']={'robot':[('n','a'),('p','a' if i==6 else 'b')]};k='split_separation';params={'scope':'robot'};st=X if i==6 else P
        emit(f'delta_{i}',a,k,st,dict(before=before),**params)
    for i in range(8):
        a=fresh();b=emit(f'bound_report_{i}',a,'split_separation',P if i%2==0 else X,dict(tamper=i))
        if i%2:b['audit']['rows'][0]['u']=f'changed{i}'
    for i in range(8):
        a=fresh();t=i%4;key='sensor' if i<4 else 'camera';a['join_complete']=t!=1
        for r in a['rows']:r.update({key:0 if t==1 else 1},decoded=True,sync=True,paired=True)
        if t==2:a['rows'][0]['sync']=False
        if t==3:a['rows'][1].pop('decoded')
        emit(f'acquisition_{i}',a,'paired_payload_validation',[P,U,X,U][t],role=key)
    assert len(out)==82 and len(set(x['id'] for x in out))==82
    return out

