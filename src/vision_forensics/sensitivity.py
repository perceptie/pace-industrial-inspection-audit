import collections
import time
import PIL
from PIL import Image,ImageDraw,ImageFont
from runtime import *
import a as visual
import metrics as mt

def load_official():
    groups={}
    ref={}
    for p in sorted((OUT/'predictions'/'inspec'/'official').glob('*.jsonl.gz')):
        with gzip.open(p,'rt') as fp: rows=list(map(json.loads,fp))
        r=rows[0]
        groups['official',r['model']+' / '+r['loss'],r['seed']]={v['path']:v['prob'] for v in rows}
        for v in rows: ref[v['path']]=(v['unit'],v['label'],v['scene'])
    assert len(groups)==80
    return groups,ref

def main():
    p=OUT/'forensics'/'exp_a_visual_forensics.json'
    result=read(p)
    groups,ref=load_official()
    rows=ledger('inspec')
    for r in rows:r['level']=r['unit'].rsplit('-',3)[1]
    visual.rows=rows
    visual.V=ROOT
    te=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
    tr=np.array([i for i,r in enumerate(rows) if r['fit_eligible'] and r['label']==0])
    x=torch.load(next((OUT/'cache').glob('inspec*r50_224.pt')),map_location='cpu',weights_only=True).numpy().astype(float)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    hs=[]
    for r in rows:
        with Image.open(DATA/r['path']) as im:
            a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
        hs.append(np.packbits(a[:,1:]>a[:,:-1]))
    hashes=np.stack(hs)
    lut=np.array([i.bit_count() for i in range(256)],'u1')
    def dist(a,b):
        out=np.zeros((len(a),len(b)),'u1')
        for k in range(8): out+=lut[hashes[a,k,None]^hashes[b,k][None,:]]
        return out
    tu=np.asarray([rows[i]['unit'] for i in te])
    visual.testunits=set(tu)
    sha_raw=np.array([r['raw_sha256'] for r in rows])
    isdup=sha_raw[te,None]==sha_raw[te][None,:]
    ai,bi=np.where(np.triu(isdup,1)&(tu[:,None]!=tu[None,:]))
    known={tuple(sorted((tu[a],tu[b]))) for a,b in zip(ai,bi)}
    assert len(known)==1
    u,v=next(iter(known))
    good=np.triu(tu[:,None]!=tu[None,:],1)&~((tu[:,None]==u)&(tu[None,:]==v))&~((tu[:,None]==v)&(tu[None,:]==u))
    a,b=np.where(good)
    assert not isdup[a,b].any()
    c=(x[te]@x[te].T)[a,b];h=dist(te,te)[a,b]
    out=dict(excluded_unit_pair=[u,v])
    for k,mask in [(f'cos_ge_{t}',c>=t) for t in (.95,.97,.98,.99)]+[(f'hash_le_{t}',h<=t) for t in (6,8)]:
        uu=tu[a[mask]];vv=tu[b[mask]]
        out[k]=dict(image_pairs=int(mask.sum()),distinct_unit_pairs=len({tuple(sorted((p,q))) for p,q in zip(uu,vv)}),graph=visual.components(uu,vv))
    order=np.lexsort((b,a,h,-c))
    def edge(j):return visual.edge(te[a[j]],te[b[j]],c[j],h[j])
    out['top_eight_view_pairs']=[edge(j) for j in order[:8]]
    seen=set();pairs=[]
    for j in order:
        key=tuple(sorted([tu[a[j]],tu[b[j]]]))
        if key in seen: continue
        seen.add(key);pairs.append(edge(j))
        if len(pairs)==8:break
    out['top_eight_distinct_unit_pairs']=pairs
    result['datasets']['inspec']['within_test_excluding_entire_known_unit_pair']=out
    cc=(x[tr]@x[te].T).max(0);hh=dist(tr,te).min(0)
    assert not (sha_raw[tr,None]==sha_raw[te][None,:]).any()
    prox={q:dict(max_cos=float(cc[tu==q].max()),min_ham=int(hh[tu==q].min())) for q in sorted(set(tu))}
    mah={k:v for k,v in groups.items() if k[1].startswith('Unsup-Mahalanobis')}
    result['mahalanobis_normal_training_bank_sensitivity']=dict(reference_normal_views=len(tr),reference_normal_units=len({rows[i]['unit'] for i in tr}),per_unit=prox,
            performance=mt.score_proximity(mah,ref,{'bank':prox})['bank'])
    result['train_proximity_performance']=mt.score_proximity(groups,ref,result['datasets']['inspec']['cross_split']['per_test_unit_proximity'])
    pgrid=result['datasets']['inspec']['cross_split']['per_test_unit_proximity']['fit_eligible_train']
    for name,data in result['train_proximity_performance']['fit_eligible_train'].items():
        st={};scores=collections.defaultdict(list)
        for (_,m,s),g in groups.items():
            d=mt.Dataset(g,ref);scene=np.array([q.rsplit('-',3)[0] for q in d.units])
            near=np.array([('cos_ge_0.95' in name and pgrid[q]['max_cos']>=.95) or ('cos_ge_0.97' in name and pgrid[q]['max_cos']>=.97) or ('hamming_le_8' in name and pgrid[q]['min_ham']<=8) for q in d.units])
            correct=(d.pu>=.5)==d.yu
            means=[]
            for c in (0,1):
                z=np.zeros(2);den=0
                for t in sorted(set(scene)):
                    take=(scene==t)&(d.yu==c)
                    n=[int((take&flag).sum()) for flag in (near,~near)]
                    st[f'{t}|{c}']=n
                    if min(n)==0:continue
                    z+=take.sum()*np.array([correct[take&flag].mean() for flag in (near,~near)])
                    den+=take.sum()
                means.append(z/den)
            scores[m].append(np.mean(means,axis=0))
        data['scene_label_standardized_BA']=dict(method='Within each class weight scenes by full-test unit count on strata represented in both groups; both classes equal weight.',stratum_counts_high_novel=st,model_means_high_novel={m:np.mean(q,axis=0).tolist() for m,q in scores.items()})
    dump(p,result)
    path=OUT/'forensics'/'inspecsafe_near_dup_contact_sheet.png'
    original=Image.open(path).convert('RGB')
    if original.height==3848:
        page=Image.new('RGB',(original.width,original.height+438),'#edf1f3')
        page.paste(original,(0,0));draw=ImageDraw.Draw(page)
        def ft(n,bold=False):return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((28,original.height+9),'Sensitivity: next two view pairs after excluding the entire identified exact-source unit pair',font=ft(26,True),fill='#16334a')
        idx={r['path']:r for r in rows}
        for col,pair in enumerate(out['top_eight_view_pairs'][-2:]):
            left=18+1201*col;top=original.height+58
            draw.rounded_rectangle((left,top,left+1181,top+363),radius=12,fill='white')
            draw.text((left+15,top+9),f"TEST / TEST    {col+7:02d}      cos {pair['cosine']:.6f}    dHash {pair['hamming']}    MAE {pair['mae_rgb_0_255']:.3f}    SSIM {pair['ssim_rgb_7x7']:.4f}",font=ft(20,True),fill='#16334a')
            for j,side in enumerate(('left','right')):
                r=idx[pair[side]['path']];cx=left+14+j*580
                scale=min(562/r['width'],241/r['height'])
                with Image.open(DATA/r['path']) as im: frame=im.convert('RGB').resize((round(r['width']*scale),round(r['height']*scale)),Image.Resampling.LANCZOS)
                page.paste(frame,(cx+(562-frame.width)//2,top+44+(241-frame.height)//2))
                draw.text((cx,top+291),Path(r['path']).stem,font=ft(18,True),fill='#162733')
                draw.text((cx,top+319),f"{['Normal','Anomaly'][r['label']]}  |  {r['scene']}  |  {r['platform']}  |  {r['level']}",font=ft(19),fill='#384b59')
        tmp=path.with_suffix('.pending')
        page.save(tmp,format='PNG',compress_level=4);tmp.replace(path)
    print('Enumerated known-unit-pair sensitivity, normal bank, and scene/class standardization',flush=True)
if __name__=='__main__':main()
