import os
from pathlib import Path
import collections as C, hashlib, json, itertools, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

V=Path(os.environ.get('PACE_V2_ROOT', Path(__file__).resolve().parents[2]))/'inputs/release/vision'
OUT=Path.cwd()
def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def pixels(i):
    with Image.open(V/'data'/rows[i]['path']) as im:
        return np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR),dtype=float)
def box(x):
    # valid 7x7 windows, independent channels
    s=np.pad(x,((1,0),(1,0),(0,0))).cumsum(0).cumsum(1)
    return (s[7:,7:]-s[:-7,7:]-s[7:,:-7]+s[:-7,:-7])/49
def quality(i,j):
    a,b=pixels(i),pixels(j)
    m,n=box(a),box(b)
    va,vb,c=[(x-y)*49/48 for x,y in ((box(a*a),m*m),(box(b*b),n*n),(box(a*b),m*n))]
    c1,c2=(.01*255)**2,(.03*255)**2
    ssim=np.mean(((2*m*n+c1)*(2*c+c2))/((m*m+n*n+c1)*(va+vb+c2)))
    return dict(mae_rgb_0_255=float(np.abs(a-b).mean()),ssim_rgb_7x7=float(ssim))
def side(i):
    r=rows[i]
    return dict(path=r['path'],unit=r['unit'],label=r['label'],scene=r.get('scene',r.get('category_original')),platform=r.get('platform'),level=r.get('level'),split=r.get('split',r.get('split_original')),raw_sha256=r['raw_sha256'])
def edge(i,j,c,h):
    return dict(left=side(i),right=side(j),cosine=float(c),hamming=int(h),**quality(i,j))
def components(u,v):
    parent={x:x for x in testunits}
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for a,b in zip(u,v):
        i,j=root(a),root(b)
        if i!=j: parent[i]=j
    sizes=C.Counter(root(s) for s in testunits)
    return dict(components=len(sizes),reduction=len(testunits)-len(sizes),nontrivial=sum(n>1 for n in sizes.values()),units_in_nontrivial=sum(n for n in sizes.values() if n>1),largest=max(sizes.values()),size_hist=dict(sorted(C.Counter(sizes.values()).items())))
def pairs(ii,jj,within=False):
    cos=X[ii]@X[jj].T
    ham=np.zeros(cos.shape,'u1')
    for k in range(8):
        ham+=lut[hashes[ii,k,None]^hashes[jj,k][None,:]]
    good=np.ones(cos.shape,bool)
    if within: good &= np.triu(good,k=1)&(unit[ii,None]!=unit[jj][None,:])
    byteeq=good&(raw[ii,None]==raw[jj][None,:])
    clean=good&(clean_sha[ii,None]==clean_sha[jj][None,:])
    def names(mask):return [[rows[ii[i]]['path'],rows[jj[j]]['path']] for i,j in zip(*np.where(mask))]
    res=dict(valid_pairs_including_bytes=int(good.sum()),exact_raw_pairs=names(byteeq),staged_identical_raw_different_pairs_count=int((clean&~byteeq).sum()))
    good &= ~byteeq
    co=np.where(good,cos,-2);ha=np.where(good,ham,65)
    def ranked(mask,n,by='cos'):
        a,b=np.where(mask)
        if not len(a):return []
        order=np.lexsort((b,a,ha[a,b],-co[a,b])) if by=='cos' else np.lexsort((b,a,-co[a,b],ha[a,b]))
        return [edge(ii[i],jj[j],co[i,j],ha[i,j]) for i,j in zip(a[order[:n]],b[order[:n]])]
    # Filtering above the kth order statistic keeps ties for a deterministic ordering.
    def top(mask,n,by):
        vals=(co if by=='cos' else -ha.astype('i2'))[mask]
        gate=np.partition(vals,max(0,len(vals)-n))[max(0,len(vals)-n)]
        return ranked(mask & ((co>=gate) if by=='cos' else (ha<=-gate)),n,by)
    res['top_cosine']=top(good,12 if not within else 8,'cos')
    res['top_dhash']=top(good,8,'ham')
    for pred,val,bounds in [('cosine_ge',co,[.90,.95,.97,.98,.99]),('cosine_gt',co,[.90,.95,.97,.98,.99]),('hamming_le',ha,[4,6,8,10])]:
        res[pred]={}
        for v in bounds:
            mask= val>=v if pred=='cosine_ge' else val>v if pred=='cosine_gt' else val<=v
            a,b=np.where(mask)
            ua,ub=unit[ii[a]],unit[jj[b]]
            d=dict(image_pairs=len(a),distinct_right_units=len(set(ub)),distinct_left_units=len(set(ua)))
            if within and rows[ii[0]].get('split')=='test' and pred!='cosine_gt':
                d['graph']=components(ua,ub)
                d['distinct_unit_pairs']=len(set(tuple(sorted(p)) for p in zip(ua,ub)))
                d['distinct_incident_units']=len(set(ua)|set(ub))
            res[pred][str(v)]=d
    if ds=='inspec':
        sets={'cosine_ge_0.97':co>=.97,'hamming_le_6':ha<=6,'union':(co>=.97)|(ha<=6),'intersection':(co>=.97)&(ha<=6)}
        conflicts={}
        for name,mask in sets.items():
            a,b=np.where(mask)
            d=dict(pair_count=len(a))
            for col in ('label','level','scene','platform'):
                bad=attrs[col][ii[a]]!=attrs[col][jj[b]]
                s,t=a[bad],b[bad]
                up=set(tuple(sorted(x)) if within else tuple(x) for x in zip(unit[ii[s]],unit[jj[t]]))
                exmask=np.zeros_like(mask);exmask[s,t]=True
                d[col]=dict(image_pairs=len(s),distinct_unit_pairs=len(up),distinct_incident_units=len(set(unit[ii[s]])|set(unit[jj[t]])),examples=ranked(exmask,2) if name=='union' else [])
            conflicts[name]=d
        res['conflicts']=conflicts
        if not within:
            prox={}
            for tr,keep in [('all_train',np.ones(len(ii),bool)),('fit_eligible_train',np.array([rows[i]['fit_eligible'] for i in ii],bool))]:
                c=co[keep].max(0);h=ha[keep].min(0)
                prox[tr]={u:dict(max_cos=float(c[unit[jj]==u].max()),min_ham=int(h[unit[jj]==u].min())) for u in sorted(testunits)}
            res['per_test_unit_proximity']=prox
    return res
def sheet(cross,inner):
    fontdir=''
    def ft(sz,bold=False):return ImageFont.truetype(fontdir+('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'),sz)
    W,H=2420,10*375+98
    page=Image.new('RGB',(W,H),'#edf1f3'); d=ImageDraw.Draw(page)
    d.text((35,18),'InspecSafe-V1  |  closest distinct-source-byte image pairs',fill='#192c39',font=ft(36,True))
    d.text((35,65),'Ordered by full cached R50 cosine within split comparison. Left / right view IDs follow each image. MAE uses the 0–255 RGB scale.',fill='#3a4c55',font=ft(19))
    items=[('TRAIN / TEST',k+1,p) for k,p in enumerate(cross)]+[('TEST / TEST',k+1,p) for k,p in enumerate(inner)]
    for q,(label,k,p) in enumerate(items):
        x=18+(q%2)*1201;y=98+(q//2)*375
        d.rounded_rectangle((x,y,x+1181,y+363),radius=12,fill='white')
        d.text((x+15,y+9),f'{label}    {k:02d}      cos {p["cosine"]:.6f}    dHash {p["hamming"]}    MAE {p["mae_rgb_0_255"]:.3f}    SSIM {p["ssim_rgb_7x7"]:.4f}',font=ft(20,True),fill='#16334a')
        for j,sidekey in enumerate(('left','right')):
            s=p[sidekey];cx=x+14+j*580
            with Image.open(V/'data'/s['path']) as im:
                orig=im.convert('RGB')
                # Released staging square is stretched; restore publisher aspect ratio from raw ledger.
                row=rows[pathids[s['path']]]; wd,ht=row['width'],row['height']
                scale=min(562/wd,241/ht);orig=orig.resize((round(wd*scale),round(ht*scale)),Image.Resampling.LANCZOS)
                page.paste(orig,(cx+(562-orig.width)//2,y+44+(241-orig.height)//2))
            d.text((cx,y+291),Path(s['path']).stem,font=ft(18,True),fill='#162733')
            d.text((cx,y+319),f'{["Normal","Anomaly"][s["label"]]}  |  {s["scene"]}  |  {s["platform"]}  |  {s["level"]}',font=ft(19),fill='#384b59')
    page.save('inspecsafe_near_dup_contact_sheet.png',compress_level=4)
if __name__=='__main__':
    torch.set_num_threads(2)
    lut=np.array([i.bit_count() for i in range(256)],'u1')
    out={'method':{'cosine':'full cached R50 concatenated GAP layers 2/3/4, float64 L2 norm + dot','dhash':'64 horizontal comparisons (right > left), 9x8 Pillow LANCZOS grayscale, Hamming distance','pixels':'decoded staged RGB resized bilinear to 224 square, MAE in 0..255; local RGB SSIM with valid 7x7 uniform kernel, sample covariance, K1=.01 K2=.03','candidates':'all view pairs in each split scope, excluding identical raw SHA and (within splits) same release unit. Cosine inclusive and strictly greater counts both provided. Byte-distinct identical staged RGB is retained.','graph':'edge when any eligible view pair agrees. Connected components include singletons; single-link clusters do not identify physical sites.'},'datasets':{}}
    for ds in ('inspec','MPDD','AeBAD'):
        lp=V/'data'/f'{ds}_ledger.jsonl';rows=[json.loads(l) for l in lp.open()]
        cp=next((V/'cache').glob(f'{ds}_{sha(lp)[:16]}_r50_224.pt'))
        X=torch.load(cp,map_location='cpu',weights_only=True).numpy().astype('float64')
        assert X.shape==(len(rows),3584);X/=np.linalg.norm(X,axis=1)[:,None]
        unit=np.array([r['unit'] for r in rows],dtype=object)
        raw=np.array([r['raw_sha256'] for r in rows],object);clean_sha=np.array([r['clean_sha256'] for r in rows],object)
        # Integer codes avoid repeated string equality across the exhaustive pair matrices.
        _,raw=np.unique(raw,return_inverse=True);_,clean_sha=np.unique(clean_sha,return_inverse=True)
        hashes=[];pathids={r['path']:i for i,r in enumerate(rows)}
        for r in rows:
            with Image.open(V/'data'/r['path']) as im:
                g=np.array(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
                hashes.append(np.packbits(g[:,1:]>g[:,:-1]))
            if ds=='inspec':r['level']=r['unit'].rsplit('-',3)[1]
        hashes=np.stack(hashes); split=np.array([r.get('split',r.get('split_original')) for r in rows])
        tr,te=(np.flatnonzero(split==s) for s in ('train','test'))
        assert len(tr)+len(te)==len(rows)
        testunits=set(unit[te]);attrs={col:np.array([r[col] for r in rows],object) for col in ('label','level','scene','platform')} if ds=='inspec' else {}
        d=dict(images=len(rows),train_images=len(tr),test_images=len(te),train_units=len(set(unit[tr])),test_units=len(testunits),cache_sha256=sha(cp),ledger_sha256=sha(lp),embedding_dimensions=X.shape[1])
        if ds=='inspec': d['fit_eligible_train_images']=sum(r['fit_eligible'] for r in rows);d['fit_eligible_train_units']=len({r['unit'] for r in rows if r['fit_eligible']})
        d['cross_split']=pairs(tr,te)
        if ds=='inspec':
            d['within_test']=pairs(te,te,True)
            sheet(d['cross_split']['top_cosine'],d['within_test']['top_cosine'])
            d['within_train']=pairs(tr,tr,True)
        out['datasets'][ds]=d
        print(ds,'finished',flush=True)
    dump('a_base.json',out)
