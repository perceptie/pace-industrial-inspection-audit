// Standalone scientific artwork. Layouts adapted from the CVPR-Figure
// framework-with-io, pipeline-4stage, factorial-2x2 and study-overview archetypes.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const here=path.dirname(fileURLToPath(import.meta.url));
const source=process.env.PACE_FIGURES || here;
const results=process.env.PACE_AEI_RESULTS || path.resolve(source,'../../results');
const dest=process.env.PACE_OUTPUT || source;
const read=async f=>JSON.parse(await fs.readFile(path.join(results,f),'utf8'));
const caseData=await read('suite_cde_calculus/demo_trace_output.json');
const ledger=await read('suite_a_engine/exp1/exp1_ecosystem_audit.json');
const vision=await read('suite_b_vision/forensics/exp_a_visual_forensics.json');
const pair=vision.datasets.inspec.cross_split.top_cosine.find(p=>p.left.unit.endsWith('002059')&&p.right.unit.endsWith('000489'));
const rgb=await read('suite_b_vision/forensics/exp_b_multimetric_distortion.json');
const order=(await read('suite_cde_calculus/expanded_modern_kappa_landscape.json')).orders.find(r=>r.dataset==='inspec'&&r.scope==='S3'&&r.metric==='BA');
const ab=caseData.pair.map(k=>rgb.five_seed_means.official[k].unit_mean.BA);
const {quantify:q,repair:r,act:h}=caseData;
const lock=r.minimum_unit_locks;
const id=u=>'#'+u.split('-').at(-1);
const val=s=>{const [a,b]=s.split('/').map(Number);return a/b;};
const pp=(s,k=3)=> (val(s)>0?'+':'−')+Math.abs(100*val(s)).toFixed(k);
const N='#163C59',T='#00756D',X='#B54822',G='#486173',I='#172A37',B='#E6EEF4',L='#B7C8D2';
const none={fill:'none',width:0,style:'solid'};
const font='Arial';
let slide,doc;
function start(height){
 doc=Presentation.create({slideSize:{width:1440,height}});
 slide=doc.slides.add();slide.background.fill='#FFFFFF';
}
function text(s,x,y,w,h,size=17,bold=false,col=I,align='center',fill='none',name=''){
 const a=slide.shapes.add({name:name||s,geometry:fill==='none'?'textbox':'rect',
   position:{left:x,top:y,width:w,height:h},line:none,fill});
 a.text=s;
 a.text.style={fontSize:size+'pt',typeface:font,bold,color:col,alignment:align,
   verticalAlignment:'middle',wrap:'none',autoFit:'none',insets:{top:0,bottom:0,left:0,right:0}};
 return a;
}
function shape(name,x,y,w,h,c,geometry='rect'){
 return slide.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},line:none,fill:c});
}
function arrow(x,y,w,c=N){shape('Information flow',x,y,w,18,c,'rightArrow');}
function panel(s,x,y,w){text(s,x,y,w,45,20,true,N,'left','none','Panel heading');}
async function pic(f,x,y,w,h){
 const blob=await fs.readFile(path.join(source,f));
 slide.images.add({blob,contentType:f.endsWith('.png')?'image/png':'image/jpeg',alt:path.basename(f),
  fit:'contain',position:{left:x,top:y,width:w,height:h}});
}
async function photos(x,y,w,gap){
 for(const [k,p] of [pair.left,pair.right].entries()){
   await pic('thumbnails/'+path.basename(p.path),x+k*(w+gap),y,w,w);
   text((k?'Test  ':'Train  ')+id(p.unit),x+k*(w+gap),y+w+5,w,37,17,true,N);
 }
}
async function save(name){
 const ppt=await PresentationFile.exportPptx(doc);
 await ppt.save(path.join(dest,name+'.pptx'));
}
start(533);
panel('(a)  Two possible views of one installation',10,0,758);
panel('(b)  Two records in the released split',789,0,640);
await pic('rail_passes.png',10,54,754,426);
await photos(790,54,309,20);
text('Illustration of a rail camera at two positions',10,482,754,43,17,false,G);
text('Cosine similarity  '+pair.cosine.toFixed(4)+'      dHash distance  '+pair.hamming,790,417,638,43,17,false,I);
text('The physical site is unknown',790,472,638,54,19,true,X,'center','#FBEEE6');
await save('fig1_scene');

start(510);
panel('(a)  Following the provenance of a test record',10,0,1330);
const layers=[['L5    Contract','Claim and scope'],['L4    Ledger','Split entry'],['L3    Evidence','Unit and views'],['L2    Mission','Platform and time'],['L1    Asset','Installation ID']];
for(let j=0;j<5;j++){
 const x=10+297*j;
 text(layers[j][0],x,58,232,55,18,true,j===4?X:N,'center',j===4?'#FAE9DE':B);
 text(layers[j][1],x-4,119,240,44,16,false,G);
 if(j<3)arrow(x+241,78,47);
 if(j===3){
    for(let k=0;k<3;k++)shape('Missing association',x+239+17*k,86,10,3,X);
 }
}
text('A site register would connect each visit to its installation.',16,172,1400,40,17,false,X,'left');
shape('Section boundary',10,225,1420,2,L);
panel('(b)  Three questions about InspecSafe-V1',10,238,1410);
const claims=[['release_identity','Do release IDs separate the splits?','No ID occurs in both splits.','Supported',T],
 ['physical_identity','Do the assets differ across splits?','The site crosswalk is missing.','Open',G],
 ['sensor_paired','Are all required sensors paired?','At least one pairing is absent.','Refuted',X]];
claims.forEach(([key,question,why,label,color],j)=>{
 const rec=ledger.claims.find(a=>a.release==='InspecSafe-V1'&&a.claim.id===key);
 if(rec.oracle!==['SUPPORTED','NOT_EVALUABLE','UNSUPPORTED'][j])throw Error(key);
 const y=292+71*j;
 text(question,16,y,560,57,18,true,I,'left');arrow(573,y+21,46,G);
 text(why,650,y,475,57,18,false,I,'left');arrow(1124,y+21,46,G);
 text(label,1214,y,210,57,18,true,color,'center',[ '#E4F3F0', B,'#FBEEE6'][j]);
});
await save('fig2_contract');

const update=JSON.parse(await fs.readFile(path.join(source,'case_replan.json'),'utf8'));
if(update.excluded!==h.top_unit || update.reusable_proposals!==lock-1) throw Error('Mismatched revised plan');
start(454);
panel('A simulated inspection of conveyor unit '+id(h.top_unit),12,0,1050);
text('BA gap in percentage points',1016,0,410,45,16,false,G,'right');
const cols=[[12,393],[417,455],[972,452]];
text('Decision',12,66,393,56,18,true,N,'left');
text('Before inspection',417,66,455,56,19,true,N,'center',B);
text('After a same-site finding',972,66,452,56,19,true,X,'center','#FBEEE6');
arrow(894,84,54);
const range=a=>'['+a.map(z=>pp(z)).join(',  ')+']';
[['Split separation','Open','Refuted by '+id(h.crosswalk_add[1][1])],
 ['All remaining masks',range(q.outer),range(h.outer)],
 ['Conditional BA floor',pp(r.certified_lower,4)+'  if all '+lock+' qualify',pp(h.revised_conditional_plan_lower,4)+'  if the other '+(lock-1)+' qualify']].forEach((row,j)=>{
 const y=135+j*75;
 row.forEach((s,i)=>text(s,cols[i][0],y,cols[i][1],58,i===0?18:18.5,i===0||j===2,i===0?N:j===2?(i===1?T:X):I,i?'center':'left'));
 if(j<2)shape('Row divider',12,y+66,1412,1.5,L);
 if(j>0)arrow(898,y+21,46,G);
});
shape('Feedback rule',12,373,1412,2,N);
text('Retain '+update.reusable_proposals+' proposals',12,386,346,58,18.5,true,N,'left');arrow(361,406,48,T);
text('Add '+update.additional_proposals.length+' more',414,386,250,58,18.5,true,N);arrow(688,406,48,T);
text('If all '+update.minimum_clean_locks+' qualify, the floor rises to '+pp(update.guaranteed_gap_if_all_eligible,5)+' pp',748,386,668,58,18.5,true,T,'center','#E4F3F0');
await save('fig8_feedback');

start(576);
text('Which inspection model rankings survive missing site links?',12,0,1416,77,30,true,N,'left','none','Title');
panel('Two tunnel records',14,99,418);
await photos(14,157,199,14);
text('Asset identity unknown',14,413,416,42,18,true,X);
text('InspecSafe-V1, Liu et al.',14,458,416,39,15,false,G);
shape('Evidence divider',461,103,2,418,L);
panel('Across 15 models',498,99,441);
text(order.strict_edges+' of '+order.pairs,498,167,420,92,46,true,T,'left');
text('balanced accuracy comparisons',498,267,442,45,17.5,true,I,'left');
text('hold for every subset of',498,317,442,43,18,false,I,'left');
text(caseData.verify.suspects+' flagged units removed.',498,361,442,43,18,false,I,'left');
text('Five seeds, 810 test units',498,451,445,47,16,false,G,'left');
shape('Example divider',958,103,2,418,L);
panel('One close comparison',995,99,437);
text('MIL leads a ResNet-18 probe',995,155,436,39,17,true,I,'left');
text('by '+((ab[0]-ab[1])*100).toFixed(3)+' percentage points.',995,195,436,39,17,false,I,'left');
text(String(q.kappa),994,252,101,84,40,true,X,'left');
text('deletions can',1109,253,313,39,18,true,X,'left');
text('reverse the lead',1109,292,313,39,18,true,X,'left');
text(String(lock),994,355,112,84,36,true,T,'left');
text('verified retentions',1109,356,319,39,18,true,T,'left');
text('can secure it',1109,395,319,39,18,true,T,'left');
text('Both are minimum counts.',995,451,432,47,16,false,G,'left');
text('PACE uses the remaining score interval to choose the next record to verify.',12,517,1416,56,19,true,N,'center',B);
await save('graphical_abstract');
