// Native, editable scientific figures. All counts come from the released evidence.
// node diagrams.mjs with @oai/artifact-tool 2.8.243. Set PACE_AEI_RESULTS as needed.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {gunzipSync} from 'node:zlib';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const here=path.dirname(fileURLToPath(import.meta.url));
const assets=process.env.PACE_FIGURES || here;
const results=process.env.PACE_AEI_RESULTS || path.resolve(assets,'../../results');
const out=process.env.PACE_OUTPUT || assets;
await fs.mkdir(out,{recursive:true});
const read=async fn=>JSON.parse(await fs.readFile(fn,'utf8'));
const json=async src=>read(path.join(results,src));
const pair=(await json('suite_b_vision/forensics/exp_a_visual_forensics.json')).datasets.inspec.cross_split.top_cosine
   .find(p=>p.left.path.endsWith('002059-004.jpg')&&p.right.path.endsWith('000489-004.jpg'));
const plans=await read(path.join(assets,'shortlist.json'));
const update=await read(path.join(assets,'case_replan.json'));
const trace=await json('suite_cde_calculus/demo_trace_output.json');
const audit=(await json('suite_a_engine/exp1/exp1_ecosystem_audit.json')).claims.filter(v=>v.release==='InspecSafe-V1');
const design=JSON.parse(gunzipSync(await fs.readFile(path.join(results,'suite_b_vision/causal/design.json.gz'))));
const key=unit=>'#'+unit.split('-').at(-1);
if(plans.feedback.excluded!==update.excluded || trace.act.top_unit!==update.excluded) throw Error('Different observations');
const credit='Liu et al. InspecSafe-V1, https://doi.org/10.1038/s41597-026-07796-x. Original frames displayed at reduced scale under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.';
const cite='https://github.com/perceptie/pace-industrial-inspection-audit';
const blue='#2359AC',warm='#C54920',teal='#007E79',ink='#162C44',grey='#486076',faint='#C3D1DD',white='#FFFFFF';
const blank={fill:'none',width:0,style:'solid'};
const textStyle=(pt,bold,color,alignment='center')=>({
  typeface:'Arial',fontSize:pt+'pt',bold,color,alignment,verticalAlignment:'middle',
  autoFit:'none',wrap:'none',insets:0});
const W=1440;
let doc,s;
function page(height){
  doc=Presentation.create({slideSize:{width:W,height}});
  s=doc.slides.add();
  s.background.fill=white;
}
function geometric(name,x,y,w,h,fill,geometry='rect',line=blank,rotation=0){
  return s.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h,rotation},fill,line});
}
function label(value,x,y,w,h,pt=18,bold=false,color=ink,align='center',name=''){
  const a=geometric(name||String(value),x,y,w,h,'none','textbox');
  a.text=String(value);
  a.text.style=textStyle(pt,bold,color,align);
  return a;
}
function heading(value,x,y,w,size=19){return label(value,x,y,w,44,size,true,ink,'center','Panel heading');}
function link(a,b,c,style='solid',width=3,arrow=false){
  return s.shapes.connect(a,b,{kind:'straight',fromSide:'right',toSide:'left',
           line:{fill:c,style,width},...(arrow?{tail:{type:'triangle',width:'med',length:'med'}}:{})});
}
function dot(name,x,y,c=blue,r=7){
  return geometric(name,x-r,y-r,2*r,2*r,c,'ellipse');
}
async function image(file,x,y,w,h,alt){
  const blob=await fs.readFile(path.join(assets,file));
  return s.images.add({blob,contentType:file.endsWith('.png')?'image/png':'image/jpeg',alt,fit:'contain',
     position:{left:x,top:y,width:w,height:h}});
}
function table(x,y,widths,heights,values,style){
  const sum=arr=>arr.reduce((a,b)=>a+b,0);
  const t=s.tables.add({rows:values.length,columns:widths.length,left:x,top:y,width:sum(widths),
                        height:sum(heights),columnWidths:widths,values});
  t.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false,firstColumn:false};
  const rule={style:'solid',fill:faint,width:1.2};
  t.borders.assign({style:'solid',fill:white,width:2});
  for(const [r,row] of values.entries()){
    t.rows[r].height=heights[r];
    for (const [c] of row.entries()){
       const conf=style(r,c);
       const cell=t.getCell(r,c);
       cell.fill=conf.bg||white;
       cell.margins={left:c?3:9,right:3,top:0,bottom:0};
       cell.borders={bottom:r<values.length-1?rule:blank,top:r>0?rule:blank,left:{style:'solid',fill:white,width:4},right:{style:'solid',fill:white,width:4}};
       cell.anchor='center';
       cell.text.style=textStyle(conf.size,conf.bold,conf.col||ink,conf.align||'center');
    }
  }
  return t;
}
async function save(name,cues,sources){
  if(process.env.PACE_PRESENTATION_HELPERS){
    const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(process.env.PACE_PRESENTATION_HELPERS).href);
    s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});
  }else{
    const group=(head,items)=>[{runs:[{run:head,textStyle:{bold:true}}]},...items.map(x=>({
      bulletCharacter:'•',marginLeft:228600,indent:-114300,spaceAfter:0,runs:[x]}))];
    s.speakerNotes.text=[...group('Notes',cues),{runs:[]},{runs:[]},...group('Sources',sources)];
  }
  await (await PresentationFile.exportPptx(doc)).save(path.join(out,name+'.pptx'));
}
const thumb=(p,n=4)=>'thumbnails/'+path.basename(p.path).replace(/004\.jpg$/,String(n).padStart(3,'0')+'.jpg');
const records=[pair.left,pair.right];

// Matched viewpoint and scale. The blue and orange fields encode the two records.
page(505);
for(const [i,p] of records.entries()){
  const y=i*252;
  await image(thumb(p),4,y+2,352,198,p.split+' image '+key(p.unit));
  label((i?'Test  ':'Train  ')+key(p.unit),0,y+201,360,44,18.5,true,i?warm:blue);
}
for(const [i,n] of ['one_asset','two_assets'].entries()){
  const x=364+i*538;
  await image(n+'.png',x,0,538,441,i?'Two fixtures in one tunnel':'Two acquisitions of one fixture');
  heading(i?'Two similar installations':'One installation revisited',x,448,538,20);
}
await save('fig1_scene',
   ['Both geometries are illustrative. No camera pose or asset identity was estimated from the image pair.'],
   [credit,'The two images are fourth views from tunnel level 04. The Blender objects are specified in blender_scene.py.',
    cite+'/tree/main/results/suite_b_vision/forensics']);

// Sparse relational alignment. Both acquisition histories end at an open link.
page(405);
for(const [x,w,str] of [[0,192,'Asset'],[246,218,'Acquisition'],[501,392,'Views'],[913,183,'Ledger'],[1096,340,'Release-wide claims']]){
  heading(str,x,0,w,19.5);
}
geometric('Header separator',8,52,1424,2,faint);
await image('fixture.png',0,117,175,175,'Illustrative cabinet with unknown identity');
const missing=label('?',138,174,57,66,34,true,warm);
for(const [i,p] of records.entries()){
  const y=132+i*163;
  const col=i?warm:blue;
  const v=dot('Unresolved asset key',211,y,faint,6);
  const w=dot('Acquisition reference',266,y,col,6);
  link(missing,v,faint,'dashed',2.4);
  link(v,w,grey,'dashed',3);
  await image(i?'sensor_test.png':'sensor.png',276,y-75,148,148,'Rail camera, illustrative');
  const u=dot('Source activity',428,y,col,5);
  const q=dot('First view',549,y,col,5);
  link(u,q,col,'solid',3,true);
  for(let j=1;j<=4;j++)await image(thumb(p,j),567+((j-1)%2)*131,y-72+Math.floor((j-1)/2)*73,126,70.875,p.split+' view '+j);
  geometric('Split indicator',911,y-45,6,90,col);
  label(i?'Test':'Train',930,y-43,158,41,19,true,col,'left');
  label(key(p.unit),930,y-3,158,43,18,false,ink,'left');
}
geometric('Claim scope divider',1090,76,2,301,faint);
const verdicts={SUPPORTED:['Yes',teal],NOT_EVALUABLE:['Open',grey],UNSUPPORTED:['No',warm]};
for(const [i,[kind,txt]] of [['release_identity','Unit ID split'],['physical_identity','Asset split'],['sensor_paired','Sensor pairing']].entries()){
  const [str,c]=verdicts[audit.find(v=>v.claim.id===kind).oracle];
  const y=97+i*92;
  label(txt,1118,y,201,51,17.5,false,ink,'left');
  label(str,1322,y,102,51,18,true,c,'right');
  if(i<2)geometric('Row separator',1116,y+70,311,1.6,faint);
}
await save('fig2_contract',['The missing asset link is unresolved for these views. The sensor counterexample belongs to another unit.'],
   [credit,'The witness to the missing named sensor association is #002235.',
    cite+'/blob/main/results/suite_a_engine/exp1/exp1_ecosystem_audit.json']);

// An observed site conflict in a simulated reply. Crossings encode a change of rank.
page(426);
heading('Simulated site match',0,0,352);
heading('First four positions',382,0,547);
heading('Confirmations required',955,0,480);
geometric('Header separator',6,52,1428,2,faint);
const testKey=key(update.excluded), trainKey=key(trace.act.crosswalk_add.find(v=>v[1]!==update.excluded)[1]);
const a=label('Train  '+trainKey,0,111,208,53,18,true,blue);
const b=label('Test  '+testKey,0,263,208,53,18,true,warm);
const c=dot('Common site',300,213,ink,14);
link(a,c,blue,'solid',4);link(b,c,warm,'solid',4);
label('Site',256,236,89,43,17.5,true);
label('Excluded',15,322,184,45,18,true,warm);
geometric('Scenario divider',364,76,2,322,faint);
const labels=['Swin FT','Swin LP','MIL','ConvNeXt FT'];
const colours=[ink,grey,warm,teal];
const top=plans.feedback.top_ranks;
const revised=[...top,...[1,2,3,4].filter(i=>!top.includes(i))];
label('Before',384,70,171,45,18,true,grey);
label('After',751,70,177,45,18,true,grey);
geometric('Shortlist boundary',384,327,535,2,faint);
for(let i=0;i<4;i++){
  const j=revised.indexOf(i+1);
  const y=148+i*71,z=148+j*71;
  label(labels[i],370,y-22,170,44,17.5,true,colours[i],'right');
  label(labels[i],761,z-22,170,44,17.5,true,colours[i],'left');
  link(dot('Original rank '+(i+1),561,y,colours[i],8),dot('Revised rank '+(j+1),739,z,colours[i],8),colours[i],'solid',5);
}
geometric('Task divider',943,76,2,322,faint);
const before=trace.repair.minimum_unit_locks,after=update.minimum_clean_locks;
table(967,66,[208,124,124],[64,87,87],[['Original pair','Before','After'],
      ['1 vs 6',String(plans.top1.minimum),String(plans.feedback.leader_confirmations)],
      ['3 vs 6',String(before),String(after)]],(r,k)=>({size:r?(k?25:19):17.5,bold:k!==0||r===0,col:r&&k===2?teal:r?ink:grey,
         align:k?'center':'left',bg:r&&k===2?'#E6F4F1':white}));
label('3 vs 6    ·    '+update.reusable_proposals+' pending + '+update.additional_proposals.length+' new',952,337,483,49,18,true,teal);
await save('fig8_feedback',
 ['The site match is simulated. The test item alone is excluded. Pair numbers refer to ranks before feedback.',
 'The 112 reused items and 11 additional items all remain proposals.'],
 [cite+'/blob/main/results/suite_cde_calculus/demo_trace_output.json','shortlist.json, feedback and case_replan.json']);

// Graphical abstract. No generated photograph, no inferred asset match.
page(576);
heading('Minimum evidence for model selection under uncertain asset identity',10,21,1420,28);
label('InspecSafe-V1     ·     Balanced accuracy     ·     '+plans.order.length+' models     ·     '+design.regimes.S3.test_near.length+' of '+design.units.length+' test units flagged',10,91,1420,51,21.5,false,grey);
for(const [i,p] of records.entries()){
   const y=161+188*i;
   await image(thumb(p),143,y,312,175.5,p.split+' observation, '+key(p.unit));
   label(i?'Test':'Train',0,y+56,130,61,24,true,i?warm:blue);
}
table(492,159,[279,312,345],[101,126,126],
   [['Selection','Exclusions\nto defeat','Specific units\nto confirm'],
    ['Winner',String(plans.top1.first_defeat),String(plans.top1.minimum)],
    ['Top 3 members',String(plans.top3.first_defeat),String(plans.top3.minimum)]],
   (r,c)=>({size:r&&c?49:r?22.5:22,bold:true,col:c===0?ink:c===1?warm:teal,
      align:c?'center':'left',bg:r&&c?c===1?'#FCF0EA':'#E4F4F0':white}));
label('Images by Liu et al.  ·  CC BY 4.0',22,531,1396,35,16,false,grey,'left');
await save('graphical_abstract',
  ['The photograph pair illustrates identity ambiguity. The numerical results concern the full fixed prediction panel.',
   'For each selection, the first column gives the smallest number of exclusions allowing an outsider to win. The second gives the least number of favourable eligibility confirmations securing strict membership.'],
  [credit,'Balanced accuracy over five seed scores, all unflagged test units retained. The top-three order may change.',
   cite+'/blob/main/supplementary/figures/shortlist.json']);
