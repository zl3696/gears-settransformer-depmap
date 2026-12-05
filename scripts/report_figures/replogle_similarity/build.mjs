// One-off authoring of an editable scientific figure. Source predictions stay unchanged.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const O = path.resolve(process.env.REPORT_FIGURE_ROOT);
const B = path.join(O, ".build");
const MOD = process.env.RUNTIME_NODE_MODULES;
const toolsDir = process.env.PRESENTATION_SKILL_TOOLS;
await fs.mkdir(B, { recursive: true });
const {Presentation,PresentationFile}=await import(pathToFileURL(MOD+'/@oai/artifact-tool/dist/artifact_tool.mjs').href);
const {applyPresentationChartFont}=await import(pathToFileURL(toolsDir+'/artifact_tool_utils.mjs').href);
const {GlobalFonts}=await import(pathToFileURL(MOD+'/@napi-rs/canvas/index.js').href);
if(!GlobalFonts.families.some(f=>f.family==='Arial'))throw new Error('Arial is unavailable');
const SHA=b=>createHash('sha256').update(b).digest('hex');
const PIN='8f1467476227252e49f9964bfb5b1d597af51bc3';
const URL='https://github.com/zl3696/gears-settransformer-depmap/blob/'+PIN+'/results/replogle/joint-unseen/test_summary/';
function csv(s){const a=s.trim().split(/\r?\n/),h=a.shift().split(',');return a.map(l=>Object.fromEntries(l.split(',').map((v,i)=>[h[i],v])));}
const raw=[], sourceHashes={};
for(let seed=1;seed<=5;seed++){
 const fn='similarity_split'+seed+'.csv',b=await fs.readFile(path.join(O,'source',fn));sourceHashes[fn]=SHA(b);
 raw.push(...csv(b.toString()).map(d=>({variant:d.variant,target:d.target,seed,x:+d.measured_similarity,y:+d.predicted_similarity,error:+d.similarity_absolute_error,valid:d.similarity_valid==='True'})));
}
if(raw.length!==1890||raw.some(d=>!d.valid||!Number.isFinite(d.x)||!Number.isFinite(d.y)))throw new Error('Unexpected or invalid source rows');
const variants=['A','B','C'], colors=['#C879B6','#65B8B4','#EE9C79'];
const names=['GEARS','GEARS + cell line','GEARS + cell line + DepMap'];
const stats=values=>{const mean=values.reduce((s,v)=>s+v,0)/values.length;return {mean,sd:Math.sqrt(values.reduce((s,v)=>s+(v-mean)**2,0)/(values.length-1))};};
const splitMAE=Object.fromEntries(variants.map(v=>[v,[1,2,3,4,5].map(seed=>{const a=raw.filter(d=>d.variant===v&&d.seed===seed);return a.reduce((s,d)=>s+d.error,0)/a.length;})]));
const summary=Object.fromEntries(variants.map(v=>[v,stats(splitMAE[v])]));
const official=csv(await fs.readFile(path.join(O,'source/metric_summary.csv'),'utf8'));
for(const v of variants){const a=official.find(d=>d.variant===v&&d.scope==='cross_line'&&d.metric==='similarity_mae');if(Math.abs(+a.mean-summary[v].mean)>1e-12||Math.abs(+a.sample_sd-summary[v].sd)>1e-12)throw new Error('Summary mismatch');}
const W=720,H=574,FONT='Arial',INK='#181818',GRAY='#777777';
const deck=Presentation.create({slideSize:{width:W,height:H}}),audit={slides:[],charts:[],texts:[],sourceHashes};
let chartIndex=0,activeSlide=0;
function text(sl,name,value,x,y,w,h,size=12,{bold=false,align='left',rotation=0,color=INK}={}){
 sl.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h,rotation},fill:'none',line:{style:'solid',fill:'none',width:0},text:{text:value,style:{typeface:FONT,fontSize:size,bold,color,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'none',insets:0}}});
 audit.texts.push({slide:activeSlide,name,value,x,y,w,h,size,rotation});
}
function line(sl,name,x1,y1,x2,y2,color=INK,width=.65,style='solid'){
 const left=Math.min(x1,x2),top=Math.min(y1,y2),w=Math.max(.01,Math.abs(x2-x1)),h=Math.max(.01,Math.abs(y2-y1));
 sl.shapes.add({geometry:'custom',name,position:{left,top,width:w,height:h},fill:'none',line:{style,fill:color,width},customPaths:[{width:w,height:h,commands:[{moveTo:{x:x1-left,y:y1-top}},{lineTo:{x:x2-left,y:y2-top}}]}]});
}
function nativePlot(sl,name,pos,limits,series){
 const chart=sl.charts.add('scatter',{position:pos,hasLegend:false,scatterOptions:{style:'lineWithMarkers',varyColors:false},displayBlanksAs:'gap',chartFill:'none',chartLine:{style:'solid',fill:'none',width:0},plotAreaFill:'none',plotAreaLine:{style:'solid',fill:'none',width:0},xAxis:{visible:false,min:limits[0],max:limits[1],numberFormatCode:'0.00'},yAxis:{visible:false,min:limits[2],max:limits[3],numberFormatCode:'0.00'},series});
 applyPresentationChartFont(chart,{fontFamily:FONT});
 audit.charts.push({index:++chartIndex,slide:activeSlide,name,position:pos,limits,series:series.map(s=>({name:s.name,x:s.xValues,y:s.values}))});return chart;
}
function axes(sl,name,x,y,w,h,limits,ticks,options={}){
 const X=t=>x+(t-limits[0])/(limits[1]-limits[0])*w,Y=t=>y+h-(t-limits[2])/(limits[3]-limits[2])*h;
 line(sl,name+'-x-axis',x,y+h,x+w,y+h);line(sl,name+'-y-axis',x,y,x,y+h);
 for(const t of ticks){
  const label=options.full?Number(t).toFixed(1):Number(t).toFixed(2).replace(/0$/,'').replace(/\.0$/,'');
  line(sl,name+'-xtick-'+t,X(t),y+h,X(t),y+h+3);
  text(sl,name+'-xvalue-'+t,label.replace('-','−'),X(t)-18,y+h+6,36,15,11.333,{align:'center'});
  line(sl,name+'-ytick-'+t,x-3,Y(t),x,Y(t));
  text(sl,name+'-yvalue-'+t,label.replace('-','−'),x-35,Y(t)-6.5,29,15,11.333,{align:'right'});
 }
 text(sl,name+'-xlabel','Measured Pearson r',x-4,y+h+31,w+8,17,12,{align:'center'});
 text(sl,name+'-ylabel','Predicted Pearson r',x-39-125/2,y+h/2-7,125,16,12,{align:'center',rotation:-90});
}
function scatterPanel(sl,v,seed,full=false,top=47,tagTop=2){
 const i=variants.indexOf(v),left=50+i*235,size=170,rows=raw.filter(d=>d.variant===v&&(seed==null||d.seed===seed));
 const lo=full?-1.05:-.05,hi=1.05;
 const series=[{name:'Identity y = x',xValues:[lo,hi],values:[lo,hi],marker:{symbol:'none'},line:{style:'dashed',fill:'#8B8B8B',width:.65}},
 ...[1,2,3,4,5].filter(s=>seed==null||s===seed).map(s=>{const a=rows.filter(d=>d.seed===s);return {name:'Split '+s,xValues:a.map(d=>d.x),values:a.map(d=>d.y),marker:{symbol:'circle',size:2,fill:colors[i]+'/58'},line:{style:'solid',fill:'none',width:0}};})];
 if(rows.some(d=>d.x<lo||d.x>hi||d.y<lo||d.y>hi))throw new Error('Point clipped');
 nativePlot(sl,'scatter-'+v+(seed??'-all')+(full?'-full':''),{left,top,width:size,height:size},[lo,hi,lo,hi],series);
 axes(sl,'scatter-'+v,left,top,size,size,[lo,hi,lo,hi],full?[-1,-.5,0,.5,1]:[0,.25,.5,.75,1],{full});
 text(sl,'panel-'+v,String.fromCharCode(97+i),10+i*235,tagTop,25,25,18.667,{bold:true});
 text(sl,'title-'+v,names[i],left-8,tagTop+11,size+16,20,13.333,{align:'center'});
 const mae=rows.reduce((s,d)=>s+d.error,0)/rows.length;
 text(sl,'mae-'+v,'MAE = '+mae.toFixed(3),left,top-16,size,15,11.333,{align:'center'});
 return {variant:v,rows:rows.length,mae};
}
function pairedPanel(sl){
 const pos={left:77,top:326,width:566,height:164},limits=[.6,3.4,.25,.75];
 const series=[1,2,3,4,5].map((seed,i)=>({name:'Split '+seed,xValues:[1,2,3],values:variants.map(v=>splitMAE[v][i]),marker:{symbol:'circle',size:2,fill:'#9E9E9E/70'},line:{style:'solid',fill:'#9E9E9E/45',width:.65}}));
 for(const [i,v] of variants.entries()){
  const x=i+1,{mean,sd}=summary[v],color=colors[i],dx=.038;
  for(const [label,xs,ys] of [['SD range',[x,x],[mean-sd,mean+sd]],['Lower SD cap',[x-dx,x+dx],[mean-sd,mean-sd]],['Upper SD cap',[x-dx,x+dx],[mean+sd,mean+sd]]])series.push({name:v+' '+label,xValues:xs,values:ys,marker:{symbol:'none'},line:{style:'solid',fill:color,width:1}});
  series.push({name:v+' mean',xValues:[x],values:[mean],marker:{symbol:'circle',size:5,fill:color},line:{style:'solid',fill:'none',width:0}});
 }
 nativePlot(sl,'paired-MAE',pos,limits,series);
 const X=t=>pos.left+(t-limits[0])/(limits[1]-limits[0])*pos.width,Y=t=>pos.top+pos.height-(t-limits[2])/(limits[3]-limits[2])*pos.height;
 line(sl,'summary-x-axis',pos.left,pos.top+pos.height,pos.left+pos.width,pos.top+pos.height);
 line(sl,'summary-y-axis',pos.left,pos.top,pos.left,pos.top+pos.height);
 for(const t of [.3,.4,.5,.6,.7]){line(sl,'summary-tick-'+t,pos.left-3,Y(t),pos.left,Y(t));text(sl,'summary-label-'+t,t.toFixed(1),pos.left-33,Y(t)-6.5,26,15,11.333,{align:'right'});}
 text(sl,'summary-ylabel','Similarity MAE',pos.left-47-105/2,pos.top+pos.height/2-7,105,16,12,{align:'center',rotation:-90});
 for(const [i,v] of variants.entries()){
  line(sl,'summary-xtick-'+v,X(i+1),pos.top+pos.height,X(i+1),pos.top+pos.height+3);
  text(sl,'summary-model-'+v,v,X(i+1)-40,pos.top+pos.height+7,80,19,13.333,{align:'center',bold:true});
  text(sl,'summary-stats-'+v,summary[v].mean.toFixed(3)+' ± '+summary[v].sd.toFixed(3),X(i+1)-65,pos.top+pos.height+29,130,17,12,{align:'center'});
 }
 text(sl,'panel-d','d',10,286,25,25,18.667,{bold:true});
 text(sl,'summary-heading','Cross-line similarity error across five data splits',77,290,566,22,13.333,{align:'center'});
 text(sl,'summary-footer','Large points and bars: mean ± sample SD. Thin lines connect the same split.',36,548,648,17,11.333,{align:'center'});
}
const caption='Cross-cell-line response similarity for unseen perturbations. Panels a–c compare measured and predicted K562–RPE1 response Pearson correlations for GEARS (A), GEARS with cell-line embeddings (B), and B with DepMap features (C). Each point represents one held-out target in one data split. All five splits contribute 630 predictions per model, covering 468 distinct targets. The dashed line marks equality. Panel d shows similarity mean absolute error (MAE) for each split. Thin lines connect matched splits. Large colored points and error bars show the mean and sample SD across five splits. Splits overlap and are not independent biological replicates. Axes in a–c are restricted to −0.05 to 1.05 without excluding observations. Models used ten training epochs and validation-selected checkpoints.';
function notes(sl,extra){sl.speakerNotes.text=[caption,extra,'Source data: '+URL,'Pinned commit: '+PIN,'Slide lettering uses Arial as a visual match to the supplied journal figure. All scatter series, points, mean/SD segments, text and axes are editable. Chart data retain the original Pearson correlations. Axis/tick labels are separate native text/shape objects, so update these too if changing chart limits.','The supplied article image provides style inspiration only. This deck does not reproduce its scientific content.'].join('\n\n');}
for(const full of [false,true]){
 const sl=deck.slides.add();activeSlide++;sl.background.fill='#FFFFFF';
 const panels=variants.map(v=>scatterPanel(sl,v,null,full));pairedPanel(sl);
 text(sl,'counts','630 target–split predictions per model (468 unique targets)',35,268,650,16,11.333,{align:'center'});
 notes(sl,full?'Full-range comparison. Scatter axes span −1.05 to 1.05.':'Primary report figure. Scatter axes span −0.05 to 1.05.');
 audit.slides.push({slide:activeSlide,kind:full?'full-range':'main-zoom',panels});
}
for(let seed=1;seed<=5;seed++){
 const sl=deck.slides.add();activeSlide++;sl.background.fill='#FFFFFF';
 text(sl,'split-heading','Joint held-out perturbations, split '+seed,40,65,640,24,16,{align:'center'});
 const panels=variants.map(v=>scatterPanel(sl,v,seed,false,153,108));
 text(sl,'split-count','Test partition. 126 shared held-out targets per model.',50,392,620,19,12,{align:'center'});
 text(sl,'split-definition','Each point compares K562–RPE1 response similarity for the same perturbed gene.',35,419,650,18,11.333,{align:'center'});
 notes(sl,'Individual split '+seed+'. These 126 targets contribute to the combined figure.');
 audit.slides.push({slide:activeSlide,kind:'individual-split',seed,panels});
}
await fs.mkdir(B,{recursive:true});await fs.mkdir(O,{recursive:true});
await (await PresentationFile.exportPptx(deck)).save(path.join(B,'raw-native.pptx'));
await fs.writeFile(path.join(B,'audit.json'),JSON.stringify({...audit,width:W,height:H,summary,splitMAE,caption,distinctTargets:new Set(raw.map(d=>d.target)).size,pinnedCommit:PIN},null,2));
await fs.writeFile(path.join(O,'caption.txt'),caption+'\n');
console.log(JSON.stringify({slides:deck.slides.items.length,charts:chartIndex,rawRows:raw.length,summary},null,2));
