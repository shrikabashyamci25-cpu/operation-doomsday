let stage,selected=0,result,choice,timers=[],audio,volume,bass
const ui=$('ui'),mapNames=['The last transmission','The incursion','A world falling apart','Eyes in the sky','Unleash the Legion','The fall of Haven','The impossible choice','Whatever remains']
const cyan='#53e8f7',gold='#f4c477',red='#ff394f'
function later(ms,fn){timers.push(setTimeout(fn,ms))}
function noise(){
 if(!audio)return
 const b=audio.createBuffer(1,12000,48000),a=b.getChannelData(0)
 for(let i=0;i<a.length;i++)a[i]=(Math.random()-.5)*1.6*(1-i/a.length)
 const source=audio.createBufferSource();source.buffer=b;source.connect(volume);source.start()
}
$('sound').onclick=()=>{
 if(!audio){
  audio=new AudioContext();volume=audio.createGain();volume.connect(audio.destination);volume.gain.value=0
  for(const f of [55,82.41,110.4]){
   const o=audio.createOscillator();o.frequency.value=f;o.connect(volume);o.start();bass=o
  }
 }
 const on=$('sound').getAttribute('aria-pressed')==='false'
 audio.resume();volume.gain.setTargetAtTime(on?.055:0,audio.currentTime,.12)
 $('sound').setAttribute('aria-pressed',on);$('sound').lastElementChild.textContent=on?'Audio on':'Audio off';noise()
}
const cmd=(label,fn,cls='cmd')=>'<button class="'+cls+'" onclick="'+fn+'">'+label+'</button>'
const eye=s=>'<div class="eyebrow">'+s+'</div>'
function show(next,ch,accent,status,controls=''){
 clearTimeout(clock);playing=false
 timers.forEach(clearTimeout);timers=[]
 stage=next;document.body.dataset.stage=stage
 document.body.className=['scan','extract','choice','plan','route','review','fall','swarm'].includes(stage)?'ground':''
 document.documentElement.style.setProperty('--accent',accent)
 $('city').className=next==='scan'?'scan':''
 $('chapter').innerHTML=ch?'<small>Chapter &nbsp; 0'+ch+'</small>'+mapNames[ch]:''
 $('telemetry').textContent=status;$('controls').innerHTML=controls
 ui.innerHTML='';camera()
 if(bass)bass.frequency.setTargetAtTime(ch===5?116.54:110.4,audio.currentTime,.4)
 noise()
}
function intro(){
 show('intro',0,'#b998ff','Incoming transmission',cmd('Skip intro  ↠','titleScreen()',''))
 const lines=['Command, do you copy?','We’ve lost contact with three realities.','The remaining worlds are beginning to collide.','We don’t have enough resources to save everyone.']
 lines.forEach((s,i)=>later(450+i*2290,()=>{
  ui.replaceChildren()
  ui.insertAdjacentHTML('beforeend','<div class="radio">'+eye('Signal 0'+(i+1)+' / 04')+'“'+s+'”</div>');noise()
 }))
 later(10200,titleScreen)
}
function titleScreen(){
 show('title',0,'#b998ff','Uplink established',cmd('↻ Replay transmission','intro()',''))
 ui.innerHTML='<section class="hero">'+eye('Operation')+'<h1>DOOMSDAY</h1><p>Six realities. One sanctuary. Your decision.</p>'+cmd('Assume command','mapView()')+'</section>'
}
function mapView(){
 show('map',1,'#b998ff','06 realities',cmd('↶ Prologue','titleScreen()',''))
 ui.innerHTML='<div class="prompt">'+eye('Distress beacon')+'Select Earth-838 to intercept the signal.</div>'
}
function select(i){
 selected=i
 const w=worlds[i]
 show('focus',1,w[6],'Reality link 0'+(i+1),cmd('← All realities','mapView()',''))
 const text=['An evacuation corridor remains open. Its stability is deteriorating.','Atlas shelter is online. Medical supplies limit intake to 14.','Meridian’s shield is failing. A reserve team is standing by.','Beacon has 15 beds available but only 12 meals.','Unstable terrain. No viable landing corridor.','Communications relay online. No evacuation gate.'][i]
 ui.innerHTML='<section class="panel">'+eye(i===0?'Imminent collapse':w[2]<40?'Critical':w[2]<70?'Unstable':'Stable')+'<h2>'+w[0]+'</h2><p>Reality stability &nbsp; <strong>'+w[2]+'%</strong></p><p>'+text+'</p>'+ (i?cmd('Locate Earth-838','select(0)'):cmd('Initiate orbital scan','orbit()'))+'</section>'
}
function orbit(){
 show('orbit',2,cyan,'Orbital scan · 838',cmd('← All realities','mapView()',''))
 ui.innerHTML=[['Brooklyn',42,50],['Queens',46,41],['Manhattan',37,36]].map(([s,x,y],i)=>'<span class="signal" style="--x:'+x+'%;--y:'+y+'%;--delay:'+(1+i*.75)+'s">'+s+'</span>').join('')+'<div class="panel">'+eye('Satellite uplink')+'Resolving distress signals…</div>'
 later(3400,()=>{noise();ui.lastChild.innerHTML=eye('Civilian transmission')+'<h2>Manhattan</h2><p>“We’re receiving a civilian distress signal from Manhattan. Deploying reconnaissance.”</p>'+cmd('Analyse reality stability','intel()')})
}
function dive(){
 if(reduced){scan();return}
 show('dive',2,cyan,'Entering atmosphere');$('overlay').innerHTML=''
 later(1300,()=>document.body.className='ground')
 later(3000,scan)
}
let meta,run,photo=0,zone=148,frame,playing=false,position=0,speed=1,token=0,liveMode=false,upload=null
const esc=t=>String(t).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';')
const names=['Safe','Unstable','Collapsing'],tones=[cyan,gold,red]
const tag=(s,f)=>cmd(s,f,'link')
const address=k=>String.fromCharCode(65+Math.floor(k/20))+(k%20+1)
const xy=k=>[(k%20)*40+20,Math.floor(k/20)*40+20]
const pct=x=>(100*x).toFixed(1)+'%'
const exitMap=()=>tag('← Realities','mapView()')
async function getData(url){
 const r=await fetch(url,{cache:'no-store'})
 if(!r.ok)throw Error('Feed unavailable')
 return r.json()
}
function fail(){
 ui.innerHTML='<section class="window">'+eye('Signal unavailable')+'<h2>Connection interrupted</h2><p>Check the local server and model installation, or reconnect to the hosted replay.</p>'+cmd('Retry','intel()')+'</section>'
}
function gridMarkup(){
 return '<div class="matrix"><svg id="grid" viewBox="0 0 800 600" aria-label="20 by 15 zone map"></svg><div class="legend"><span>● Safe</span><span>● Unstable</span><span>● Collapsing</span></div></div>'
}
async function intel(){
 show('intel',2,cyan,'Random Forest · 300 cells',exitMap())
 ui.innerHTML=eye('Computing field conditions…')
 try{meta=meta||await getData('api/catalog.json')}catch{fail();return}
 if(stage!=='intel')return
 ui.innerHTML='<div class="deck">'+gridMarkup()+'<section>'+eye('01 / Stability forecast')+'<h2>Manhattan sector</h2><p>Inspect any cell. The model updates all 300 zones on every mission tick.</p><div id="probe"></div><div class="actions">'+tag('Model intelligence ↗','metrics()')+cmd('Deploy Redwing','dive()')+'</div></section></div>'
 frame={...meta.initial,tick:0,drones:[],waiting:{}}
 drawGrid()
}
function metrics(){
 const m=meta.metrics
 show('metrics',2,cyan,'Synthetic holdout',exitMap())
 ui.innerHTML='<div class="window">'+eye('Random Forest / 200 trees')+'<h2>'+pct(m.accuracy)+' test accuracy</h2><p>5,000 synthetic observations · '+m.train_rows+' training · '+m.test_rows+' held out. Labels use noisy rules. These results measure agreement with those rules.</p><div class="duo"><div><h3>Confusion matrix</h3><small>Rows actual · columns predicted</small><table><tr><th></th>'+names.map(n=>'<th>'+n+'</th>').join('')+'</tr>'+m.confusion_matrix.map((row,i)=>'<tr><td>'+names[i]+'</td>'+row.map((n,j)=>'<td class="'+(i===j?'good':'')+'">'+n+'</td>').join('')+'</tr>').join('')+'</table></div><div><h3>Feature importance</h3>'+Object.entries(m.feature_importance).sort((a,b)=>b[1]-a[1]).map(([n,v])=>'<div class="bar" style="--w:'+pct(v*2.5)+'">'+n.replaceAll('_',' ')+'<b>'+pct(v)+'</b></div>').join('')+'</div></div><div class="actions">'+cmd('Return to sector','intel()')+'</div></div>'
}
function probe(){
 const buf=atob(stage==='intel'?meta.initial.features:run.features[frame.tick])
 $('probe').innerHTML='<div class="readout"><b style="color:'+tones[frame.risk[zone]]+'">'+address(zone)+' · '+names[frame.risk[zone]]+'</b><input aria-label="Inspect cell" type="range" min="0" max="299" value="'+zone+'" onchange="inspectCell(+this.value)"></div>'+meta.names.map((n,i)=>{
  const [a,b]=meta.ranges[i]
  return '<div class="readout">'+n.replaceAll('_',' ')+'<b>'+(a+(b-a)*buf.charCodeAt(zone*6+i)/255).toFixed(2)+'</b></div>'
 }).join('')
}
function inspectCell(k){zone=k;drawGrid()}
function drawGrid(){
 let svg=''
 for(let k=0;k<300;k++){
  const [x,y]=xy(k),color=tones[frame.risk[k]]
  svg+='<rect x="'+(x-19)+'" y="'+(y-19)+'" width="38" height="38" rx="3" fill="'+color+'" fill-opacity="'+[.1,.28,.64][frame.risk[k]]+'" stroke="'+(k===zone?'white':color)+'" stroke-opacity="'+(k===zone?1:.32)+'" stroke-width="'+(k===zone?3:1)+'"/>'
 }
 for(const [k,n] of Object.entries(frame.waiting)){
  const [x,y]=xy(+k)
  svg+='<circle cx="'+x+'" cy="'+y+'" r="10" fill="#f4c477"/><text x="'+x+'" y="'+(y+5)+'" text-anchor="middle" fill="#03040a" font-size="15">'+n+'</text>'
 }
 if(stage==='route'&&position<8){
  for(const d of run.before.at(-1).drones)svg+='<polyline stroke="#ff6070" fill="none" stroke-width="4" stroke-dasharray="6 7" opacity="'+(1-position/8)+'" points="'+[[d.x*40+20,d.y*40+20],...d.path.map(xy)].join(' ')+'"/>'
 }
 if(stage!=='intel'){
  const anchors=[[159,stage==='swarm'?'Haven':'× Haven',stage==='swarm'?gold:red]]
  if(stage!=='swarm')result.zones.forEach((z,i)=>anchors.push([z.pos[1]*20+z.pos[0],z.name+' '+(z.slots?frame.arrivals[i]+'/'+z.slots:'closed'),z.slots?gold:red]))
  for(const [k,name,c] of anchors){
   const [x,y]=xy(k)
   svg+='<circle cx="'+x+'" cy="'+y+'" r="15" fill="none" stroke="'+c+'" stroke-width="4"/><text x="'+(x>700?x-16:x)+'" y="'+(y-20)+'" text-anchor="'+(x>700?'end':'middle')+'" font-size="19" stroke="#03040a" stroke-width="5" paint-order="stroke" fill="'+c+'">'+name+'</text>'
  }
 }
 frame.drones.forEach((d,i)=>{
  const [x,y]=xy(d.y*20+d.x),c=['#53e8f7','#be95ff','#a9f6bf','#fff'][i]
  svg+='<polyline fill="none" stroke="'+c+'" stroke-width="4" stroke-dasharray="8 4" points="'+[[x,y],...d.path.map(xy)].join(' ')+'"/><g transform="translate('+x+' '+y+')"><path d="M-13 -13L13 13M-13 13L13 -13" stroke="'+c+'" stroke-width="7"/><circle r="12" fill="#031020" stroke="'+c+'" stroke-width="2"/><text fill="white" font-size="16" text-anchor="middle" y="6">'+(i+1)+'</text></g>'
 })
 const grid=$('grid');grid.innerHTML=svg
 grid.onclick=e=>{
  const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(grid.getScreenCTM().inverse())
  if(p.x>=0&&p.y>=0&&p.x<800&&p.y<600)inspectCell(Math.floor(p.y/40)*20+Math.floor(p.x/40))
 }
 probe()
}
async function scan(live=liveMode){
 const id=++token
 show('scan',3,cyan,'Redwing · DRONE 01',tag('← Risk grid','intel()'))
 if(upload&&run&&run.scan.key.startsWith('upload/')){renderScan();return}
 ui.innerHTML=eye(live?'Running YOLOv8n on CPU…':'Synchronising drone feed…')
 try{run=await getData('api/run/'+photo+'.json'+(live?'?live=1':''))}
 catch{
  if(id===token&&stage==='scan')ui.innerHTML='<div class="window"><h2>Scan unavailable</h2><p>Check the server and YOLO installation. Cached mode uses saved model predictions.</p>'+cmd('Retry cached scan','liveMode=false;scan()')+'</div>'
  return
 }
 if(id!==token||stage!=='scan')return
 renderScan()
}
function renderScan(){
 const s=run.scan,img=upload||('api/photo/'+photo+'.jpg')
 const badge=s.mode.toUpperCase()+(s.inference_ms!=null?' · '+s.inference_ms+' ms':'')
 $('city').className=''
 ui.innerHTML='<div class="deck vision"><div class="camera"><svg viewBox="0 0 '+s.width+' '+s.height+'"><image width="'+s.width+'" height="'+s.height+'" href="'+img+'"/><path stroke="#53e8f799" stroke-dasharray="10 6" d="M0 '+s.height/2+'h'+s.width+'M'+s.width/2+' 0v'+s.height+'"/>'+s.people.map((p,i)=>{
  let [x,y,r,b]=p.box
  return '<rect class="bbox" style="animation-delay:'+(i*.065)+'s" onclick="detail('+i+')" x="'+x+'" y="'+y+'" width="'+(r-x)+'" height="'+(b-y)+'"><title>'+p.zone+' · '+pct(p.confidence)+'</title></rect>'
 }).join('')+'</svg><div class="readout">'+(upload?'Uploaded · '+esc(s.key.slice(7)):'Aerial frame '+(photo+1)+' / '+meta.keys.length)+'<b>Simulation grid · 20 × 15</b></div></div><section>'+eye(badge)+'<h2>'+s.people.length+' people detected</h2><p>Person class only. Survival and injury status are unknown. Locations map to simulated cells.</p><div class="counts">'+['A1','A2','B1','B2'].map(q=>'<span>'+q+' <b>'+s.people.filter(p=>p.zone===q).length+'</b></span>').join('')+'</div><div id="person"></div><div class="actions">'+tag('Next image →','nextPhoto()')+tag('Rescan','scan()')+(meta.local?tag(liveMode?'Mode: LIVE ⇄ cached':'Mode: CACHED ⇄ live','toggleMode()')+tag('Upload image ↑','pickImage()'):'<small>Hosted replay · live inference in Flask</small>')+(s.people.length?cmd('Deploy Iron Legion','swarmView(false)'):'<p>No targets. Select another frame.</p>')+'</div></section></div>'
 if(s.people.length)detail(0)
}
function nextPhoto(){photo=(photo+1)%meta.keys.length;clearUpload();scan()}
function clearUpload(){if(upload)URL.revokeObjectURL(upload);upload=null}
function toggleMode(){liveMode=!liveMode;clearUpload();scan()}
function pickImage(){
 const f=document.createElement('input');f.type='file';f.accept='image/*'
 f.onchange=()=>f.files[0]&&uploadImage(f.files[0]);f.click()
}
async function uploadImage(file){
 const id=++token
 ui.innerHTML=eye('Uploading · running YOLOv8n on CPU…')
 const body=new FormData();body.append('image',file)
 let r,data
 try{r=await fetch('api/detect',{method:'POST',body});data=await r.json()}catch{data={error:'Server unreachable.'}}
 if(id!==token||stage!=='scan')return
 if(!r||!r.ok){ui.innerHTML='<div class="window"><h2>Live inference failed</h2><p>'+esc(data.error||'')+' Cached playback still works.</p>'+cmd('Back to cached feed','liveMode=false;clearUpload();scan()')+'</div>';return}
 clearUpload();upload=URL.createObjectURL(file);run=data;renderScan()
}
function detail(i){
 const p=run.scan.people[i]
 document.querySelectorAll('.bbox').forEach((el,j)=>el.classList.toggle('active',i===j))
 $('person').innerHTML='<div class="readout">'+tag('‹','detail('+(i+run.scan.people.length-1)%run.scan.people.length+')')+' #'+(i+1)+' · '+p.zone+' · XY '+p.x+', '+p.y+' · '+pct(p.confidence)+tag('›','detail('+(i+1)%run.scan.people.length+')')+'</div>'
}
const sequence=()=>stage==='swarm'?run.before:run.branches[choice].frames
function swarmView(revised){
 show(revised?'route':'swarm',revised?6:4,cyan,(meta.local?'Flask simulation':'Recorded simulation')+' · A*',revised?tag('Change plan','crisis()'):tag('← Drone feed','scan()'))
 ui.innerHTML='<div class="deck">'+gridMarkup()+'<section><div class="eyebrow" id="tick"></div><h2 id="totals"></h2><div id="roster"></div><details><summary>Inspect selected zone</summary><div id="probe"></div></details><input id="scrub" aria-label="Mission tick" type="range" min="0" value="0" oninput="seekTick(this.value)"><div class="actions" id="playback"></div><div id="next"></div></section></div>'
 position=0;playing=true;renderTick();schedule()
}
let clock
function schedule(){
 clearTimeout(clock)
 if(playing)clock=setTimeout(()=>{if(!['swarm','route'].includes(stage))return;position++;renderTick();schedule()},stage==='route'&&position===0?1400:300/speed)
}
function toggle(){playing=!playing;renderTick();schedule()}
function seekTick(value){playing=false;position=+value;renderTick();schedule()}
function faster(){speed=speed===1?3:1;renderTick();schedule()}
function finish(){position=sequence().length-1;renderTick();schedule()}
function renderTick(){
 const before=stage==='swarm',last=position>=sequence().length-1
 if(last)playing=false
 frame=sequence()[position];drawGrid()
 $('scrub').max=sequence().length-1;$('scrub').value=position
 $('tick').textContent='Tick '+frame.tick+' · '+frame.replans+' replans'
 $('totals').textContent=frame.safe+' / '+(before?run.scan.people.length:result.total)+(before?' at Haven':' sheltered')
 $('roster').innerHTML=frame.drones.map((d,i)=>'<div class="readout">Mk '+(i+1)+' · '+d.status.replace('_',' ')+' '+(d.target==null?'':'#'+(d.target+1))+'<b>'+d.cargo+' / '+(before?2:1)+' aboard</b></div>').join('')+'<p>Gold dots show waiting groups. Coloured tracks are A* routes. '+(before?'16 existing residents occupy Haven.':position<8?'Dashed red routes are cancelled. Haven is offline.':'One reserved kit per crossing.')+'</p>'
 $('playback').innerHTML=last?'':tag(playing?'Ⅱ Pause':'▷ Resume','toggle()')+tag(speed+'× speed','faster()')+tag('Skip to outcome','finish()')
 $('next').innerHTML=last?(before?cmd('Simulate Haven collapse','fall()'):cmd('Return to orbit','ending()')):''
}
function fall(){
 show('fall',5,red,'Priority transmission')
 const n=run.before.at(-1).safe
 ui.innerHTML='<div class="window">'+eye('Haven · Unsafe / 0 beds')+'<h2>Haven has fallen.</h2><p>All 48 beds are offline. '+n+' evacuees and 16 residents must leave. '+(run.scan.people.length-n)+' people remain outside. The original corridor can no longer shelter anyone.</p><p>Earth-1610 is losing its shield. Meridian needs power from the same 36 units that fund crossings.</p>'+cmd('Assess alternatives','crisis()')+'</div>'
}
function crisis(){
 show('choice',6,gold,'Reserve · 36 units')
 ui.innerHTML='<div class="window">'+eye('Command decision')+'<h2>Who gets the next crossing?</h2><p>Each crossing costs one unit. Each occupied origin gets one placement first, then remaining kits follow weighted demand.</p><div class="options">'+run.branches.map(({plan:p},i)=>'<button onclick="report('+i+')"><small>0'+(i+1)+' / '+p.shield+' shield units</small>'+p.policy+'<span>'+['Prioritise remaining field groups. Meridian closes.','Prioritise displaced residents. Restore Meridian permanently.','Keep base priorities. Hold Meridian open for four crossings.'][i]+'</span><b>'+p.planned+' / '+p.total+' planned →</b></button>').join('')+'</div></div>'
}
function table(cols,rows){
 return '<div class="scroll"><table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>'
}
function report(i,review=false){
 choice=i;result=run.branches[i].plan
 const r=result,z=r.zones,stock=['Beds','Meals','Power','Meds']
 show(review?'review':'plan',review?7:6,gold,review?'Mission review':'Projection')
 const gap=stock.map((s,j)=>s+' '+Math.max(0,r.total-z.reduce((a,v)=>a+(v.slots?v.stock[j]:0),0))).join(' · ')
 ui.innerHTML='<div class="window">'+eye(r.policy+(review?' / Actual arrivals':' / Simulated projection'))+'<h2>'+r.saved+' sheltered · '+r.unmet+' unmet</h2><p>Haven before collapse could cover '+Math.min(48,r.total)+' of '+r.total+'. After collapse the original plan covers 0. New plan reserves '+r.planned+' kits. '+r.displaced+' people were displaced.</p>'+
 table(['Shelter',...stock,'Safe slots'],[['Haven × unsafe',0,0,0,0,0],...z.map(v=>[v.name+' · '+v.world,...v.stock.map(n=>v.slots?v.used+'/'+n:'Closed'),v.slots])])+
 '<p>Used / available per shelter. Reserve used for shielding '+r.shield+', transfers '+r.saved+', unused '+(36-r.saved-r.shield)+'. Shortfalls against all demand · '+gap+' · Crossings '+Math.max(0,r.total-r.energy)+'. Local limits can leave surplus elsewhere.</p>'+
 '<details><summary>Priority, fairness and unmet needs by origin</summary><p>Population × severity × (1 + simulated injury ratio). Haven weight × '+[.55,2,1][i]+'. One complete kit per populated origin first, then weighted by remaining priority.</p>'+
 table(['Origin','People','Risk','Injury','Score','Quota','Served','Unmet'],r.groups.map(g=>[g.name,g.n,g.severity,pct(g.ratio),g.score,g.quota,g.served,g.n-g.served]))+
 table(['Destination',...r.groups.map(g=>g.name)],z.map(v=>[v.name,...r.groups.map(g=>v.origins[g.name]||0)]))+'</details><div class="actions">'+(review?cmd('Return to ending','ending()'):cmd('Activate new routes','swarmView(true)'))+tag('Change allocation','crisis()')+'</div></div>'
}
function ending(){
 show('end',7,gold,'Mission complete',tag('↻ Restart','intro()'))
 const st=worlds.map((w,i)=>i===0?0:i===2?result.stability:w[2])
 ui.innerHTML='<section class="summary">'+eye(result.policy)+'<b>'+result.saved+' sheltered</b>'+st.filter(n=>n>=70).length+' stable realities · '+st.filter(n=>!n).length+' lost · '+st.filter(n=>n>0&&n<70).length+' at risk<p>“The gates are holding. '+(result.unmet?result.unmet+' still need a way home.':'Everyone has a place tonight.')+'”</p><div class="actions">'+cmd('Review mission','report(choice,true)')+tag('Explore alternate timeline','crisis()')+tag('Another photograph','nextPhoto()')+'</div></section>'
}
window.addEventListener('resize',camera)
intro()
