let keys=[],timer=null,busy=false,image
const frame=$('frame'),split=$('split')
function switchTo(m){
 mode=m;for(let id of ['orb','sat','pov'])$(id).classList.toggle('active',id===m)
 $('map').hidden=m==='pov';$('photo').hidden=m!=='pov';$('reset').hidden=m==='pov'
 $('hud').hidden=m==='pov';$('hud').textContent=m==='orb'?'ORBIT  /  SIMULATED FLIGHT':'N ↑  /  TOP DOWN'
 $('tip').textContent=m==='pov'?'Recorded aerial photo • box labels show detection ID, zone and confidence.':'Amber dots = people · Red = high risk · Orange = elevated · Green = lower risk. '+(m==='orb'?'Drag to orbit. Scroll to zoom.':'North up. Scroll to zoom.')
}
for(let m of ['orb','sat','pov'])$(m).onclick=()=>switchTo(m)
$('reset').onclick=()=>view.reset()
function paint(d){
 const c=$('photo'),a=c.getContext('2d'),w=c.width=d.width,h=c.height=d.height,s=Math.max(1,w/1100)
 a.drawImage(image,0,0,w,h);a.fillStyle='#78ffefaa';a.fillRect(w/2,0,s,h);a.fillRect(0,h/2,w,s)
 a.font='bold '+16*s+'px monospace'
 for(let i=0;i<4;i++){let x=i%2*w/2,y=Math.floor(i/2)*h/2;a.fillStyle='#092334e6';a.fillRect(x,y,92*s,28*s);a.fillStyle='#6dffe1';a.fillText(d.zones[i].zone_id+' · '+d.zones[i].people_detected,x+8*s,y+20*s)}
 a.font='bold '+12*s+'px monospace';a.lineWidth=2*s
 const taken=[]
 for(let p of d.detections){
  let [x,y,r,b]=p.bbox_px
  a.strokeStyle='#ff345c';a.strokeRect(x,y,r-x,b-y)
  let str=p.id+' '+p.zone_id+' '+Math.round(p.confidence*100)+'%',tw=a.measureText(str).width+6*s,l=Math.min(x,w-tw),top=Math.max(0,y-17*s)
  for(let k=0;k<4&&taken.some(([i,j])=>Math.abs(l-i)<tw&&Math.abs(top-j)<17*s);k++)top=Math.max(0,top-17*s)
  taken.push([l,top]);a.fillStyle='#ac1438eb';a.fillRect(l,top,tw,17*s);a.fillStyle='white';a.fillText(str,l+3*s,top+13*s)
 }
}
function show(d){
 report=d;view?.update(d);paint(d)
 $('count').textContent=d.people_detected;$('total').textContent=d.zones.filter(z=>z.people_detected).length+' / 4 occupied zones'
 $('risk').textContent=d.risk_source.toUpperCase()+' RISK'
 $('mode').textContent=d.mode.startsWith('live')?'LIVE RUN':'REPLAY'
 $('rows').innerHTML=d.zones.map(z=>'<tr><td>'+z.zone_id+'</td><td>'+z.people_detected+'</td><td>'+(z.average_confidence===null?'—':Math.round(z.average_confidence*100)+'%')+'</td><td style="color:'+(z.risk_score>=.8?'#ff7785':z.risk_score>=.5?'#ffbd61':'#62f3cc')+'">'+Math.round(z.risk_score*100)+'%</td></tr>').join('')
 $('order').textContent=d.priority_order.join(' → ')||'Review frame manually'
 $('status').textContent='✓ COMMAND RECEIVED  /  SCAN '+d.scan_id+'  /  '+d.width+' × '+d.height
}
async function scan(live=false){
 if(busy)return;busy=true
 let controls=[frame,split,$('next'),$('scan'),$('export')]
 controls.forEach(el=>el.disabled=true)
 $('status').textContent=live?'Running YOLO on CPU…':'Loading observation…'
 if(view)$('error').textContent=''
 try{
  const img=new Image();img.src='/static/images/'+frame.value;await img.decode()
  const r=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({frame:frame.value,live})})
  const d=await r.json();if(!r.ok)throw Error(d.error)
  image=img;show(d)
 }catch(e){$('error').textContent=e.message;$('status').textContent='Scan failed • previous result retained';stop()}
 finally{busy=false;controls.forEach(el=>el.disabled=false);$('export').disabled=!report}
}
function populate(){
 let list=keys.filter(k=>k.startsWith(split.value+'/'))
 list.sort((a,b)=>Number(b.includes('0000346_03921'))-Number(a.includes('0000346_03921')))
 frame.replaceChildren(...list.map(k=>new Option(k.split('/')[1],k)));scan()
}
function next(){if(!busy){frame.selectedIndex=(frame.selectedIndex+1)%frame.length;scan()}}
function stop(){clearInterval(timer);timer=null;$('auto').textContent='▷ Patrol'}
$('auto').onclick=()=>{if(timer)return stop();timer=setInterval(next,5500);$('auto').textContent='Ⅱ Pause'}
$('scan').onclick=()=>{stop();switchTo('pov');scan(true)}
$('next').onclick=next;split.onchange=populate;frame.onchange=()=>scan()
$('api').onclick=()=>window.open('/api/command','_blank','noopener')
$('export').onclick=()=>{if(!report)return;let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));a.download='Earth838_scan_'+report.scan_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)}
switchTo(mode)
fetch('/api/frames').then(r=>r.json()).then(k=>{keys=k;populate()}).catch(()=>{$('error').textContent='Cannot load catalog. Start app.py.'})
setInterval(async()=>{if(!report||busy)return;try{const d=await (await fetch('/api/command')).json();if(!busy&&d&&d.scan_id===report.scan_id&&JSON.stringify(d.zones)!==JSON.stringify(report.zones))show(d)}catch{}},2000)
