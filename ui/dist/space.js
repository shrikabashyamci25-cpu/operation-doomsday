const $=id=>document.getElementById(id), reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
const worlds=[
 ['Earth-838','03',18,48,46,31,'#ff394f'],
 ['Earth-616','93',92,17,37,18,'#53e8f7'],
 ['Earth-1610','d2',54,74,26,13,'#f4c477'],
 ['Earth-10005','1d',78,82,62,17,'#53e8f7'],
 ['Earth-199999','9d',29,27,70,11,'#ff5978'],
 ['Earth-65','44',86,59,75,9,'#9162ff']]
let seed=835
const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
function sky(){
 const c=$('sky'),w=c.width=1800,h=c.height=1100,x=c.getContext('2d')
 x.fillStyle='#03040a';x.fillRect(0,0,w,h)
 const glow=(a,b,r,color)=>{let g=x.createRadialGradient(a,b,0,a,b,r);g.addColorStop(0,color);g.addColorStop(1,'transparent');x.fillStyle=g;x.fillRect(a-r,b-r,2*r,2*r)}
 x.globalCompositeOperation='lighter'
 for(let i=0;i<4300;i++){
  let a=rand()*w,b=810-a*.31+(rand()+rand()+rand()-1.5)*235+55*Math.sin(a/193)
  glow(a,b,10+rand()**3*150,i%3?'#49268208':'#2747890c')
 }
 for(let i=0;i<6600;i++){
  let a=rand()*w,b=rand()*h,r=rand()**6*1.4+.25
  x.globalAlpha=.14+rand()*.78;x.fillStyle=i%4?'#d8defa':'#bca4ff'
  x.beginPath();x.arc(a,b,r,0,7);x.fill()
  if(r>1.52){glow(a,b,8,'#888fff88');x.fillRect(a-5,b,10,.4)}
 }
}
sky()
// Orthographic projection of the supplied globe faces. Reflect the unobserved
// hemisphere at the limb and shade using the rotating surface normals.
function sphere(el,file,i){
 const img=new Image(),c=el.querySelector('canvas'),ctx=c.getContext('2d')
 const n=c.width=c.height=i<2?820:460
 img.onload=()=>{
  ctx.drawImage(img,0,0,n,n)
  const src=new Uint32Array(ctx.getImageData(0,0,n,n).data.buffer)
  const frame=ctx.createImageData(n,n),dest=new Uint32Array(frame.data.buffer)
  const u=new Float32Array(n*n),v=new Float32Array(n*n)
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
   const a=x-n/2,b=y-n/2,k=y*n+x
   u[k]=a;v[k]=Math.sqrt(n*n/4-a*a-b*b)
  }
  let last=-1000
  function draw(t){
   if(t-last>95+i*24 && el.style.opacity!=='0' && !document.hidden){
    last=t
    const angle=.43*Math.sin(t*.000055+i*.15),sn=Math.sin(angle),cs=Math.cos(angle)
    for(let k=0;k<u.length;k++){
     if(v[k]>=0)dest[k]=src[k+Math.round(.967*(u[k]*cs+v[k]*sn)-u[k])]
    }
    ctx.putImageData(frame,0,0)
   }
   if(!reduced)requestAnimationFrame(draw)
  }
  draw(0)
 }
 img.src='assets/'+file+'.webp'
}
function bolt(x,y,b,d,depth=6){
 if(!depth)return 'L'+b+' '+d
 let u=(x+b)/2+(rand()-.5)*Math.hypot(b-x,y-d)*.34,v=(y+d)/2+(rand()-.5)*Math.hypot(b-x,y-d)*.25
 return bolt(x,y,u,v,depth-1)+bolt(u,v,b,d,depth-1)
}
const windows=Array.from({length:170},(_,i)=>{
 const x=43+rand()*30, y=x*.69+rand()*14-5
 return '<circle cx="'+x+'" cy="'+y+'" r="'+(.03+rand()*.13)+'" fill="#ffda91" style="animation-delay:'+rand()*3+'s"/>'
}).join('')
const nodes=worlds.map(([name,file,st,x,y,r,color],i)=>{
 const el=document.createElement('button')
 el.className='planet';el.style.setProperty('--tone',color);el.setAttribute('aria-label',name)
 el.innerHTML='<div class="globe"><canvas></canvas><div class="night"></div></div><span class="tag">'+name+'<small></small></span>'
 if(!i)el.firstChild.insertAdjacentHTML('beforeend','<svg viewBox="0 0 100 100">'+windows+'<path d="M26 0'+bolt(26,0,67,96)+'M48 47'+bolt(48,47,4,65)+'M40 31'+bolt(40,31,83,20)+'"/></svg>')
 el.onclick=()=>select(i);$('planets').append(el);sphere(el,file,i);return el
})
$('rift').innerHTML='<svg viewBox="0 0 100 100" preserveAspectRatio="none"><path d="M54 0'+bolt(54,0,50,50)+bolt(50,50,45,100)+'M50 50'+bolt(50,50,78,25)+'"/></svg>'
const mobile=()=>innerWidth<750&&innerHeight>innerWidth
function camera(){
 const m=mobile(), map=stage==='map',end=stage==='end',opening=['intro','title'].includes(stage)
 const pos=worlds.map((w,i)=>m?[[48,42,48],[19,23,23],[80,23,22],[80,64,25],[18,64,21],[49,74,16]][i]:w.slice(3,6))
 if(opening){
  pos[0]=m?[94,15,97]:[93,24,Math.max(86,innerWidth/innerHeight*61)]
  pos[1]=m?[8,89,104]:[4,82,Math.max(94,innerWidth/innerHeight*65)]
 }
 if(stage==='focus')pos[selected]=m?[50,29,66]:[32,51,73]
 if(stage==='orbit')pos[0]=m?[49,29,102]:[27,58,111]
 if(stage==='dive')pos[0]=[60,90,360]
 if(end)pos.forEach((p,i)=>{p[0]=m?[50,17,83,83,17,50][i]:[14,16,81,88,11,85][i];p[1]=m?[17,17,17,76,76,76][i]:[25,54,28,53,77,78][i];p[2]=m?14:15})
 $('planets').querySelector('svg.links')?.remove()
 let paths=''
 nodes.forEach((el,i)=>{
  let [x,y,r]=pos[i],visible=opening?i<2:map||end||stage==='focus'&&i===selected||['orbit','dive'].includes(stage)&&!i
  const lost=end&&(i===0||i===2&&!result.stability)
  el.classList.toggle('lost',lost)
  el.classList.toggle('sanctuary',end&&result.zones.some(z=>z.used&&'Earth-'+z.world===worlds[i][0]))
  el.style.setProperty('--tone',end&&i===2&&result.stability>=70?'#53e8f7':worlds[i][6])
  Object.assign(el.style,{left:x+'%',top:y+'%',width:r+'vmin',opacity:visible?'1':'0',pointerEvents:map?'auto':'none'})
  el.disabled=!map
  let label=el.querySelector('.tag')
  label.style.display=map||end?'block':'none'
  label.querySelector('small').textContent=lost?'Signal lost':end&&i===2?result.stability+'%':!i?'Critical · 18%':worlds[i][2]+'%'
  if(i&&map)paths+='M'+x+' '+y+' Q'+(x+pos[0][0])/2+' '+(y+pos[0][1]-12)/2+' '+pos[0][0]+' '+pos[0][1]
 })
 if(map)$('planets').insertAdjacentHTML('afterbegin','<svg class="links" viewBox="0 0 100 100" preserveAspectRatio="none"><path d="'+paths+'"/><path d="'+paths+'"/></svg>')
}
window.addEventListener('pointermove',e=>{
 if(!reduced&&!mobile())$('space').style.transform='translate('+(e.clientX/innerWidth-.5)*-16+'px,'+(e.clientY/innerHeight-.5)*-12+'px)'
})
