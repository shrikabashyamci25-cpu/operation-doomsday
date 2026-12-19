const $=id=>document.getElementById(id)
let mode='orb',view,report
function buildCity(){
 const T=THREE,canvas=$('map'),renderer=new T.WebGLRenderer({canvas,antialias:true}),scene=new T.Scene(),camera=new T.OrthographicCamera(-300,300,300,-300,1,2400)
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setClearColor(0x091522)
 const cube=new T.BoxGeometry(),basic=color=>new T.MeshBasicMaterial({color})
 function box(parent,x,y,z,w,h,d,m){let o=new T.Mesh(cube,m);o.scale.set(w,h,d);o.position.set(x,y,z);parent.add(o);return o}
 const grid=new T.GridHelper(1100,55,0x234455,0x162e40);grid.position.y=-3;scene.add(grid)
 box(scene,0,-2,0,404,4,404,basic(0x203449))
 let seed=83;function rand(){seed=seed*16807%2147483647;return seed/2147483647}
 scene.add(new T.HemisphereLight(0xccedff,0x385370,1.8))
 const light=new T.DirectionalLight(0xd9efff,2.1);light.position.set(-140,210,85);scene.add(light)
 const road=basic(0x496375),slab=basic(0x31495a),roof=basic(0x527087)
 for(let i=-200;i<=200;i+=50){
  box(scene,i,.25,0,.55,.1,400,road);box(scene,0,.25,i,400,.1,.55,road)
 }
 let block=[],mat=new T.MeshLambertMaterial()
 for(let x=-175;x<200;x+=50)for(let z=-175;z<200;z+=50){
  box(scene,x,.4,z,41,.75,41,slab)
  for(let a of [-10,10])for(let b of [-10,10]){
   if(rand()<.14)continue
   let h=3+Math.pow(rand(),2.8)*52,w=11+rand()*7,d=11+rand()*7
   block.push([x+a,h/2+1,z+b,w,h,d,[0x456078,0x304a63,0x597188,0x3a576b][Math.floor(rand()*4)]])
   block.push([x+a,h+1.2,z+b,w+.35,.8,d+.35,0x7896ab])
   block.push([x+a+2,h+2.4,z+b,5,2,6,0x3a5269])
   for(let y=5;y<h;y+=5)block.push([x+a,y,z+b,w+.12,1.4,d+.12,rand()<.13?0x70afbe:0x213747])
  }
 }
 let mesh=new T.InstancedMesh(cube,mat,block.length),tmp=new T.Object3D()
 block.forEach(([x,y,z,w,h,d,c],i)=>{tmp.position.set(x,y,z);tmp.scale.set(w,h,d);tmp.updateMatrix();mesh.setMatrixAt(i,tmp.matrix);mesh.setColorAt(i,new T.Color(c))});scene.add(mesh)
 function overlay(obj){obj.material.depthTest=false;obj.material.transparent=true;obj.renderOrder=4;return obj}
 function label(name,x,z){
  let c=document.createElement('canvas');c.width=120;c.height=70;let a=c.getContext('2d')
  a.fillStyle='#081927ed';a.fillRect(0,0,120,70);a.fillStyle='#c6efff';a.font='bold 46px monospace';a.fillText(name,30,51)
  let o=overlay(new T.Sprite(new T.SpriteMaterial({map:new T.CanvasTexture(c)})));o.position.set(x,3,z);o.scale.set(40,23,1);scene.add(o)
 }
 let sectors=[]
 for(let i=0;i<4;i++){
  let x=i%2?100:-100,z=i<2?-100:100
  let m=new T.MeshBasicMaterial({transparent:true,opacity:.21,depthTest:false,depthWrite:false})
  let plane=new T.Mesh(new T.PlaneGeometry(198,198),m);plane.rotation.x=-Math.PI/2;plane.position.set(x,1,z);scene.add(plane);sectors.push(m)
  label(['A1','A2','B1','B2'][i],x+Math.sign(x)*76,z+Math.sign(z)*83)
 }
 let axis=basic(0x9ccddf)
 overlay(box(scene,0,1,0,400,.25,1,axis));overlay(box(scene,0,1,0,1,.25,400,axis))
 const pins=new T.Group();scene.add(pins)
 let ball=new T.SphereGeometry(4.1,12,8),amber=basic(0xffbd43),halo=basic(0x4b2207)
 function update(d){
  pins.clear();d.zones.forEach((z,i)=>sectors[i].color.set(z.risk_score>=.8?0xf54855:z.risk_score>=.5?0xffaa41:0x14e9ae))
  for(let p of d.detections){
   for(let m of [halo,amber]){
    let o=overlay(new T.Mesh(ball,m));o.position.set(p.coordinates[0]-200,2,p.coordinates[1]-200)
    if(m===halo)o.scale.setScalar(1.45);else o.renderOrder=6
    pins.add(o)
   }
  }
 }
 const drone=new T.Group(),cyan=basic(0x52ffe2);scene.add(drone)
 box(drone,0,0,0,9,5,16,basic(0xf7ffff))
 for(let x of [-9,9])for(let z of [-9,9]){
  box(drone,x/2,0,z/2,2,2,15,cyan).rotation.y=Math.sign(x*z)*Math.PI/4
  let ring=new T.Mesh(new T.TorusGeometry(5,1,6,18),cyan);ring.rotation.x=Math.PI/2;ring.position.set(x,1,z);drone.add(ring)
 }
 const beam=new T.Mesh(new T.ConeGeometry(34,85,28,1,true),new T.MeshBasicMaterial({color:0x42ffdc,opacity:.19,transparent:true,side:T.DoubleSide,depthWrite:false}));beam.position.y=-43;drone.add(beam)
 let az=.55,el=.75,zoom=1,drag,last=0
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
 canvas.onpointermove=e=>{if(!drag||mode!=='orb')return;az-=(e.clientX-drag[0])*.009;el=Math.min(1.53,Math.max(.24,el+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY]}
 canvas.onlostpointercapture=()=>drag=null
 canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(3,Math.max(.6,zoom*Math.exp(-e.deltaY*.001)))}
 function draw(t){
  requestAnimationFrame(draw);if(mode==='pov'||t-last<32)return;last=t
  let w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return
  if(canvas.width!==Math.floor(w*renderer.getPixelRatio())||canvas.height!==Math.floor(h*renderer.getPixelRatio()))renderer.setSize(w,h,false)
  let sat=mode==='sat',a=sat?0:az,e=sat?Math.PI/2-.0001:el,s=(sat?220:288)*Math.max(1,h/w)/zoom
  Object.assign(camera,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});camera.updateProjectionMatrix()
  camera.position.set(800*Math.cos(e)*Math.sin(a),800*Math.sin(e),800*Math.cos(e)*Math.cos(a));camera.lookAt(0,0,0)
  let u=t/5700;drone.position.set(140*Math.sin(u),86,118*Math.sin(2*u));drone.rotation.y=Math.atan2(140*Math.cos(u),236*Math.cos(2*u))
  renderer.render(scene,camera)
 }
 requestAnimationFrame(draw)
 return {update,reset(){az=.55;el=.75;zoom=1}}
}
try{view=buildCity()}catch(e){console.error(e);mode='pov';$('error').textContent='3D requires WebGL. Drone POV is available.';$('orb').disabled=$('sat').disabled=true}
