import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import type {Preview} from './Plan'
import {testing,transfers} from './mesh'
import {benchmark} from './bridge'
import {observeSize,relative} from './dpi'

let renderer:T.WebGLRenderer|undefined
function sharedRenderer(){
  if(renderer)return renderer
  const canvas=document.createElement('canvas')
  const context=canvas.getContext('webgl2',{antialias:true,alpha:true})
  if(!context)return
  renderer=new T.WebGLRenderer({canvas,context,alpha:true,antialias:true})
  return renderer
}
window.addEventListener('pagehide',()=>{renderer?.dispose();renderer?.forceContextLoss();renderer=undefined})
export const views=['等轴','XY','XZ','YZ','复位']
const directions=[[1,-1,1],[0,-1e-6,1],[0,-1,0],[1,0,0]]

function pixels(r:T.WebGLRenderer){
  const gl=r.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight
  const bytes=new Uint8Array(w*h*4)
  gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,bytes)
  let occupied=0,hash=0,nearest=Infinity,x=0,y=0
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const index=4*(j*w+i)
    if(bytes[index+3]<250)continue
    occupied++
    hash=Math.imul(hash^index^bytes[index]<<16^bytes[index+1]<<8^bytes[index+2],16777619)>>>0
    const distance=(i-.47*w)**2+(j-.53*h)**2
    if(distance<nearest&&i>3&&i<w-4&&j>3&&j<h-4&&[-3,3,-3*w,3*w].every(k=>bytes[index+4*k+3]===255)){
      nearest=distance;x=(i+.5)/w;y=1-(j+.5)/h
    }
  }
  return {occupied,hash,x,y,geometries:r.info.memory.geometries,textures:r.info.memory.textures,transfers:{...transfers}}
}
declare global {interface Window {tm1Rotate?:()=>number;tm1Pixels?:()=>ReturnType<typeof pixels>;tm1GPU?:()=>{geometries:number;textures:number}}}

export function viewport(target:HTMLDivElement,grid:Preview,onHit:(hit?:T.Intersection)=>void,onLost:()=>void){
  let moveSlice:((axis:number,position:number)=>void)|undefined
  const r=sharedRenderer()
  if(!r||r.getContext().isContextLost())return
  const canvas=r.domElement
  target.prepend(canvas)
  const scene=new T.Scene(),group=new T.Group(),camera=new T.OrthographicCamera()
  const diag=Math.hypot(...grid.domain_m)
  group.position.fromArray(grid.domain_m).multiplyScalar(-.5)
  scene.add(group,camera,new T.HemisphereLight(0xffffff,0xc0ccc9,1.55))
  const light=new T.DirectionalLight(0xffffff,2.25)
  light.position.set(-.4,.6,1);camera.add(light)
  camera.up.set(0,0,1);camera.near=.01*diag;camera.far=6*diag
  const controls=new OrbitControls(camera,canvas)
  controls.enablePan=false;controls.minZoom=.4;controls.maxZoom=8
  const ports=grid.ports.map(port=>{
    const box=document.createElement('div'),text=document.createElement('span'),line=document.createElement('i')
    box.className='port-tag '+port.side.toLowerCase()
    text.textContent=port.side+(port.role==='inlet'?' 入口':' 出口')
    box.dataset.port=port.face;box.append(text,line);target.appendChild(box)
    const origin=new T.Vector3().fromArray(port.physical_opening.center_m).add(group.position)
    const offset=new T.Vector3().fromArray(port.flow_direction).multiplyScalar((port.role==='inlet'?-1:1)*diag*.09)
    return {box,line,origin,end:origin.clone().add(offset),inlet:port.role==='inlet'}
  })
  const marker=document.createElement('i');marker.className='probe';marker.hidden=true;target.appendChild(marker)
  let point:T.Vector3|undefined
  function project(p:T.Vector3){
    const v=p.clone().project(camera)
    return [(v.x+1)*target.clientWidth/2,(1-v.y)*target.clientHeight/2]
  }
  function render(){
    r!.render(scene,camera)
    const w=target.clientWidth,h=target.clientHeight,used:number[][]=[]
    for(const {box,line,origin,end,inlet} of ports){
      const [x,y]=project(origin),[u,v]=project(end),a=u-x,b=v-y,length=Math.hypot(a,b)
      const left=T.MathUtils.clamp(u+(a<0?-54:4),2,Math.max(2,w-56))
      const top=T.MathUtils.clamp(v-11,2,Math.max(2,h-24))
      let slot:number|undefined
      for(const offset of [0,24,-24,48,-48,72,-72]){
        const t=top+offset
        if(t>=0&&t+22<=h&&!used.some(([i,j])=>Math.abs(i-left)<56&&Math.abs(j-t)<23)){slot=t;break}
      }
      box.hidden=slot===undefined||x<0||y<0||x>w||y>h
      if(box.hidden)continue
      used.push([left,slot!]);box.style.transform=`translate(${left}px,${slot}px)`
      // Keep the arrow on the physical flow axis when the label moves.
      line.hidden=length<3
      line.style.width=length+'px'
      line.style.transform=`translate(${(inlet?u:x)-left}px,${(inlet?v:y)-slot!}px) rotate(${Math.atan2(b,a)+(inlet?Math.PI:0)}rad)`
      const toward=end.clone().sub(origin).dot(camera.position)*(inlet?-1:1)>0
      box.dataset.axial=length<3?(toward?'⊙':'⊗'):''
    }
    marker.hidden=!point
    if(point){const [x,y]=project(point);marker.style.left=x+'px';marker.style.top=y+'px'}
  }
  function orient(index:number){
    camera.position.fromArray(directions[index]??directions[0]).normalize().multiplyScalar(3*diag)
    camera.zoom=1;camera.updateProjectionMatrix();controls.update();render()
  }
  function resize(){
    const w=target.clientWidth,h=target.clientHeight
    if(!w||!h)return
    const radius=.64*diag*Math.max(1,h/w)
    camera.left=-radius*w/h;camera.right=radius*w/h;camera.top=radius;camera.bottom=-radius
    const dpr=Math.min(devicePixelRatio,2)
    if(r!.getPixelRatio()!==dpr)r!.setPixelRatio(dpr)
    camera.updateProjectionMatrix();r!.setSize(w,h);render()
  }
  const unobserve=observeSize(target,resize)
  function intersect(e:MouseEvent){
    const rect=canvas.getBoundingClientRect(),ray=new T.Raycaster()
    const [u,v]=relative(e,rect)
    ray.setFromCamera(new T.Vector2(2*u-1,2*v-1),camera)
    return ray.intersectObjects(group.children,false)[0]
  }
  let down:number[]|undefined,drag:((e:PointerEvent)=>void)|undefined
  function start(e:PointerEvent){
    down=[e.clientX,e.clientY]
    if(!moveSlice||!e.shiftKey||e.button!==0)return
    const hit=intersect(e)
    if(hit?.faceIndex==null)return
    const axis=Math.floor(hit.faceIndex/2),span=grid.domain_m[axis]
    const offset=new T.Vector3().setComponent(axis,span)
    const [x,y]=project(hit.point),[u,v]=project(hit.point.clone().add(offset))
    const dx=u-x,dy=v-y,scale=dx*dx+dy*dy
    if(scale<4)return
    const origin=group.worldToLocal(hit.point.clone()).getComponent(axis)
    e.stopImmediatePropagation();canvas.setPointerCapture(e.pointerId)
    drag=next=>moveSlice?.(axis,origin+span*((next.clientX-e.clientX)*dx+(next.clientY-e.clientY)*dy)/scale)
  }
  function move(e:PointerEvent){drag?.(e)}
  function stop(){drag=undefined}
  function click(e:MouseEvent){
    const start=down;down=undefined
    if(start&&Math.hypot(start[0]-e.clientX,start[1]-e.clientY)>4)return
    onHit(intersect(e))
  }
  controls.addEventListener('change',render)
  canvas.addEventListener('pointerdown',start,true);canvas.addEventListener('click',click)
  canvas.addEventListener('pointermove',move);canvas.addEventListener('lostpointercapture',stop)
  canvas.addEventListener('webglcontextlost',onLost)
  orient(0);resize()
  if(testing)window.tm1Pixels=()=>{render();return pixels(r)}
  if(testing||benchmark)window.tm1GPU=()=>({...r.info.memory})
  if(benchmark)window.tm1Rotate=()=>{
    const before=r.info.render.frame
    controls.autoRotate=true;controls.update(1/60);controls.autoRotate=false
    if(r.info.render.frame!==before+1||!r.info.render.triangles)throw Error('相机旋转未触发有效绘制')
    return r.info.render.triangles
  }
  return {group,render,orient,slices(fn?:typeof moveSlice){moveSlice=fn;if(!fn)stop()},mark(p?:number[]){point=p?new T.Vector3().fromArray(p).add(group.position):undefined;render()},
    dispose(){
      delete window.tm1Pixels
      delete window.tm1Rotate;unobserve();controls.removeEventListener('change',render);controls.dispose()
      canvas.removeEventListener('pointerdown',start,true);canvas.removeEventListener('click',click)
      canvas.removeEventListener('pointermove',move);canvas.removeEventListener('lostpointercapture',stop)
      canvas.removeEventListener('webglcontextlost',onLost)
      for(const {box} of ports)box.remove()
      marker.remove();canvas.remove();scene.clear();group.clear();r.renderLists.dispose()
    }}
}
