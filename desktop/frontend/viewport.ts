import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import type {Preview} from './Plan'
import {testing,transfers} from './mesh'
import {benchmark} from './bridge'
import {observeSize,relative} from './dpi'
import {guides,triad,chipSlot} from './guides'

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
  const scene=new T.Scene(),root=new T.Group(),data=new T.Group(),camera=new T.OrthographicCamera()
  const diag=Math.hypot(...grid.domain_m),helpers=guides(grid),axes=triad()
  root.position.fromArray(grid.domain_m).multiplyScalar(-.5)
  root.add(data,helpers.group);scene.add(root,camera);target.append(axes.svg)
  camera.up.set(0,0,1);camera.near=.01*diag;camera.far=6*diag
  const controls=new OrbitControls(camera,canvas)
  controls.enablePan=false;controls.minZoom=.4;controls.maxZoom=8
  let showPorts=true
  const ports=helpers.ports.map(({port,inner,outer,inlet})=>{
    const box=document.createElement('div')
    box.className='port-tag '+port.side.toLowerCase()
    box.textContent=port.side+(inlet?' 入口':' 出口')
    box.dataset.port=port.face;target.appendChild(box)
    return {box,origin:inner.clone().add(root.position),end:outer.clone().add(root.position),inlet}
  })
  const marker=document.createElement('i');marker.className='probe';marker.hidden=true;target.appendChild(marker)
  let point:T.Vector3|undefined
  function project(p:T.Vector3){
    const v=p.clone().project(camera)
    return [(v.x+1)*target.clientWidth/2,(1-v.y)*target.clientHeight/2]
  }
  // Cache the floating controls in canvas CSS pixels, outside the rotation loop.
  const overlays=target.parentElement!.querySelectorAll('.angles, .scale')
  let reserved:number[][]=[]
  function render(){
    r!.render(scene,camera)
    axes.draw(camera)
    const w=target.clientWidth,h=target.clientHeight,used=[[0,h-100,100,h],...reserved]
    const corners=helpers.corners.map(p=>project(p.clone().add(root.position)))
    const anchors=ports.map(({origin,end})=>{
      const [x,y]=project(origin),[u,v]=project(end)
      used.push([Math.min(x,u)-4,Math.min(y,v)-4,Math.max(x,u)+4,Math.max(y,v)+4])
      return [x,y,u,v]
    })
    ports.forEach(({box,origin,end,inlet},i)=>{
      const [x,y,u,v]=anchors[i]
      const slot=showPorts&&x>=0&&x<=w&&y>=0&&y<=h&&chipSlot([x,y],[u,v],w,h,corners,used)
      box.hidden=!slot
      if(!slot)return
      const [cx,cy]=slot
      used.push([cx-38,cy-15,cx+38,cy+15]);box.style.transform=`translate(${cx}px,${cy}px) translate(-50%,-50%)`
      const toward=end.clone().sub(origin).dot(camera.position)*(inlet?-1:1)>0
      box.dataset.axial=Math.hypot(u-x,v-y)<3?(toward?'⊙':'⊗'):''
    })
    marker.hidden=!point
    if(point){const [x,y]=project(point);marker.style.left=x+'px';marker.style.top=y+'px'}
  }
  function orient(index:number){
    // Look across the pores instead of straight down the lattice diagonal.
    camera.position.fromArray(directions[index]??[.57,-1,.97]).normalize().multiplyScalar(3*diag)
    camera.zoom=1;camera.updateProjectionMatrix();controls.update();render()
  }
  function resize(){
    const w=target.clientWidth,h=target.clientHeight
    if(!w||!h)return
    const rect=target.getBoundingClientRect()
    reserved=Array.from(overlays,el=>{
      const b=el.getBoundingClientRect()
      return [b.left-rect.left-5,b.top-rect.top-5,b.right-rect.left+5,b.bottom-rect.top+5]
    })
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
    return ray.intersectObjects(data.children,false)[0]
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
    const origin=data.worldToLocal(hit.point.clone()).getComponent(axis)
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
  orient(4);resize()
  if(testing)window.tm1Pixels=()=>{
    // Select a probe pixel on the data alone, never on a guide.
    helpers.group.visible=false
    try{r.render(scene,camera);return pixels(r)}finally{helpers.group.visible=true;render()}
  }
  if(testing||benchmark)window.tm1GPU=()=>({...r.info.memory})
  if(benchmark)window.tm1Rotate=()=>{
    const before=r.info.render.frame
    controls.autoRotate=true;controls.update(1/60);controls.autoRotate=false
    if(r.info.render.frame!==before+1||!r.info.render.triangles)throw Error('相机旋转未触发有效绘制')
    return r.info.render.triangles
  }
  return {data,render,orient,guides(show:boolean,planes?:T.BufferGeometry){showPorts=show;helpers.update(show,planes)},
    slices(fn?:typeof moveSlice){moveSlice=fn;if(!fn)stop()},mark(p?:number[]){point=p?new T.Vector3().fromArray(p).add(root.position):undefined;render()},
    dispose(){
      delete window.tm1Pixels
      delete window.tm1Rotate;unobserve();controls.removeEventListener('change',render);controls.dispose()
      canvas.removeEventListener('pointerdown',start,true);canvas.removeEventListener('click',click)
      canvas.removeEventListener('pointermove',move);canvas.removeEventListener('lostpointercapture',stop)
      canvas.removeEventListener('webglcontextlost',onLost)
      for(const {box} of ports)box.remove()
      axes.svg.remove();helpers.dispose();marker.remove();canvas.remove();scene.clear();data.clear();r.renderLists.dispose()
    }}
}
