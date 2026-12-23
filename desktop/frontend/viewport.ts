import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import type {Case,Field} from './data'
import type {Preview} from './Plan'
import {testing,transfers} from './mesh'
import {benchmark} from './bridge'
import {observeSize,relative} from './dpi'
import {gizmo,guides,portLeaders,type AxisView} from './guides'
import {contactShadow,visibleHit} from './geometry'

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
// Keep the same azimuth at both poles and look across the pores on reset.
const directions={
  '+X':[1,0,0],'-X':[-1,0,0],'+Y':[0,1,0],'-Y':[0,-1,0],'+Z':[0,-1e-6,1],'-Z':[0,-1e-6,-1],
  iso:[1,-1,1],reset:[.57,-1,.97],
}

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

export function viewport(target:HTMLDivElement,grid:Preview,onHit:(hit?:T.Intersection)=>void,onLost:()=>void,onNavigate:()=>void,f?:Field,setup?:Case){
  const r=sharedRenderer()
  if(!r||r.getContext().isContextLost())return
  const canvas=r.domElement
  target.prepend(canvas)
  const scene=new T.Scene(),root=new T.Group(),data=new T.Group(),camera=new T.OrthographicCamera()
  const diag=Math.hypot(...grid.domain_m),helpers=guides(grid)
  const clip=new T.Vector4(0,0,0,1),shadow=contactShadow(grid.domain_m,clip)
  const axes=gizmo(target.parentElement!.querySelector<HTMLElement>('.gizmo-dial')!,orient)
  root.position.fromArray(grid.domain_m).multiplyScalar(-.5)
  const labels=portLeaders(helpers,root.position,f,setup)
  root.add(data,helpers.lines,shadow);scene.add(root,camera)
  if(labels.guide)target.append(labels.guide)
  target.append(labels.svg)
  camera.up.set(0,0,1);camera.near=.01*diag;camera.far=6*diag
  const controls=new OrbitControls(camera,canvas)
  controls.enablePan=false;controls.minZoom=.4;controls.maxZoom=8
  let showPorts=true,w=0,h=0
  const marker=document.createElement('i');marker.className='probe';marker.hidden=true;target.appendChild(marker)
  let point:T.Vector3|undefined
  function project(p:T.Vector3){
    const v=p.clone().project(camera)
    return [(v.x+1)*w/2,(1-v.y)*h/2]
  }
  // Cache the floating controls in canvas CSS pixels, outside the rotation loop.
  let reserved:number[][]=[]
  function render(){
    shadow.visible=data.children.length>0
    r!.render(scene,camera)
    axes.draw(camera)
    labels.draw(showPorts,camera,project,w,h,reserved)
    marker.hidden=!point
    if(point){const [x,y]=project(point);marker.style.left=x+'px';marker.style.top=y+'px'}
  }
  function orient(view:AxisView|'iso'|'reset'){
    camera.position.fromArray(directions[view]).normalize().multiplyScalar(3*diag)
    camera.zoom=1;camera.updateProjectionMatrix();controls.update();render()
  }
  function measure(){
    const rect=target.getBoundingClientRect()
    const overlays=Array.from(target.parentElement!.querySelectorAll('.gizmo, .scale, .clip-controls, .hint:not(.faded)'))
    const settings=target.closest('article')?.querySelector('.palette [role=dialog]')
    if(settings)overlays.push(settings)
    const scaleIndex=overlays.findIndex(el=>el.classList.contains('scale'))
    reserved=overlays.map(el=>{
      const b=el.getBoundingClientRect()
      return [b.left-rect.left-5,b.top-rect.top-5,b.right-rect.left+5,b.bottom-rect.top+5]
    })
    // Keep the entire bounding sphere clear of the legend at the preset zoom.
    return scaleIndex<0?w/2:reserved[scaleIndex][0]-w/2-10
  }
  function resize(){
    w=target.clientWidth;h=target.clientHeight
    if(!w||!h)return
    // Leave room for the legend without shrinking the model to a sliver on narrow screens.
    const offset=f?Math.max(0,(720-w)/4):0,clearance=measure()+offset
    const radius=diag*Math.max(.64,.64*h/w,h/(4*clearance))
    camera.left=radius*(2*offset-w)/h;camera.right=radius*(2*offset+w)/h
    camera.top=radius;camera.bottom=-radius
    const dpr=Math.min(devicePixelRatio,2)
    if(r!.getPixelRatio()!==dpr)r!.setPixelRatio(dpr)
    camera.updateProjectionMatrix();r!.setSize(w,h);render()
  }
  const unobserve=observeSize(target,resize)
  // Recheck overlays when a modal drawer or a breakpoint changes the layout.
  const layout=new MutationObserver(()=>{measure();render()})
  layout.observe(target.closest('main')!,{childList:true})
  function intersect(e:MouseEvent){
    const rect=canvas.getBoundingClientRect(),ray=new T.Raycaster()
    const [u,v]=relative(e,rect)
    ray.setFromCamera(new T.Vector2(2*u-1,2*v-1),camera)
    return visibleHit(ray.intersectObjects<T.Mesh<T.BufferGeometry,T.ShaderMaterial>>(data.children,false))
  }
  let down:number[]|undefined
  function start(e:PointerEvent){down=[e.clientX,e.clientY]}
  // Only dismiss after OrbitControls changes the view during user input.
  function navigate(e:PointerEvent|WheelEvent){
    if(e.isTrusted&&(e.type==='wheel'||e.buttons))controls.addEventListener('change',onNavigate)
  }
  function finish(){controls.removeEventListener('change',onNavigate)}
  function click(e:MouseEvent){
    const start=down;down=undefined
    if(start&&Math.hypot(start[0]-e.clientX,start[1]-e.clientY)>4)return
    onHit(intersect(e))
  }
  controls.addEventListener('change',render);controls.addEventListener('end',finish)
  canvas.addEventListener('pointermove',navigate,true);canvas.addEventListener('wheel',navigate,true)
  canvas.addEventListener('pointerdown',start,true);canvas.addEventListener('click',click)
  canvas.addEventListener('webglcontextlost',onLost)
  orient('reset');resize()
  if(testing)window.tm1Pixels=()=>{
    // Select a probe pixel on the data alone, never on a guide.
    helpers.lines.visible=shadow.visible=false
    try{r.render(scene,camera);return pixels(r)}finally{helpers.lines.visible=true;render()}
  }
  if(testing||benchmark)window.tm1GPU=()=>({...r.info.memory})
  if(benchmark)window.tm1Rotate=()=>{
    const before=r.info.render.frame
    controls.autoRotate=true;controls.update(1/60);controls.autoRotate=false
    if(r.info.render.frame!==before+1||!r.info.render.triangles)throw Error('相机旋转未触发有效绘制')
    return r.info.render.triangles
  }
  return {data,clip,render,orient,measure,guides(show:boolean){showPorts=show;helpers.update(show)},
    mark(p?:number[]){point=p?new T.Vector3().fromArray(p).add(root.position):undefined;render()},
    dispose(){
      delete window.tm1Pixels
      delete window.tm1Rotate;layout.disconnect();finish();controls.removeEventListener('end',finish);unobserve();controls.removeEventListener('change',render);controls.dispose()
      canvas.removeEventListener('pointermove',navigate,true);canvas.removeEventListener('wheel',navigate,true)
      canvas.removeEventListener('pointerdown',start,true);canvas.removeEventListener('click',click)
      shadow.geometry.dispose();shadow.material.dispose()
      canvas.removeEventListener('webglcontextlost',onLost)
      labels.guide?.remove();labels.svg.remove()
      axes.dispose();helpers.dispose();marker.remove();canvas.remove();scene.clear();data.clear();r.renderLists.dispose()
    }}
}
