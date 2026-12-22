import { useEffect, useRef, useState } from 'react'
import * as T from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { idx, rgb, span, type Field, type Probe } from './data'

function shell(f:Field,p:number){
  const xyz:number[]=[],colors:number[]=[]
  for(let d=0;d<3;d++)for(const side of [0,1]){
    const a=(d+1)%3,b=(d+2)%3
    for(let i=0;i<f.shape[a];i++)for(let j=0;j<f.shape[b];j++){
      const c:Probe=[0,0,0];c[a]=i;c[b]=j;c[d]=side*(f.shape[d]-1)
      const [r,g,blue]=rgb(f,f.values[p][idx(f,c)])
      const color=new T.Color().setRGB(r/255,g/255,blue/255,T.SRGBColorSpace)
      for(const [u,v] of [[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]]){
        c[d]=side*f.shape[d];c[a]=i+u;c[b]=j+v
        xyz.push(...f.axes.map((e,k)=>e[c[k]]-e[0]-span(e)/2))
        colors.push(color.r,color.g,color.b)
      }
    }
  }
  const geometry=new T.BufferGeometry()
  geometry.setAttribute('position',new T.Float32BufferAttribute(xyz,3));geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3))
  return geometry
}
export default function Surface({f,phase,reset}:{f:Field;phase:number;reset:number}){
  const ref=useRef<HTMLDivElement>(null),[failed,setFailed]=useState(false)
  useEffect(()=>{
    const target=ref.current!,canvas=document.createElement('canvas')
    const context=canvas.getContext('webgl2',{antialias:true,alpha:true})
    if(!context){setFailed(true);return}
    const renderer=new T.WebGLRenderer({canvas,context,antialias:true,alpha:true})
    renderer.setPixelRatio(devicePixelRatio);target.appendChild(canvas)
    const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.001,10)
    const diag=Math.hypot(...f.axes.map(span))
    camera.up.set(0,0,1);camera.position.set(.45,-1,.6).normalize().multiplyScalar(3*diag)
    const controls=new OrbitControls(camera,canvas);controls.enablePan=false;controls.minZoom=.4;controls.maxZoom=8
    const geometry=shell(f,phase),material=new T.MeshBasicMaterial({side:T.DoubleSide,vertexColors:true})
    scene.add(new T.Mesh(geometry,material))
    const render=()=>renderer.render(scene,camera)
    controls.addEventListener('change',render)
    const obs=new ResizeObserver(([{contentRect:{width:w,height:h}}])=>{
      if(!w||!h)return
      const r=diag*.55*Math.max(1,h/w)
      camera.left=-r*w/h;camera.right=r*w/h;camera.top=r;camera.bottom=-r;camera.updateProjectionMatrix()
      renderer.setSize(w,h);render()
    });obs.observe(target)
    return ()=>{obs.disconnect();controls.dispose();geometry.dispose();material.dispose();renderer.dispose();renderer.forceContextLoss();canvas.remove()}
  },[f,phase,reset])
  return <div ref={ref} className="surface">{failed&&'当前设备未提供 WebGL 2，请切换到切片。'}</div>
}
