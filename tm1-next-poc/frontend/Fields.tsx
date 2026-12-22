import { lazy, Suspense, useLayoutEffect, useRef, useState } from 'react'
import { Crosshair, Thermometer } from 'lucide-react'
import { bilinear, weights, cell, center, idx, palette, phases, rgb, span, type Field, type Probe } from './data'
const Surface=lazy(()=>import('./Surface'))

function Grid({f,p,k,probe,onPick,smooth}:{smooth:boolean;f:Field;p:number;k:number;probe:Probe|null;onPick:(p:Probe)=>void}){
  const canvas=useRef<HTMLCanvasElement>(null)
  const [x,y]=f.axes,L=span(x),H=span(y)
  const px=(v:number)=>(v-x[0])/L, py=(v:number)=>1-(v-y[0])/H
  useLayoutEffect(()=>{
    const c=canvas.current!,ctx=c.getContext('2d')!
    const obs=new ResizeObserver(()=>{
      const b=c.getBoundingClientRect(),w=Math.round(b.width*devicePixelRatio),h=Math.round(b.height*devicePixelRatio)
      if(!w||!h)return
      c.width=w;c.height=h
      if(smooth){
        const xx=Array.from({length:w},(_,i)=>weights(x,x[0]+L*(i+.5)/w))
        const image=ctx.createImageData(w,h)
        let offset=0
        for(let j=0;j<h;j++){
          const yy=weights(y,y[0]+H*(1-(j+.5)/h))
          for(const xw of xx){
            const color=rgb(f,bilinear(f,p,k,xw,yy))
            image.data.set(color,offset);image.data[offset+3]=255;offset+=4
          }
        }
        ctx.putImageData(image,0,0);return
      }
      const ux=x.map(v=>Math.round(px(v)*w)),uy=y.map(v=>Math.round(py(v)*h))
      for(let i=0;i<f.shape[0];i++)for(let j=0;j<f.shape[1];j++){
        ctx.fillStyle=`rgb(${rgb(f,f.values[p][idx(f,[i,j,k])]).join(',')})`
        ctx.fillRect(ux[i],uy[j+1],ux[i+1]-ux[i],uy[j]-uy[j+1])
      }
    });obs.observe(c);return ()=>obs.disconnect()
  },[f,p,k,smooth])
  return <div className="plot">
    <b>{phases[p]}</b><small className="axis top">{(1000*H).toFixed(0)}</small><small className="axis bottom">0</small>
    <canvas aria-label={`${phases[p]}温度场`} ref={canvas} style={{aspectRatio:L/H}} onClick={e=>{
      const box=e.currentTarget.getBoundingClientRect()
      const u=x[0]+L*(e.clientX-box.left)/box.width,v=y[0]+H*(box.bottom-e.clientY)/box.height
      if(u<x[0]||v<y[0]||u>x[x.length-1]||v>y[y.length-1])return
      const point:Probe=[cell(x,u),cell(y,v),k];point.cursor=[u,v];point.smooth=smooth;onPick(point)
    }}/>
    {probe && <i className="probe" style={{left:px(probe.cursor![0])*100+'%',top:py(probe.cursor![1])*100+'%'}}/>}
  </div>
}
function Scale({f}:{f:Field}){
  const [lo,hi]=f.limits
  return <div className="scale"><b>T / K</b><div style={{background:hi===lo?palette[3]:`linear-gradient(to top,${palette.join(',')})`}}/>
  {[0,1,2,3,4].map(i=><span key={i} style={{top:i*25+'%'}}>{(hi-(hi-lo)*i/4).toFixed(1)}</span>)}</div>
}
export function Fields({f,probe,onPick}:{f:Field;probe:Probe|null;onPick:(p:Probe|null)=>void}){
  const dim3=f.shape.length===3
  const [smooth,setSmooth]=useState(false)
  const [surface,setSurface]=useState(dim3),[phase,setPhase]=useState(2)
  const [k,setK]=useState(Math.floor((f.shape[2]??1)/2)),[sel,setSel]=useState(-1)
  const bounds=useRef<HTMLDivElement>(null),[w,setW]=useState(0)
  const ratio=span(f.axes[0])/span(f.axes[1]),n=sel===-1?3:1
  useLayoutEffect(()=>{
    if(!bounds.current)return
    const obs=new ResizeObserver(([e])=>setW(Math.min(e.contentRect.width-178,(e.contentRect.height-46-(n-1)*21)/n*ratio)))
    obs.observe(bounds.current);return ()=>obs.disconnect()
  },[surface,n,ratio])
  return <>
    <div className="tools"><Thermometer/><strong>温度</strong><i/>
      <div className="seg">{!surface&&<button aria-pressed={sel===-1} onClick={()=>setSel(-1)}>三相</button>}
      {phases.map((label,i)=><button key={i} aria-pressed={(surface?phase:sel)===i} onClick={()=>{setPhase(i);if(surface)onPick(null);else setSel(i)}}>{label}</button>)}</div>
      {dim3&&<div className="seg">{['切片','三维'].map((s,i)=><button key={s} aria-pressed={Number(surface)===i} onClick={()=>{setSurface(!!i);onPick(null)}}>{s}</button>)}</div>}
      <div className="grow"/>{!surface&&<div className="seg">{['原始单元','连续插值'].map((s,i)=><button key={s} aria-pressed={smooth===!!i} onClick={()=>{setSmooth(!!i);if(probe){const next:Probe=[probe[0],probe[1],probe[2]];next.cursor=probe.cursor;next.smooth=!!i;onPick(next)}}}>{s}</button>)}</div>}
    </div>
    <div className="field-head"><strong>{surface?phases[phase]+'温度':dim3?'XY 温度切片':'二维温度场'}</strong><span>{f.topology}　/　{f.axes.map(a=>+(1000*span(a)).toFixed(3)).join(' × ')} mm</span>
      {dim3&&!surface&&<label>z = {center(f.axes[2],k).toFixed(2)} mm<input aria-label="切片位置" type="range" min={0} max={f.shape[2]-1} value={k} onChange={e=>{setK(+e.target.value);onPick(null)}}/></label>}
    </div>
    <div className="field-body" ref={bounds}>
      {surface?<><Suspense fallback={<p>正在准备三维视图…</p>}><Surface grid={f.grid} f={f} field={phase} onPick={onPick} probe={probe}/> </Suspense><Scale f={f}/></>:
      <div className="plots" style={{width:Math.max(40,w)}}>
        {phases.map((_,i)=>(sel===-1||sel===i)&&<Grid key={i} smooth={smooth} p={i} f={f} k={k} probe={probe} onPick={onPick}/>)}
        <div className="ticks">{[0,1,2,3,4].map(i=><span key={i}>{+(span(f.axes[0])*250*i).toFixed(2)}</span>)}<em>x / mm</em></div>
        <Scale f={f}/>
      </div>}
    </div>
    <div className="hint"><Crosshair/>{surface?(probe?.world?<><span>单元 ({probe.join(', ')}) · {probe.world.map(v=>+(1000*v).toFixed(4)).join('，')} mm</span><button onClick={()=>onPick(null)}>清除</button></>:'拖动旋转 · 滚轮缩放 · 点击读取三相单元原值'):probe?<>原始单元（从 0 起）　{probe.slice(0,f.shape.length).join('，')}　{phases.map((s,i)=>s+' '+f.values[i][idx(f,probe)].toFixed(2)+' K').join('　')}<button onClick={()=>onPick(null)}>清除</button></>:smooth?'单元中心双线性插值 · 边界保持最近中心值 · 点击对照原值':'三相共用色阶 · 点击读取原始单元温度 · 纵轴 y / mm'}</div>
  </>
}
