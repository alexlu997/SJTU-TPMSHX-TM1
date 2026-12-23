import {lazy,Suspense,useLayoutEffect,useRef,useState,type MouseEvent} from 'react'
import {observeSize,relative} from './dpi'
import {ChevronDown,Crosshair,Thermometer} from 'lucide-react'
import {bilinear,weights,cell,center,idx,phases,span,type Field,type Probe} from './data'
import {colorIndex,defaultMap,mapNames,maps,tables,type ColorMap,type Limits} from './colormaps'
import {fieldCodes} from './recolor'
const Surface=lazy(()=>import('./Surface'))

function Palette({map,select}:{map:ColorMap;select:(m:ColorMap)=>void}){
  const [open,setOpen]=useState(false)
  const root=useRef<HTMLDivElement>(null),trigger=useRef<HTMLButtonElement>(null)
  useLayoutEffect(()=>{
    if(!open)return
    root.current!.querySelector<HTMLButtonElement>('[aria-selected=true]')!.focus()
    function outside(e:PointerEvent){if(!root.current!.contains(e.target as Node))setOpen(false)}
    document.addEventListener('pointerdown',outside)
    return ()=>document.removeEventListener('pointerdown',outside)
  },[open])
  function close(){setOpen(false);trigger.current!.focus()}
  const swatch=(m:ColorMap)=><><i style={{background:tables[m].preview}}/>{mapNames[m]}</>
  return <div ref={root} className="palette" onBlur={e=>{
    if(!e.currentTarget.contains(e.relatedTarget))setOpen(false)
  }} onKeyDown={e=>{
    if(open&&(e.key==='Escape'||e.key==='Tab')){close();return}
    if(!['ArrowDown','ArrowUp','Home','End'].includes(e.key))return
    e.preventDefault()
    if(!open){setOpen(true);return}
    const options=Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role=option]'))
    const index=options.indexOf(e.target as HTMLButtonElement),last=options.length-1
    const next=e.key==='ArrowDown'?Math.min(last,index+1):Math.max(0,index-1)
    options[e.key==='Home'?0:e.key==='End'?last:next].focus()
  }}>
    <button ref={trigger} aria-label={`色图：${mapNames[map]}`} data-colormap={map} aria-haspopup="listbox"
      aria-expanded={open} aria-controls={open?'colormaps':undefined} onClick={()=>setOpen(!open)}>{swatch(map)}<ChevronDown/></button>
    {open&&<div role="listbox" id="colormaps" aria-label="色图">
      {maps.map(m=><button key={m} role="option" tabIndex={-1} aria-selected={m===map} data-colormap={m}
        onClick={()=>{select(m);close()}}>{swatch(m)}</button>)}
    </div>}
  </div>
}

type Colors={map:ColorMap;independent:boolean}
function Scale({map,independent,limits:[lo,hi],small=false}:Colors & {limits:Limits;small?:boolean}){
  const table=tables[map],steps=lo===hi?0:small?2:4
  return <div className={'scale'+(small?' compact':'')}>
    <b>T / K</b><small>{independent?'单场自动':'三相共用'}</small>
    <div style={{background:lo===hi?table.css[128]:table.gradient}}>
      {Array.from({length:steps+1},(_,i)=>{
        const t=steps?i/steps:.5
        return <span key={i} style={{top:`${100*t}%`}}>{(hi-(hi-lo)*t).toFixed(1)}</span>
      })}
    </div>
  </div>
}

function PortBars({f,k}:{f:Field;k:number}){
  const [x,y,z]=f.axes
  return f.grid.ports.map(({face,physical_opening:{ranges_m:r},side,role})=>{
    const depth=z?center(z,k)/1000:0
    if(face.startsWith('z')||(r.z&&(depth<r.z[0]||depth>r.z[1])))return null
    const vertical=face.startsWith('x'),axis=vertical?y:x,range=vertical?r.y:r.x
    const start=100*(vertical?axis[axis.length-1]-range[1]:range[0]-axis[0])/span(axis)+'%'
    const length=100*(range[1]-range[0])/span(axis)+'%'
    return <i key={side+role} className={`port-bar ${side.toLowerCase()} ${face}`}
      style={vertical?{top:start,height:length}:{left:start,width:length}}/>
  })
}

type GridProps=Colors & {smooth:boolean;f:Field;p:number;k:number;probe:Probe|null;onPick:(p:Probe)=>void;multi:boolean;width:number}
function Grid({f,p,k,probe,onPick,smooth,map,independent,multi,width}:GridProps){
  const canvas=useRef<HTMLCanvasElement>(null),hover=useRef<HTMLDivElement>(null)
  const [x,y]=f.axes,L=span(x),H=span(y),limits=independent?f.ranges[p]:f.limits
  const px=(v:number)=>(v-x[0])/L,py=(v:number)=>1-(v-y[0])/H
  useLayoutEffect(()=>{
    const c=canvas.current!,ctx=c.getContext('2d')!,{bytes,css}=tables[map]
    hover.current!.hidden=true
    return observeSize(c,()=>{
      const b=c.getBoundingClientRect(),w=Math.round(b.width*devicePixelRatio),h=Math.round(b.height*devicePixelRatio)
      if(!w||!h)return
      c.width=w;c.height=h
      if(smooth){
        const xx=Array.from({length:w},(_,i)=>weights(x,x[0]+L*(i+.5)/w))
        const image=ctx.createImageData(w,h)
        const pixels=new Uint32Array(image.data.buffer),lut=new Uint32Array(bytes.buffer)
        let offset=0
        for(let j=0;j<h;j++){
          const yy=weights(y,y[0]+H*(1-(j+.5)/h))
          for(const xw of xx)pixels[offset++]=lut[colorIndex(bilinear(f,p,k,xw,yy),limits)]
        }
        ctx.putImageData(image,0,0);return
      }
      const ux=x.map(v=>Math.round(px(v)*w)),uy=y.map(v=>Math.round(py(v)*h))
      for(let i=0;i<f.shape[0];i++)for(let j=0;j<f.shape[1];j++){
        ctx.fillStyle=css[colorIndex(f.values[p][idx(f,[i,j,k])],limits)]
        ctx.fillRect(ux[i],uy[j+1],ux[i+1]-ux[i],uy[j]-uy[j+1])
      }
    })
  },[f,p,k,smooth,map,limits])
  function locate(e:MouseEvent<HTMLCanvasElement>,lock:boolean){
    const [rx,ry]=relative(e,e.currentTarget.getBoundingClientRect()),u=x[0]+L*rx,v=y[0]+H*ry
    if(rx<0||ry<0||rx>1||ry>1)return
    const point:Probe=[cell(x,u),cell(y,v),k]
    if(lock){point.cursor=[u,v];point.smooth=smooth;onPick(point);return}
    const h=hover.current!,t=smooth?bilinear(f,p,k,weights(x,u),weights(y,v)):f.values[p][idx(f,point)]
    h.hidden=false;h.style.setProperty('--x',rx*100+'%');h.style.setProperty('--y',(1-ry)*100+'%')
    h.dataset.flip=String(rx>.5);h.dataset.above=String(ry<.5)
    h.firstElementChild!.textContent=`${t.toFixed(2)} K`
  }
  const nx=width<300?2:4,ny=width*H/L<110?2:4
  return <div className="plot">
    <div className="plot-title"><b>{phases[p]} · {fieldCodes[p]}</b><span>{f.ranges[p].map(t=>t.toFixed(1)).join('–')} K</span></div>
    <canvas aria-label={`${phases[p]}温度场`} ref={canvas} style={{aspectRatio:L/H}} onClick={e=>locate(e,true)}
      onMouseMove={e=>locate(e,false)} onMouseLeave={()=>{hover.current!.hidden=true}}/>
    <PortBars f={f} k={k}/>
    <div className="y-axis"><em>y / mm</em>{Array.from({length:ny+1},(_,i)=><span key={i} style={{bottom:100*i/ny+'%'}}>{+((y[0]+H*i/ny)*1000).toFixed(2)}</span>)}</div>
    {(!multi||p===2)&&<div className="x-axis"><em>x / mm</em>{Array.from({length:nx+1},(_,i)=><span key={i} style={{left:100*i/nx+'%'}}>{+((x[0]+L*i/nx)*1000).toFixed(2)}</span>)}</div>}
    <div className="cursor" ref={hover} hidden><span/></div>
    {probe&&<i className="probe" style={{left:px(probe.cursor![0])*100+'%',top:py(probe.cursor![1])*100+'%'}}/>}
    {independent&&multi&&<Scale map={map} independent limits={limits} small/>}
  </div>
}
export function Fields({f,probe,onPick}:{f:Field;probe:Probe|null;onPick:(p:Probe|null)=>void}){
  const dim3=f.shape.length===3
  const [smooth,setSmooth]=useState(false),[map,setMap]=useState<ColorMap>(defaultMap),[independent,setIndependent]=useState(false)
  const [surface,setSurface]=useState(dim3),[phase,setPhase]=useState(2)
  const [k,setK]=useState(Math.floor((f.shape[2]??1)/2)),[sel,setSel]=useState(-1)
  const bounds=useRef<HTMLDivElement>(null),[w,setW]=useState(0)
  const ratio=span(f.axes[0])/span(f.axes[1]),n=sel===-1?3:1
  useLayoutEffect(()=>{
    if(!bounds.current)return
    const obs=new ResizeObserver(([e])=>setW(Math.max(40,Math.min(e.contentRect.width-212,(e.contentRect.height-84-(n-1)*46)/n*ratio))))
    obs.observe(bounds.current);return ()=>obs.disconnect()
  },[surface,n,ratio])
  const colors={map,independent},limits=independent?f.ranges[phase]:f.limits
  const dimensions=`　/　${f.axes.map(a=>+(1000*span(a)).toFixed(3)).join(' × ')} mm`
  return <>
    <div className="tools field-tools"><Thermometer/><strong>温度</strong><i/>
      <div className="seg">{!surface&&<button aria-pressed={sel===-1} onClick={()=>setSel(-1)}>三相</button>}
      {phases.map((label,i)=><button key={i} aria-pressed={(surface?phase:sel)===i} onClick={()=>{setPhase(i);if(surface)onPick(null);else setSel(i)}}>{label}</button>)}</div>
      {dim3&&<div className="seg">{['切片','三维'].map((s,i)=><button key={s} aria-pressed={Number(surface)===i} onClick={()=>{setSurface(!!i);onPick(null)}}>{s}</button>)}</div>}
      {surface&&<span className="field-head" title={f.topology+dimensions}>{f.topology}<span>{dimensions}</span></span>}
      <div className="grow"/>{!surface&&<div className="seg">{['原始单元','连续插值'].map((s,i)=><button key={s} aria-pressed={smooth===!!i} onClick={()=>{setSmooth(!!i);if(probe){const next:Probe=[probe[0],probe[1],probe[2]];next.cursor=probe.cursor;next.smooth=!!i;onPick(next)}}}>{s}</button>)}</div>}
      <div className="color-tools">
        <Palette map={map} select={setMap}/>
        <select aria-label="色阶范围" value={independent?'field':'all'} onChange={e=>setIndependent(e.target.value==='field')}>
          <option value="all">三相共用色阶</option><option value="field">单场自动色阶</option>
        </select>
      </div>
    </div>
    {!surface&&<div className="field-head"><strong>{dim3?'XY 温度切片':'二维温度场'}</strong><span>{f.topology}{dimensions}</span>
      {dim3&&<label>z = {center(f.axes[2],k).toFixed(2)} mm<input aria-label="切片位置" type="range" min={0} max={f.shape[2]-1} value={k} onChange={e=>{setK(+e.target.value);onPick(null)}}/></label>}
    </div>}
    <div className="field-body" ref={bounds}>
      {surface?<Suspense fallback={<p>正在准备三维视图…</p>}>
        <Surface grid={f.grid} f={f} field={phase} onPick={onPick} probe={probe} {...colors} legend={<Scale {...colors} limits={limits}/>}/>
      </Suspense>:
      <div className="plots" style={{width:w}}>
        {phases.map((_,i)=>(sel===-1||sel===i)&&<Grid key={i} smooth={smooth} p={i} f={f} k={k} probe={probe} onPick={onPick} {...colors} multi={n===3} width={w}/>)}
        {(!independent||n===1)&&<Scale {...colors} limits={limits}/>}
      </div>}
    </div>
    <div className="hint"><Crosshair/>{surface?(probe?.world?<><span>单元 ({probe.join(', ')}) · {probe.world.map(v=>+(1000*v).toFixed(4)).join('，')} mm</span><button onClick={()=>onPick(null)}>清除</button></>:<>拖动旋转 · 滚轮缩放 · 点击读取三相单元原值<span className="slice-help"> · 按住 Shift 拖动切面</span></>):probe?<>原始单元（从 0 起）　{probe.slice(0,f.shape.length).join('，')}　{phases.map((s,i)=>s+' '+f.values[i][idx(f,probe)].toFixed(2)+' K').join('　')}<button onClick={()=>onPick(null)}>清除</button></>:smooth?'单元中心双线性插值 · 边界保持最近中心值 · 点击对照原值':'橙色条：A 侧端口 · 蓝色条：B 侧端口 · 点击读取原始单元温度'}</div>
  </>
}
