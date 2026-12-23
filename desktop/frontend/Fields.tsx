import {lazy,Suspense,useLayoutEffect,useRef,useState,type MouseEvent} from 'react'
import {observeSize,relative} from './dpi'
import {Settings,Crosshair,Thermometer} from 'lucide-react'
import {bilinear,weights,cell,center,idx,phases,span,reading,scalePoint,type Field,type Probe} from './data'
import {colorIndex,defaultMap,maps,tables,type ColorMap,type Limits} from './colormaps'
import {fieldCodes} from './recolor'
const Surface=lazy(()=>import('./Surface'))

type Colors={map:ColorMap;independent:boolean}
export type Display={phase:number;detail:number;ports:boolean}
function Palette({map,select,independent,toggle,display,change,lattice,open,setOpen}:Colors & {
  open:boolean;setOpen:(value:boolean)=>void
  select:(m:ColorMap)=>void;toggle:()=>void;display:Display;change:(d:Display)=>void;lattice:boolean
}){
  const root=useRef<HTMLDivElement>(null),trigger=useRef<HTMLButtonElement>(null)
  useLayoutEffect(()=>{
    if(!open)return
    root.current!.querySelector<HTMLButtonElement>('[aria-selected=true]')!.focus()
    function outside(e:PointerEvent){if(!root.current!.contains(e.target as Node))setOpen(false)}
    document.addEventListener('pointerdown',outside)
    return ()=>document.removeEventListener('pointerdown',outside)
  },[open])
  function close(){setOpen(false);trigger.current!.focus()}
  const swatch=(m:ColorMap)=><><i style={{background:tables[m].preview}}/>{m}</>
  return <div ref={root} className="palette" onBlur={e=>{
    if(!e.currentTarget.contains(e.relatedTarget))setOpen(false)
  }} onKeyDown={e=>{
    if(open&&e.key==='Escape'){close();return}
    if(!['ArrowDown','ArrowUp','Home','End'].includes(e.key)||!(e.target as HTMLElement).closest('[role=listbox]'))return
    e.preventDefault()
    const options=Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role=option]'))
    const index=options.indexOf(e.target as HTMLButtonElement),last=options.length-1
    const next=e.key==='ArrowDown'?Math.min(last,index+1):Math.max(0,index-1)
    const i=e.key==='Home'?0:e.key==='End'?last:next
    options[i].focus();select(maps[i])
  }}>
    <button ref={trigger} aria-label="显示设置" title={`显示设置 · ${map}`} data-colormap={map} aria-haspopup="dialog"
      aria-expanded={open} aria-controls={open?'colormaps':undefined} onClick={()=>setOpen(!open)}><Settings/><span>显示设置</span><i style={{background:tables[map].preview}}/></button>
    {open&&<div role="dialog" id="colormaps" aria-label="显示设置"><strong>色表</strong>
      <div role="listbox" aria-label="色表">
        {maps.map(m=><button key={m} role="option" tabIndex={m===map?0:-1} aria-selected={m===map} data-colormap={m}
          onClick={()=>{select(m);close()}}>{swatch(m)}</button>)}
      </div>
      <button role="switch" aria-checked={!independent} onClick={toggle}>各相统一温标<span/></button>
      {lattice&&(['detail','phase'] as const).map(key=>{
        const detail=key==='detail'
        return <div className="setting" key={key}>{detail?'晶格精细度':'晶格几何相'}
          <div className="seg" role="group" aria-label={detail?'精细度':'晶格相'}>
            {(detail?['低','中','高']:['流体 A','流体 B','固体 S']).map((name,i)=><button key={i}
              aria-pressed={display[key]===i} onClick={()=>change({...display,[key]:i})}>{name}</button>)}
          </div></div>
      })}
      <button role="switch" aria-label="端口标注" aria-checked={display.ports} onClick={()=>change({...display,ports:!display.ports})}>端口标注<span/></button>
    </div>}
  </div>
}

function Delta({side,start,end,limits}:{side:string;start:number;end:number|null;limits:Limits}){
  if(end===null)return null
  const a=scalePoint(start,limits),b=scalePoint(end,limits),delta=end-start
  const label=side+(delta===0?' 恒温':` ${delta>0?'升':'降'} ${Math.abs(delta).toFixed(1)} K`)
  const note=[a.outside&&'入口'+a.outside,b.outside&&'出口'+b.outside].filter(Boolean).join('、')
  return <div className={'delta '+side} title={`${start} K → ${end} K`}>
    <i style={{top:`${Math.min(a.y,b.y)}%`,height:`${Math.abs(a.y-b.y)}%`}}/>
    <em style={{top:`${a.y}%`}}/><b data-direction={Math.sign(delta)} style={{top:`${b.y}%`}}/>
    <small>{label}{note&&` · ${note}`}</small>
  </div>
}
function Scale({map,independent,limits,small=false,f,value}:Colors & {limits:Limits;small?:boolean;f?:Field;value?:number}){
  const [lo,hi]=limits,table=tables[map],steps=lo===hi?0:small?2:4
  return <div className={'scale'+(small?' compact':'')+(f&&!independent?' shared':'')}>
    <b>T / K</b><small>{independent?'独立温标':'统一温标'}</small>
    <div style={{background:lo===hi?table.css[128]:table.gradient}}>
      {f&&!independent&&['A','B'].map((side,i)=><Delta key={side} side={side} start={f.inletsK[i]} end={f.metrics['T_out_'+side].value} limits={limits}/>)}
      {value!==undefined&&<i className="pointer" data-kelvin={value} style={{top:`${scalePoint(value,limits).y}%`}}/>}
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

type GridProps=Colors & {smooth:boolean;f:Field;p:number;k:number;probe:Probe|null;onPick:(p:Probe)=>void;multi:boolean;width:number;ports:boolean}
function Grid({f,p,k,probe,onPick,smooth,map,independent,multi,width,ports}:GridProps){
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
    if(lock){point.phase=p;point.cursor=[u,v];point.smooth=smooth;onPick(point);return}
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
    {ports&&<PortBars f={f} k={k}/>}
    <div className="y-axis"><em>y / mm</em>{Array.from({length:ny+1},(_,i)=><span key={i} style={{bottom:100*i/ny+'%'}}>{+((y[0]+H*i/ny)*1000).toFixed(2)}</span>)}</div>
    {(!multi||p===2)&&<div className="x-axis"><em>x / mm</em>{Array.from({length:nx+1},(_,i)=><span key={i} style={{left:100*i/nx+'%'}}>{+((x[0]+L*i/nx)*1000).toFixed(2)}</span>)}</div>}
    <div className="cursor" ref={hover} hidden><span/></div>
    {probe&&<i className="probe" style={{left:px(probe.cursor![0])*100+'%',top:py(probe.cursor![1])*100+'%'}}/>}
    {independent&&multi&&<Scale map={map} independent limits={limits} value={probe?reading(f,probe,p):undefined} small/>}
  </div>
}
export function Fields({f,probe,onPick}:{f:Field;probe:Probe|null;onPick:(p:Probe|null)=>void}){
  const dim3=f.shape.length===3
  const [smooth,setSmooth]=useState(false),[map,setMap]=useState<ColorMap>(defaultMap),[independent,setIndependent]=useState(false)
  const [mode,setMode]=useState(dim3?0:3),[phase,setPhase]=useState(2)
  const [display,setDisplay]=useState({phase:2,detail:0,ports:true})
  const [open,setOpen]=useState(false)
  const surface=mode!==3
  const [k,setK]=useState(Math.floor((f.shape[2]??1)/2)),[sel,setSel]=useState(-1)
  const bounds=useRef<HTMLDivElement>(null),[w,setW]=useState(0)
  const ratio=span(f.axes[0])/span(f.axes[1]),n=sel===-1?3:1
  useLayoutEffect(()=>{
    if(!bounds.current)return
    const obs=new ResizeObserver(([e])=>setW(Math.max(40,Math.min(e.contentRect.width-212,(e.contentRect.height-84-(n-1)*46)/n*ratio))))
    obs.observe(bounds.current);return ()=>obs.disconnect()
  },[surface,n,ratio])
  const colors={map,independent},limits=independent?f.ranges[phase]:f.limits
  const dimensions=`${f.topology} · ${f.axes.map(a=>+(1000*span(a)).toFixed(3)).join('×')} mm`
  const value=probe?reading(f,probe):undefined
  function select(i:number){
    setPhase(i)
    if(surface)onPick(null)
    else {setSel(i);if(probe)onPick(Object.assign([...probe] as Probe,probe,{phase:i}))}
  }
  return <>
    <div className="tools field-tools"><Thermometer/><strong>温度</strong>
      <div className="seg" role="group" aria-label="温度">{!surface&&<button aria-pressed={sel===-1} onClick={()=>setSel(-1)}>三相</button>}
        {phases.map((s,i)=><button key={i} aria-label={s} aria-pressed={(surface?phase:sel)===i} onClick={()=>select(i)}>{!surface&&i<2?'AB'[i]:s}</button>)}
      </div>
      {surface?<><strong>显示为</strong><div className="seg" role="group" aria-label="三维模式">
        {['外表面','晶格','剖切','二维'].map((s,i)=><button key={s} aria-pressed={mode===i} onClick={()=>{setMode(i);if(i===3&&sel>=0)setPhase(sel);onPick(null)}}>{s}</button>)}
      </div></>:<>
        <div className="seg">{['原始单元','连续插值'].map((s,i)=><button key={s} aria-pressed={smooth===!!i} onClick={()=>{
          setSmooth(!!i);if(probe)onPick(Object.assign([...probe] as Probe,probe,{smooth:!!i}))
        }}>{s}</button>)}</div>
        {dim3&&<><label>z<input aria-label="切片位置" type="range" min={0} max={f.shape[2]-1} value={k} onChange={e=>{setK(+e.target.value);onPick(null)}}/>{center(f.axes[2],k).toFixed(2)} mm</label>
          <button onClick={()=>{setMode(0);onPick(null)}}>三维</button></>}
      </>}
      <span className="field-head">{dimensions}</span>
      <Palette {...colors} open={open} setOpen={setOpen} select={setMap} toggle={()=>setIndependent(v=>!v)} display={display} lattice={mode===1||mode===2}
        change={d=>{if(d.detail!==display.detail||d.phase!==display.phase)onPick(null);setDisplay(d)}}/>
    </div>
    <div className="field-body" ref={bounds}>
      {surface?<Suspense fallback={<p>正在准备三维视图…</p>}>
        <Surface grid={f.grid} f={f} field={phase} mode={mode} display={display} settingsOpen={open} onPick={onPick} probe={probe} {...colors}
          legend={<Scale {...colors} limits={limits} f={f} value={value}/>}/>
      </Suspense>:
      <div className="plots" style={{width:w}}>
        {phases.map((_,i)=>(sel===-1||sel===i)&&<Grid key={i} smooth={smooth} p={i} f={f} k={k} probe={probe} onPick={onPick} {...colors} multi={n===3} width={w} ports={display.ports}/>)}
        {(!independent||n===1)&&<Scale {...colors} limits={limits} value={value}/>}
      </div>}
    </div>
    {!surface&&<div className="hint"><Crosshair/>{probe?<>原始单元（从 0 起）　{probe.slice(0,f.shape.length).join('，')}　{phases.map((s,i)=>s+' '+f.values[i][idx(f,probe)].toFixed(2)+' K').join('　')}<button onClick={()=>onPick(null)}>清除</button></>:smooth?'单元中心双线性插值 · 边界保持最近中心值 · 点击对照原值':!display.ports?'点击读取原始单元温度':'橙色条：A 侧端口 · 蓝色条：B 侧端口 · 点击读取原始单元温度'}</div>}
  </>
}
