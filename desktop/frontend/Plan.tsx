import {lazy, Suspense, useState} from 'react'
import type {Case,Input} from './data'
const Surface=lazy(()=>import('./Surface'))

type Diagnostic={code:string; details:Record<string,string|number>}
type Port={side:'A'|'B';role:'inlet'|'outlet';face:string;flow_direction:number[];full_face:boolean;
  physical_opening:{center_m:number[];ranges_m:Record<string,[number,number]>};
  discrete_coverage:{axes:Record<string,{cell_count:number;aligned_edges:boolean}>}}
export type Preview={format:string;dimension:number;domain_m:number[];requested_shape:number[];actual_shape:number[]|null;
  cell_count:number;grid_kind:string|null;axes:Record<string,{edges:number[];breaks:number[]}>|null;
  ports:Port[];warnings:Diagnostic[];errors:Diagnostic[]}
const mm=(x:number)=>+(x*1000).toFixed(5)
function message({code,details:d}:Diagnostic){
  const side=`${d.side} 侧${d.role?(d.role==='inlet'?'入口':'出口'):''}`
  switch(code){
    case 'grid.stream_under_resolved':return `${side}沿 ${d.axis} 方向仅 ${d.cells} 格，建议至少 ${d.minimum} 格。`
    case 'grid.port_under_resolved':return `${side}沿 ${d.axis} 仅覆盖 ${d.cells} 格，建议至少 ${d.minimum} 格。`
    case 'grid.port_pair_incomplete':return `${side}的 ${d.axis} 中心和宽度须成对设置。`
    case 'grid.port_zero_coverage':return `${side}在 ${d.axis} 轴没有覆盖单元。`
    case 'grid.port_out_of_domain':return `${side}超出 ${d.axis} 轴范围。`
    case 'grid.build_failed':return '无法生成分段网格，请增加网格数量。'
    case 'grid.richardson_large':return `加密后将有 ${d.fine_cells} 个单元，请注意计算开销。`
    case 'geometry.invalid':return '结构尺寸无效，请核查胞元和壁厚。'
    case 'geometry.warning':return '几何参数超出推荐范围，请核查。'
    default:return `请核查网格和几何参数（${code}）。`
  }
}
const names=['x','y','z']
const types:Record<string,string>={'uniform':'均匀网格','port-aligned':'端口对齐网格','fixed-x-uniform-yz':'固定分段网格'}
function Diagram({p,mesh,c}:{p:Preview;mesh:boolean;c:Case}){
  const [L,H,Z=0]=p.domain_m,scale=Math.min(440/(L+.53*Z),194/(H+.48*Z))
  const xy=([x,y,z=0]:number[])=>[380+scale*(x-L/2-.53*(z-Z/2)),209-scale*(y-H/2+.48*(z-Z/2))]
  // Build the front, top and right faces from the actual edges. Show hidden ports in outline.
  function plane(a:number,b:number,fixed:number[]){
    const pos=(u:number,v:number)=>{const t=fixed.slice();t[a]=u;t[b]=v;return xy(t)}
    const A=p.domain_m[a],B=p.domain_m[b]
    const lines=mesh?p.axes![names[a]].edges.map(u=>`M${pos(u,0)}L${pos(u,B)}`).join('')+
      p.axes![names[b]].edges.map(v=>`M${pos(0,v)}L${pos(A,v)}`).join(''):''
    const breaks=mesh?p.axes![names[a]].breaks.map(u=>`M${pos(u,0)}L${pos(u,B)}`).join('')+
      p.axes![names[b]].breaks.map(v=>`M${pos(0,v)}L${pos(A,v)}`).join(''):''
    return <g><polygon points={[pos(0,0),pos(A,0),pos(A,B),pos(0,B)].join(' ')} fill={a===2?'#b5c7cf':b===2?'#f0f6f8':'#dae6eb'} stroke="#536b79" strokeWidth="1.4"/>
      <path d={lines} fill="none" stroke="#526765" strokeWidth=".65" opacity=".66"/>
      <path d={breaks} fill="none" stroke="#006a67" strokeWidth="1.8"/></g>
  }
  const [left]=xy([0,0]),[right]=xy([L,0])
  return <svg viewBox="0 0 760 426" role="img" aria-label={mesh?'求解网格':'物理端口布局'}>
    <defs>{['#d9531e','#078bcb'].map((color,i)=><marker key={i} id={'arrow'+i} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 L2,5Z" fill={color}/></marker>)}</defs>
    {Z>0&&<>{plane(0,2,[0,H,0])}{plane(2,1,[L,0,0])}</>}{plane(0,1,[0,0,0])}
    {p.ports.map(port=>{
      const {center_m:o,ranges_m:r}=port.physical_opening,axes=Object.keys(r)
      const corners=(Z?[[0,0],[1,0],[1,1],[0,1]]:[[0],[1]]).map(bits=>{
        const t=o.slice();axes.forEach((a,i)=>t[names.indexOf(a)]=r[a][bits[i]]);return xy(t)
      })
      const a=port.side==='A',inlet=port.role==='inlet',color=a?'#d9531e':'#078bcb'
      const [x,y]=xy(o),[vx,vy]=xy(o.map((n,i)=>n+port.flow_direction[i]/scale))
      const dx=(vx-x)*(inlet?-1:1),dy=(vy-y)*(inlet?-1:1)
      const point=(dist:number)=>[x+dx*dist,y+dy*dist]
      const hidden=Z>0&&['x_min','y_min'].includes(port.face),off=hidden?Z*scale*(dx?.265:.24):0
      const [tx,ty]=point(off+(dx?105:72))
      return <g key={port.side+port.role} data-face={port.face} data-range={JSON.stringify(r)}>
        <polygon points={corners.join(' ')} fill={color} fillOpacity={hidden?.07:.21} stroke={color} strokeWidth={Z?2.3:4} strokeDasharray={hidden?'5 3':undefined}/>
        <path d={`M${point(inlet?off+48:4)}L${point(inlet?4:off+48)}`} strokeWidth="2.4" stroke={color} markerEnd={`url(#arrow${a?0:1})`}/>
        <rect x={tx-49} y={ty-14} width="98" height="28" rx="14" fill="white" stroke={color}/>
        <text x={tx} y={ty+5} textAnchor="middle" fill={a?'#a83e12':'#00679e'} fontWeight="600" fontSize="13">{port.side} {inlet?'入口':'出口'} · {c['fluid_'+port.side as 'fluid_A'|'fluid_B'].type==='air'?'空气':'水'}</text>
      </g>
    })}
    <g transform="translate(66,365)" fontWeight="600" fontSize="13">
      <path d="M0 0H36m-6 -3 6 3 -6 3" stroke="#c23b3b" strokeWidth="2" fill="none"/><text x="41" y="5" fill="#c23b3b">x</text>
      <path d="M0 0V-36m-3 6 3 -6 3 6" stroke="#2e8f43" strokeWidth="2" fill="none"/><text x="-3" y="-42" fill="#2e8f43">y</text>
      {Z>0&&<><path d="M0 0L-26 -24m2 7 -2 -7 7 1" stroke="#2b62b8" strokeWidth="2" fill="none"/><text x="-36" y="-26" fill="#2b62b8">z</text></>}
    </g>
    <path d={`M${left} 7v12m0 -6H${right}m0 -6v12`} fill="none" stroke="#708892"/>
    <rect x={(left+right)/2-51} y="1" width="102" height="24" fill="var(--surface-panel)"/>
    <text x={(left+right)/2} y="18" textAnchor="middle" fill="#354c58" fontSize="14">L = {mm(L)} mm</text>
    <text x="380" y="411" textAnchor="middle" fontSize="13" fill="#506561">{names.slice(0,p.dimension).join(' × ')}　{p.domain_m.map(mm).join(' × ')} mm　{types[p.grid_kind!]}　{p.actual_shape!.join(' × ')}</text>
  </svg>
}
export function Plan({p,input,locked,c,error}:{p?:Preview;input?:Input;locked:boolean;c:Case;error:string}){
  const [mode,setMode]=useState(0)
  return <><div className="tools"><div className="seg">{['端口布局','求解网格','TPMS 晶格'].map((s,i)=><button key={s} onClick={()=>setMode(i)} aria-pressed={i===mode}>{s}</button>)}</div><div className="grow"/><span className="muted">{input?.tpms??'—'}　/　{p?.cell_count.toLocaleString()??'—'} 单元</span></div>
    <div className="plan">{error?<p className="warn">{error}</p>:!p||!input?<p>正在更新网格…</p>:!p.axes?<p>网格无效，请检查参数。</p>:mode!==2?<Diagram c={c} p={p} mesh={mode===1}/>:p.dimension!==3?<p>二维算例没有三维晶格，请切换到三维算例。</p>:locked?<p>计算期间暂停晶格预览。</p>:
      <Suspense fallback={<p>正在准备晶格…</p>}><Surface grid={p} input={input}/></Suspense>}</div>
    {mode!==2&&p&&<div className="diagnostics">
      {p.ports.filter(v=>!v.full_face).map(port=><p key={port.side+port.role}>{port.side} {port.role==='inlet'?'入口':'出口'}　{Object.entries(port.physical_opening.ranges_m).map(([a,range])=>{const cov=port.discrete_coverage.axes[a];return `${a}: ${range.map(mm).join('–')} mm · ${cov.cell_count} 格${cov.aligned_edges?'':'（未对齐）'}`}).join('　')}</p>)}
      {[...p.errors,...p.warnings].map((d,i)=><p key={i} className="warn">{message(d)}</p>)}
      {p.ports.length>0&&p.ports.every(v=>v.full_face)&&<p>两侧均为整面开口 · {p.dimension===2?'二维换热量按单位深度报告':'虚线表示背面端口'}</p>}
    </div>}
  </>
}
