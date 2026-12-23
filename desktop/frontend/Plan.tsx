import {lazy, Suspense, useState} from 'react'
import type {Case,Input} from './data'
import {caption,flowSymbol,leaders,portColors} from './leaders'
const Surface=lazy(()=>import('./Surface'))

type Diagnostic={code:string; details:Record<string,string|number>}
type Port={side:'A'|'B';role:'inlet'|'outlet';face:string;flow_direction:number[];full_face:boolean;
  physical_opening:{center_m:number[];ranges_m:Record<string,[number,number]>};
  discrete_coverage:{axes:Record<string,{cell_count:number;aligned_edges:boolean}>}}
export type Preview={format:string;dimension:number;domain_m:number[];requested_shape:number[];actual_shape:number[]|null;
  cell_count:number;grid_kind:string|null;axes:Record<string,{edges:number[];breaks:number[]}>|null;
  ports:Port[];warnings:Diagnostic[];errors:Diagnostic[]}
const mm=(x:number)=>+(x*1000).toFixed(5)
export function gridErrorMessage({code,details:d}:Diagnostic){
  const side=`${d.side} 侧${d.role?(d.role==='inlet'?'入口':'出口'):''}`
  switch(code){
    case 'grid.port_pair_incomplete':return `${side}的 ${d.axis} 中心和宽度须成对设置。`
    case 'grid.port_zero_coverage':return `${side}在 ${d.axis} 轴没有覆盖单元。`
    case 'grid.port_out_of_domain':return `${side}超出 ${d.axis} 轴范围。`
    case 'grid.build_failed':return '无法生成分段网格，请增加网格数量。'
    case 'geometry.invalid':return '结构尺寸无效，请核查胞元和壁厚。'
    default:return `请核查网格和几何参数（${code}）。`
  }
}
export function fluid(c:Case,side:'A'|'B'){return c[`fluid_${side}`].type==='air'?'空气':'水'}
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
    return <g><polygon points={[pos(0,0),pos(A,0),pos(A,B),pos(0,B)].join(' ')} fill={a===2?'#b7c9e0':b===2?'#edf3fc':'#d9e5f4'} stroke="#526987" strokeWidth="1.4"/>
      <path data-grid-lines="" d={lines} fill="none" stroke="#526985" strokeWidth=".65" opacity=".66"/>
      <path d={breaks} fill="none" stroke="var(--accent-main)" strokeWidth="1.8"/></g>
  }
  const [left]=xy([0,0]),[right]=xy([L,0])
  const anchors=p.ports.map(({physical_opening:{center_m:o},flow_direction,role})=>{
    const [x,y]=xy(o),[u,v]=xy(o.map((n,i)=>n+20*flow_direction[i]/scale))
    return {x,y,dx:u-x,dy:v-y,inlet:role==='inlet'}
  })
  const corners=Array.from({length:8},(_,i)=>xy([i&1?L:0,i&2?H:0,i&4?Z:0]))
  const slots=leaders(anchors,760,426,corners,[[0,0,760,30],[0,300,125,390],[0,392,760,426]],112)
  return <svg viewBox="0 0 760 426" role="img" aria-label={mesh?'求解网格':'物理端口布局'}>
    {Z>0&&<>{plane(0,2,[0,H,0])}{plane(2,1,[L,0,0])}</>}{plane(0,1,[0,0,0])}
    {p.ports.map(port=>{
      const {center_m:o,ranges_m:r}=port.physical_opening,axes=Object.keys(r)
      const corners=(Z?[[0,0],[1,0],[1,1],[0,1]]:[[0],[1]]).map(bits=>{
        const t=o.slice();axes.forEach((a,i)=>t[names.indexOf(a)]=r[a][bits[i]]);return xy(t)
      })
      const color=portColors[port.side],hidden=Z>0&&['x_min','y_min'].includes(port.face)
      return <g key={port.side+port.role} data-face={port.face} data-range={JSON.stringify(r)}>
        <polygon points={corners.join(' ')} fill={color} fillOpacity={hidden?.07:.21} stroke={color} strokeWidth={Z?2.3:4} strokeDasharray={hidden?'5 3':undefined}/>
      </g>
    })}
    <g className="port-leaders">{p.ports.map(({side,role},i)=>{
      const slot=slots[i]
      if(!slot)return null
      const {x,y,dx,dy,inlet}=anchors[i],{k,e}=slot
      return <g key={side+role}>
        <polyline points={`${x},${y} ${k} ${e}`}/>
        <circle cx={x} cy={y} r="3.5" fill="#ffffff" stroke="currentColor" strokeWidth="1.5"/>
        <text x={slot.tx} y={k[1]+4} textAnchor={slot.align}>{caption(`${side} ${inlet?'入口':'出口'} · ${fluid(c,side)}`,flowSymbol(dx,dy,false),inlet)}</text>
      </g>
    })}</g>
    <g transform="translate(66,365)" fontWeight="600" fontSize="13">
      <path d="M0 0H36m-6 -3 6 3 -6 3" stroke="#c23b3b" strokeWidth="2" fill="none"/><text x="41" y="5" fill="#c23b3b">x</text>
      <path d="M0 0V-36m-3 6 3 -6 3 6" stroke="#2e8f43" strokeWidth="2" fill="none"/><text x="-3" y="-42" fill="#2e8f43">y</text>
      {Z>0&&<><path d="M0 0L-26 -24m2 7 -2 -7 7 1" stroke="#2b62b8" strokeWidth="2" fill="none"/><text x="-36" y="-26" fill="#2b62b8">z</text></>}
    </g>
    <path d={`M${left} 7v12m0 -6H${right}m0 -6v12`} fill="none" stroke="#7185a1"/>
    <rect x={(left+right)/2-51} y="1" width="102" height="24" fill="var(--surface-panel)"/>
    <text x={(left+right)/2} y="18" textAnchor="middle" fill="var(--text-secondary)" fontSize="14">L = {mm(L)} mm</text>
    <text x="380" y="411" textAnchor="middle" fontSize="13" fill="var(--text-muted)">{names.slice(0,p.dimension).join(' × ')}　{p.domain_m.map(mm).join(' × ')} mm　{types[p.grid_kind!]}　{p.actual_shape!.join(' × ')}</text>
  </svg>
}
export function Plan({p,input,locked,c,invalid}:{p?:Preview;input?:Input;locked:boolean;c:Case;invalid:boolean}){
  const [mode,setMode]=useState(0)
  return <><div className="tools"><div className="seg">{['端口布局','求解网格','TPMS 晶格'].map((s,i)=><button key={s} onClick={()=>setMode(i)} aria-pressed={i===mode}>{s}</button>)}</div><div className="grow"/><span className="muted">{input?.tpms??'—'}　/　{p?.cell_count.toLocaleString()??'—'} 单元</span></div>
    <div className="plan">{invalid?null:!p||!input?<p>正在更新网格…</p>:mode!==2?<Diagram c={c} p={p} mesh={mode===1}/>:p.dimension!==3?<p>二维算例没有三维晶格，请切换到三维算例。</p>:locked?<p>计算期间暂停晶格预览。</p>:
      <Suspense fallback={<p>正在准备晶格…</p>}><Surface grid={p} input={input} setup={c}/></Suspense>}</div>
  </>
}
