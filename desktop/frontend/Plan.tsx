import {lazy, Suspense, useMemo, useState} from 'react'
import type {Case,Input} from './data'
import {period,section} from './sections'
import {caption,flowRoutes,flowSymbol,leaders,portColors} from './leaders'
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
function Section({input,u,v,fixed,origin,width,height,scale}:{input:Input;u:number;v:number;fixed:number;origin:number[];width:number;height:number;scale:number}){
  const {tpms,cell,wall}=input,id=`section-${u}-${v}`
  const paths=useMemo(()=>section(tpms,+cell,+wall,u,v,fixed*1000),[tpms,cell,wall,u,v,fixed])
  const unit=+cell/1000/period,axes=['1 0','0 -1','-.53 -.48']
  return <g transform={`translate(${origin}) matrix(${axes[u]} ${axes[v]} 0 0) scale(${scale*unit})`}>
    <defs><pattern id={id} patternUnits="userSpaceOnUse" width={period} height={period}>
      {paths.map((d,i)=><path key={i} d={d} fill="none" stroke="#647a90" strokeWidth="1.8" strokeLinecap="round"/>)}</pattern></defs>
    <rect width={width/unit} height={height/unit} fill={`url(#${id})`} opacity=".64"/>
  </g>
}

function route(points:number[][]){
  const toward=([x,y]:number[],[u,v]:number[])=>{
    const t=Math.min(.38,10/Math.hypot(u-x,v-y))
    return [x+(u-x)*t,y+(v-y)*t]
  }
  let path=`M${points[0]}`
  for(let i=1;i<points.length-1;i++){
    const p=points[i]
    path+=`L${toward(p,points[i-1])}Q${p} ${toward(p,points[i+1])}`
  }
  return path+`L${points.at(-1)}`
}

function Diagram({p,mesh,c,input}:{p:Preview;mesh:boolean;c:Case;input:Input}){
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
    const outline=[pos(0,0),pos(A,0),pos(A,B),pos(0,B)].join(' ')
    return <g><polygon points={outline} fill={a===2?'#dbe3eb':b===2?'#fff':'#f6f9fc'}/>
      {!mesh&&<Section input={input} u={a} v={b} fixed={fixed[3-a-b]} origin={pos(0,0)} width={A} height={B} scale={scale}/>}
      <polygon points={outline} fill="none" stroke="#3a4856" strokeWidth="1.4"/>
      <path data-grid-lines="" d={lines} fill="none" stroke="#526985" strokeWidth=".65" opacity=".66"/>
      <path d={breaks} fill="none" stroke="var(--accent-main)" strokeWidth="1.8"/></g>
  }
  const [left]=xy([0,H,Z]),[,top]=xy([L,H,0]),bottom=xy([L,0])[1]
  const flows=flowRoutes(p.ports,xy,48/scale)
  const arrows=flows.flatMap(({points})=>points.slice(1).map((p,i)=>[points[i],p]))
  const anchors=p.ports.map(({physical_opening:{center_m:o},flow_direction,role})=>{
    const [x,y]=xy(o),[u,v]=xy(o.map((n,i)=>n+20*flow_direction[i]/scale))
    return {x,y,dx:u-x,dy:v-y,inlet:role==='inlet'}
  })
  const corners=Array.from({length:8},(_,i)=>xy([i&1?L:0,i&2?H:0,i&4?Z:0]))
  const slots=leaders(anchors,760,426,corners,[[0,0,760,50],[0,300,125,390],[0,386,760,426],
    [696,top-10,739,bottom+10]],110,arrows)
  return <svg viewBox="0 0 760 426" role="img" aria-label={mesh?'求解网格':'物理端口布局'}>
    {Z>0&&<>{plane(0,2,[0,H,0])}{plane(2,1,[L,0,0])}</>}{plane(0,1,[0,0,0])}
    {p.ports.map(port=>{
      const {center_m:o,ranges_m:r}=port.physical_opening,axes=Object.keys(r)
      const corners=(Z?[[0,0],[1,0],[1,1],[0,1]]:[[0],[1]]).map(bits=>{
        const t=o.slice();axes.forEach((a,i)=>t[names.indexOf(a)]=r[a][bits[i]]);return xy(t)
      })
      const color=portColors[port.side],hidden=Z>0&&['x_min','y_min','z_max'].includes(port.face)
      return <g key={port.side+port.role} data-face={port.face} data-range={JSON.stringify(r)}>
        <polygon points={corners.join(' ')} fill={color} fillOpacity={hidden?.07:.21} stroke={color} strokeWidth={Z?2.3:4} strokeDasharray={hidden?'5 3':undefined}/>
      </g>
    })}
    <g aria-label="流向示意">{flows.map(({side,points})=>{
      const d=route(points),color=portColors[side]
      return <g key={side} data-flow={side} fill="none">
        <defs><marker id={'flow-'+side} orient="auto" refX="8" refY="5" markerWidth="5" markerHeight="5" viewBox="0 0 10 10">
          <path d="M0 0L10 5 0 10Z" fill={color}/></marker></defs>
        <path d={d} stroke="white" strokeWidth="7" strokeOpacity=".88"/>
        <path d={d} stroke={color} strokeWidth="2.6" markerEnd={`url(#flow-${side})`}/>
      </g>
    })}</g>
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
    <g className="dimensions">
      <path d={`M${left} 25v14m0 -7h${L*scale}m0 -7v14 M709 ${top}h14m-7 0V${bottom}m-7 0h14`}/>
      <text x={left+L*scale/2} y="36">{mm(L)} mm</text>
      <text transform={`translate(720 ${(top+bottom)/2}) rotate(-90)`}>{mm(H)} mm</text>
    </g>
    <g fontSize="12" fill="var(--text-muted)">
      <text x="20" y="411">流向示意　{p.domain_m.map(mm).join(' × ')} mm</text>
      <text x="740" y="411" textAnchor="end">{mesh?`${types[p.grid_kind!]} · ${p.actual_shape!.join(' × ')}`:
        `${input.tpms} ${Z?'截面':'参考截面 (z = 0)'} · 胞元 ${input.cell} mm · 壁厚 ${input.wall} mm`}</text>
    </g>
  </svg>
}
export function Plan({p,input,locked,c,invalid}:{p?:Preview;input?:Input;locked:boolean;c:Case;invalid:boolean}){
  const [mode,setMode]=useState(0)
  return <><div className="tools"><div className="seg">{['端口布局','求解网格','TPMS 晶格'].map((s,i)=><button key={s} onClick={()=>setMode(i)} aria-pressed={i===mode}>{s}</button>)}</div><div className="grow"/><span className="muted">{input?.tpms??'—'}　/　{p?.cell_count.toLocaleString()??'—'} 单元</span></div>
    <div className="plan">{invalid?null:!p||!input?<p>正在更新网格…</p>:mode!==2?<Diagram c={c} p={p} input={input} mesh={mode===1}/>:p.dimension!==3?<p>二维算例没有三维晶格，请切换到三维算例。</p>:locked?<p>计算期间暂停晶格预览。</p>:
      <Suspense fallback={<p>正在准备晶格…</p>}><Surface grid={p} input={input} setup={c}/></Suspense>}</div>
  </>
}
