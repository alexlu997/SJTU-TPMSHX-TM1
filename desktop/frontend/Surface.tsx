import {useLayoutEffect,useRef,useState,type ReactNode} from 'react'
import * as T from 'three'
import type {Case,Probe} from './data'
import type {Display} from './Fields'
import {gridMaterial,lattice,pick,planes,setClip,setScale,updateLatticeScalars} from './geometry'
import {defaultMap,type ColorMap} from './colormaps'
import {digest,phaseCodes,testing,transfers,useMesh,type Source} from './mesh'
import {fieldCodes} from './recolor'
import {RotateCcw} from 'lucide-react'
import {viewport} from './viewport'
import {benchmark,fieldTimings} from './bridge'
import './surface.css'

const labels=['流体 A','流体 B','固体 S']
function Options({items,index,select,name}:{items:string[];index:number;select:(i:number)=>void;name:string}){
  return <div role="group" aria-label={name} className="seg">{items.map((item,i)=><button key={item} aria-pressed={index===i} onClick={()=>select(i)}>{item}</button>)}</div>
}

type Props=Source & {
  setup?:Case;mode?:number;display?:Display;settingsOpen?:boolean;legend?:ReactNode
  map?:ColorMap;independent?:boolean;probe?:Probe|null;onPick?:(p:Probe|null)=>void
}
export default function Surface(props:Props){
  const {grid,f,field,onPick,probe,map=defaultMap,independent}=props
  const [ports,setShowPorts]=useState(true),[dismissed,dismiss]=useState(false)
  const target=useRef<HTMLDivElement>(null),view=useRef<ReturnType<typeof viewport>>(undefined)
  const [failed,setFailed]=useState(false),mode=props.mode??1
  const [setupPhase,setPhase]=useState(2),[setupDetail,setDetail]=useState(0)
  const {phase,detail,ports:showPorts}=props.display??{phase:setupPhase,detail:setupDetail,ports}
  const [axis,setAxis]=useState(1),[fraction,setFraction]=useState(.5)
  const distance=grid.domain_m[axis]*fraction,clipping=mode===2,hasMesh=mode!==0
  const {mesh,error}=useMesh(props,phase,detail,hasMesh&&!failed)
  const d=mesh?.descriptor
  const [ready,setReady]=useState(false)
  const hit=useRef<(h?:T.Intersection)=>void>(()=>{})
  useLayoutEffect(()=>{
    hit.current=h=>{
      const p=h&&f?pick(h,f,fieldCodes[field]):null
      if(p)p.phase=field
      onPick?.(p)
    }
  },[f,field,onPick])
  useLayoutEffect(()=>{
    const v=viewport(target.current!,grid,h=>hit.current(h),()=>setFailed(true),()=>dismiss(true),f,props.setup)
    if(!v){setFailed(true);return}
    view.current=v
    return ()=>{v.dispose();view.current=undefined}
  },[grid,f,props.setup])
  useLayoutEffect(()=>{
    view.current?.measure();view.current?.mark(probe?.world)
  },[probe,grid,clipping,independent,dismissed,props.settingsOpen])
  const surface=useRef<{obj:T.Mesh<T.BufferGeometry,T.ShaderMaterial>;field?:string}>(undefined)
  const planeField=hasMesh?undefined:field
  useLayoutEffect(()=>{
    const v=view.current
    if(!v||failed)return
    const obj=hasMesh?(mesh?.indices.length?lattice(mesh,v.clip,f??grid):null):
      f&&planeField!==undefined?new T.Mesh(planes(f),gridMaterial(f,planeField)):null
    setReady(!!obj)
    if(obj){
      v.data.add(obj)
      if(hasMesh)transfers.geometryRebuilds++
      surface.current={obj,field:mesh?.descriptor.field}
    }
    return ()=>{
      if(!obj)return
      surface.current=undefined;v.data.remove(obj);obj.geometry.dispose()
      obj.material.dispose()
    }
  },[grid,hasMesh,mesh,f,planeField,failed])
  useLayoutEffect(()=>{view.current?.guides(showPorts)},[grid,showPorts])
  useLayoutEffect(()=>{
    if(view.current)setClip(view.current.clip,clipping?axis:-1,distance)
  },[grid,clipping,axis,distance])
  useLayoutEffect(()=>{
    const current=surface.current
    if(!current||!mesh||!f||failed)return
    const code=fieldCodes[field]
    // The field can also change while the initial mesh is in flight.
    if(current.field!==code){
      updateLatticeScalars(current.obj,mesh,f,field)
      current.field=code;transfers.recolorCount++
    }
    transfers.displayField=code
    let active=true
    if(testing){
      const kelvin=current.obj.geometry.getAttribute('kelvin')
      void digest(kelvin.array.buffer as ArrayBuffer).then(hash=>{if(active)transfers.displayHash=hash})
    }
    return ()=>{active=false;transfers.displayHash='';transfers.displayField=''}
  },[grid,mesh,f,field,failed])
  useLayoutEffect(()=>{
    const v=view.current,obj=surface.current?.obj
    if(!v||failed)return
    if(obj&&!f)obj.material.uniforms.showPorts.value=showPorts
    if(obj&&f)setScale(obj.material,map,independent?f.ranges[field]:f.limits)
    v.render()
    if(benchmark&&obj&&f&&mode===0&&fieldTimings.unpacked&&!fieldTimings.submitted)fieldTimings.submitted=performance.now()
  },[grid,mode,mesh,f,field,failed,axis,distance,map,independent,showPorts])
  function change(set:(i:number)=>void,i:number){onPick?.(null);set(i)}
  function stop(e:React.SyntheticEvent){e.stopPropagation()}
  const status=error||(!d?'正在提取晶格…':!d.vertex_count?'此相为空，未生成网格':'')
  return <div className="scene" data-triangles={d?.triangle_count} data-topology={d?.topology} data-mode={mode} data-ready={ready&&!failed} data-phase={phaseCodes[phase]} data-field={field===undefined?'':fieldCodes[field]}>
    {!f&&<div className="scene-tools">
      <Options name="晶格相" items={labels} index={phase} select={i=>change(setPhase,i)}/>
      <Options name="精细度" items={['低','中','高']} index={detail} select={i=>change(setDetail,i)}/>
      <label className="port-switch"><input type="checkbox" checked={showPorts} onChange={e=>setShowPorts(e.target.checked)}/>端口标注</label>
    </div>}
    <div className="scene-frame">
      <div className="surface" ref={target}/>
      {clipping&&<div className="clip-controls" onPointerDown={stop} onPointerUp={stop} onClick={stop} onWheel={stop}>
        <Options name="剖切方向" items={['X','Y','Z']} index={axis} select={i=>change(setAxis,i)}/>
        <input type="range" aria-label="切面位置" min="0" max="1" step="0.0001" value={fraction}
          aria-valuetext={`${(distance*1000).toFixed(3)} mm`} onChange={e=>change(setFraction,e.target.valueAsNumber)}/>
        <output>{+(distance*1000).toFixed(3)} mm</output>
      </div>}
      <div className="gizmo" role="group" aria-label="视角" onPointerDown={stop} onPointerUp={stop} onClick={stop} onWheel={stop}>
        <div className="gizmo-dial"/>
        <button title="切换到等轴视图" onClick={()=>view.current?.orient('iso')}>等轴</button>
        <button title="复位视角和缩放" onClick={()=>view.current?.orient('reset')}><RotateCcw size={13} aria-hidden/>复位</button>
      </div>
      {props.legend}
      {f&&<div className={'hint'+(dismissed&&!probe?' faded':'')}>{probe?.world?<>
        <span>单元 ({probe.join(', ')}) · {probe.world.map(v=>+(1000*v).toFixed(4)).join('，')} mm</span>
        <button onClick={()=>onPick?.(null)}>清除</button></>:'拖动旋转 · 滚轮缩放 · 点击读取三相单元原值'}</div>}
    </div>
    {failed?<div className="scene-status">当前设备无法使用 WebGL 2，{f?'请切换到二维切片。':'请使用端口布局或求解网格。'}</div>:
      hasMesh&&status&&<div className="scene-status" role={error?'alert':'status'}>{status}</div>}
  </div>
}
