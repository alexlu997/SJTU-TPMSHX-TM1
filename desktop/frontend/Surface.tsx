import {useLayoutEffect,useRef,useState,type ReactNode} from 'react'
import * as T from 'three'
import {cell,center,type Probe} from './data'
import {gridMaterial,lattice,pick,planes,setScale,updateLatticeScalars} from './geometry'
import {defaultMap,type ColorMap} from './colormaps'
import {digest,phaseCodes,testing,transfers,useMesh,type Source} from './mesh'
import {fieldCodes} from './recolor'
import {RotateCcw} from 'lucide-react'
import {viewport} from './viewport'
import {benchmark,fieldTimings} from './bridge'
import './surface.css'

const modes=['简化外表面','TPMS 晶格','正交切片']
const labels=['流体 A','流体 B','固体 S']
function Options({items,index,select,name}:{items:string[];index:number;select:(i:number)=>void;name:string}){
  return <div role="group" aria-label={name} className="seg">{items.map((item,i)=><button key={item} aria-pressed={index===i} onClick={()=>select(i)}>{item}</button>)}</div>
}

type Props=Source & {legend?:ReactNode;map?:ColorMap;independent?:boolean;probe?:Probe|null;onPick?:(p:Probe|null)=>void}
export default function Surface(props:Props){
  const {grid,f,field,onPick,probe,map=defaultMap,independent}=props
  const [showPorts,setShowPorts]=useState(true)
  const target=useRef<HTMLDivElement>(null),view=useRef<ReturnType<typeof viewport>>(undefined)
  const [failed,setFailed]=useState(false),[mode,setMode]=useState(f?0:1)
  const [phase,setPhase]=useState(2),[detail,setDetail]=useState(0)
  const [cuts,setCuts]=useState(()=>f?.shape.map(n=>Math.floor(n/2))??[])
  const {mesh,error}=useMesh(props,phase,detail,mode===1&&!failed)
  const d=mesh?.descriptor
  const [ready,setReady]=useState(false)
  const hit=useRef<(h?:T.Intersection)=>void>(()=>{})
  useLayoutEffect(()=>{
    hit.current=h=>onPick?.(h&&f?pick(h,f,fieldCodes[field]):null)
  },[f,field,onPick])
  useLayoutEffect(()=>{
    const v=viewport(target.current!,grid,h=>hit.current(h),()=>setFailed(true))
    if(!v){setFailed(true);return}
    view.current=v
    return ()=>{v.dispose();view.current=undefined}
  },[grid])
  useLayoutEffect(()=>{view.current?.mark(probe?.world)},[probe,grid])
  useLayoutEffect(()=>{
    const v=view.current
    if(!v||!f||mode!==2)return
    v.slices((axis,position)=>{
      const index=cell(f.axes[axis],position)
      onPick?.(null)
      setCuts(prev=>prev[axis]===index?prev:prev.map((n,i)=>axis===i?index:n))
    })
    return ()=>v.slices()
  },[grid,f,mode,onPick])
  const planeMaterial=useRef<T.ShaderMaterial|null>(null)
  const surface=useRef<{obj:T.Mesh<T.BufferGeometry,T.ShaderMaterial>;field?:string}>(undefined)
  const planeField=mode===1?undefined:field
  useLayoutEffect(()=>{
    if(!view.current||planeField===undefined||!f||failed)return
    const m=gridMaterial(f,planeField);planeMaterial.current=m
    return ()=>{m.dispose();planeMaterial.current=null}
  },[f,planeField,failed])
  useLayoutEffect(()=>{
    const v=view.current
    if(!v||failed)return
    const obj=mode===1?(mesh?.indices.length?lattice(mesh,f):null):
      f&&planeMaterial.current?new T.Mesh(planes(f,mode===2?cuts:undefined),planeMaterial.current):null
    setReady(!!obj)
    if(obj){
      v.data.add(obj)
      if(mode===1)transfers.geometryRebuilds++
      surface.current={obj,field:mesh?.descriptor.field}
    }
    return ()=>{
      if(!obj)return
      surface.current=undefined;v.data.remove(obj);obj.geometry.dispose()
      if(mode===1)obj.material.dispose()
    }
  },[grid,mode,cuts,mesh,f,planeField,failed])
  useLayoutEffect(()=>{
    view.current?.guides(showPorts,mode===2?surface.current?.obj.geometry:undefined)
  },[grid,mode,cuts,showPorts,planeField,f])
  useLayoutEffect(()=>{
    const current=surface.current
    if(!current||!mesh||!f||mode!==1||failed)return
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
  },[grid,mode,mesh,f,field,failed])
  useLayoutEffect(()=>{
    const v=view.current,obj=surface.current?.obj
    if(!v||failed)return
    if(obj&&f){
      setScale(obj.material,map,independent?f.ranges[field]:f.limits)
      if(mode!==1)obj.material.uniforms.uLighting.value=mode===2?0:.5
    }
    v.render()
    if(benchmark&&obj&&f&&mode===0&&fieldTimings.unpacked&&!fieldTimings.submitted)fieldTimings.submitted=performance.now()
  },[grid,mode,mesh,f,field,failed,cuts,map,independent,showPorts])
  function change(set:(i:number)=>void,i:number){onPick?.(null);set(i)}
  function stop(e:React.SyntheticEvent){e.stopPropagation()}
  const status=error||(!d?'正在提取晶格…':!d.vertex_count?'此相为空，未生成网格':'')
  return <div className="scene" data-triangles={d?.triangle_count} data-topology={d?.topology} data-mode={mode} data-ready={ready&&!failed} data-phase={phaseCodes[phase]} data-field={field===undefined?'':fieldCodes[field]}>
    <div className="scene-tools">
      {f&&<Options name="三维模式" items={modes} index={mode} select={i=>change(setMode,i)}/>}
      {mode===1&&<>
        <Options name="晶格相" items={labels} index={phase} select={i=>change(setPhase,i)}/>
        <Options name="精细度" items={['低','中','高']} index={detail} select={i=>change(setDetail,i)}/>
      </>}
      {mode===2&&f&&<div className="cuts">{[2,1,0].map(axis=><label key={axis}><span>{['YZ','XZ','XY'][axis]} · </span>{'xyz'[axis]} = {+center(f.axes[axis],cuts[axis]).toFixed(3)} mm
        <input type="range" aria-label={'xyz'[axis]+' 切面'} min="0" max={f.shape[axis]-1} value={cuts[axis]} onChange={e=>{
          onPick?.(null);const next=cuts.slice();next[axis]=+e.target.value;setCuts(next)
        }}/></label>)}</div>}
      <label className="port-switch"><input type="checkbox" checked={showPorts} onChange={e=>setShowPorts(e.target.checked)}/>端口标注</label>
    </div>
    <div className="scene-frame">
      <div className="surface" ref={target}/>
      <div className="gizmo" role="group" aria-label="视角" onPointerDown={stop} onPointerUp={stop} onClick={stop} onWheel={stop}>
        <div className="gizmo-dial"/>
        <button title="切换到等轴视图" onClick={()=>view.current?.orient('iso')}>等轴</button>
        <button title="复位视角和缩放" onClick={()=>view.current?.orient('reset')}><RotateCcw size={13} aria-hidden/>复位</button>
      </div>
      {props.legend}
    </div>
    {failed?<div className="scene-status">当前设备无法使用 WebGL 2，{f?'请切换到二维切片。':'请使用端口布局或求解网格。'}</div>:
      mode===1&&status&&<div className="scene-status" role={error?'alert':'status'}>{status}</div>}
  </div>
}
