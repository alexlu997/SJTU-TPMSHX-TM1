import {call as invoke} from './bridge'
import {useEffectEvent, useLayoutEffect, useState} from 'react'
import type {Field, Input} from './data'
import type {Preview} from './Plan'
import {fieldCodes} from './recolor'

export const phaseCodes=['A','B','S'] as const
export const levels=['low','medium','high'] as const
type Descriptor={
  format:string;resource_id:string|null;source:'config'|'result';job_id?:string;result_id?:string
  phase:string;detail:string;topology:string;field?:string;phase_rule:string;domain_m:number[]
  vertex_count:number;triangle_count:number;byte_length:number
}
export type SurfaceData={descriptor:Descriptor;positions:Float32Array;normals:Float32Array;indices:Uint32Array;scalars?:Float32Array}
export type Source={grid:Preview;input:Input;f?:never;field?:never}|{grid:Preview;f:Field;field:number;input?:never}
type State={key:string;mesh?:SurfaceData;error?:string}
export const testing='__TM1_SELF_CHECK__' in window
export const transfers={described:0,opened:0,consumed:0,discarded:0,pending:0,errors:0,
  lastHash:'',geometryHash:'',descriptor:null as Descriptor|null,
  displayField:'',displayHash:'',recolorCount:0,geometryRebuilds:0}
// Hold one real reply in the hidden test to force a deterministic stale generation.
let hold:(()=>Promise<void>)|undefined
export function holdNextDescriptor(){
  let unblock!:()=>void,received!:()=>void
  const ready=new Promise<void>(resolve=>{received=resolve})
  const latch=new Promise<void>(resolve=>{unblock=resolve})
  hold=()=>{received();return latch}
  return {ready,unblock}
}
export async function digest(data:ArrayBuffer|Uint8Array<ArrayBuffer>){
  const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',data))
  return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('')
}

// Serialize both mounted views. Pending generations only run if still current.
let flight=Promise.resolve()
export function useMesh(source:Source,phaseIndex:number,detailIndex:number,enabled:boolean){
  const {f,input,field,grid}=source
  const phase=phaseCodes[phaseIndex],detail=levels[detailIndex]
  const request=f?{source:'result',job_id:f.job_id,result_id:f.result_id}:{source:'config',input}
  const key=enabled?JSON.stringify({request,phase,detail}):''
  const currentField=useEffectEvent(()=>f?fieldCodes[field]:undefined)
  const [state,set]=useState<State>({key:''})
  useLayoutEffect(()=>{
    let active=true
    set({key})
    if(!key)return
    async function load(){
      if(!active)return
      transfers.pending++
      try{
        // Only the first field travels with a new result geometry.
        const initial=currentField()
        transfers.described++
        const d=await invoke<Descriptor>('describe_mesh',{request:f?{...request,field:initial}:request,phase,detail})
        const match=d.format==='tm1.surface-mesh/0'&&d.source===request.source&&d.phase===phase&&d.detail===detail&&
          d.topology===(f?.topology??input?.tpms)&&d.domain_m.every((v,i)=>Math.abs(v-grid.domain_m[i])<=1e-12)&&
          (!f||(d.result_id===f.result_id&&d.job_id===f.job_id&&d.field===initial))
        let bytes=new ArrayBuffer(0)
        if(d.resource_id!==null){
          transfers.opened++
          if(testing&&hold){const wait=hold;hold=undefined;await wait()}
          const discard=!active||!match
          bytes=await invoke<ArrayBuffer>('mesh_bytes',{id:d.resource_id,discard})
          if(discard)transfers.discarded++;else transfers.consumed++
        }
        if(!active)return
        if(!match||!(bytes instanceof ArrayBuffer)||bytes.byteLength!==d.byte_length)throw Error('晶格网格与当前算例或结果不匹配')
        const v=d.vertex_count,t=d.triangle_count
        if(testing){
          transfers.lastHash=await digest(bytes)
          transfers.geometryHash=f?await digest(new Uint8Array(bytes,0,24*v+12*t)):transfers.lastHash
          transfers.descriptor=d
        }
        if(active)set({key,mesh:{descriptor:d,positions:new Float32Array(bytes,0,3*v),normals:new Float32Array(bytes,12*v,3*v),
          indices:new Uint32Array(bytes,24*v,3*t),scalars:f?new Float32Array(bytes,24*v+12*t,v):undefined}})
      }catch(e){transfers.errors++;if(active)set({key,error:String(e)})}
      finally{transfers.pending--}
    }
    const timer=setTimeout(()=>{flight=flight.then(load)},180)
    return ()=>{active=false;clearTimeout(timer)}
  },[key])
  return state.key===key?state:{key}
}
