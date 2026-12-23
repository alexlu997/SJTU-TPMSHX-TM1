import type { Preview } from './Plan'
import {extent,type Limits} from './colormaps'
export type Topology = 'Gyroid'|'Diamond'
export type Input = {preset:number;tpms:Topology} & Record<string,number|string>
export type Case = {
  geometry: { tpms:Topology; L_cell_mm:number; t_wall_mm:number; L_dom_m:number; H_dom_m:number; Lz_m?:number };
  fluid_A: Inlet; fluid_B: Inlet; solver:{Nx:number;Ny:number;Nz:number}
}
type Inlet = { type:string; T_in_K:number; u_mps:number; P_in_Pa:number }
export type Session = { generation:number; cases:Case[]; hello:{ protocol:string; package_version:string; native_libraries:{name:string}[] } }
export type Job = { id:string; state:string; resumeFailed?:boolean; warnings:{message:string}[]; progress:number|null; error?:string }
export type Metric = {value:number|null;unit:string;status:string}
export type Field = {
  job_id:string; result_id:string; topology:Topology; grid:Preview; shape:number[]; limits:Limits; ranges:Limits[]; converged:boolean;
  inletsK:[number,number]; metrics:Record<string,Metric>; requirements:Record<string,boolean>; status:string;
  axes:Float64Array[]; values:Float64Array[]
}
export type Probe = [number,number,number] & {phase?:number;cursor?:[number,number];world?:[number,number,number];smooth?:boolean;vertex?:{field:string;kelvin:number;indices:number[];weights:number[]}}
export type Report = Pick<Field,'inletsK'|'metrics'|'requirements'|'status'|'converged'> & {descriptor:{cell_shape:number[];job_id:string;result_id:string;resource_id:string;byte_length:number;format:string}}
export const presets=['空气 2D','空气 3D','上海 2D','上海 3D']
export const phases = ['流体 A','流体 B','固体']
export function unpack(raw:ArrayBuffer,report:Report,topology:Topology,grid:Preview): Field {
  const {descriptor:d,...meta}=report, shape=d.cell_shape
  if(!(raw instanceof ArrayBuffer)||d.format!=='tm1.field-block/0'||raw.byteLength!==d.byte_length)throw Error('场数据传输错误')
  if (![2,3].includes(shape.length)||shape.some(d=>!Number.isSafeInteger(d)||d<1)) throw Error('网格结构无效')
  let offset=0
  function take(size:number) {
    const result=new Float64Array(raw,offset,size)
    offset+=size*8
    return result
  }
  const axes=shape.map(d=>take(d+1))
  const cells=shape.reduce((a,b)=>a*b,1)
  const values=phases.map(()=>take(cells))
  if(offset!==raw.byteLength)throw Error('场数据长度不一致')
  const ranges=values.map(extent)
  const limits:Limits=[Math.min(...ranges.map(r=>r[0])),Math.max(...ranges.map(r=>r[1]))]
  if(grid.dimension!==shape.length||shape.some((n,i)=>grid.actual_shape?.[i]!==n||Math.abs(span(axes[i])-grid.domain_m[i])>1e-12))throw Error('运行快照与结果网格不一致')
  return {...meta,topology,grid,job_id:d.job_id,result_id:d.result_id,shape,axes,values,limits,ranges}
}
export function idx(f:Field,[i,j,k]:Probe){return (i*f.shape[1]+j)*(f.shape[2]??1)+k}
export function reading(f:Field,p:Probe,phase=p.phase!){
  return p.vertex?.kelvin??f.values[phase][idx(f,p)]
}
export function pressure(pa:number|null){
  if(pa===null)return '—'
  return Math.abs(pa)>=100?`${(pa/1000).toFixed(2)} kPa`:`${+pa.toPrecision(4)} Pa`
}
export function scalePoint(t:number,[lo,hi]:Limits){
  const outside=t>hi?'超上限':t<lo?'低于下限':''
  const y=outside?(t>hi?0:100):lo===hi?50:100*(hi-t)/(hi-lo)
  return {y,outside}
}
export function center(a:Float64Array,i:number){return 500*(a[i]+a[i+1])}
export function cell(a:Float64Array,x:number){
  let lo=0,hi=a.length-1
  while(hi-lo>1){const mid=(hi+lo)>>>1; if(a[mid]<=x)lo=mid;else hi=mid}
  return lo
}
export function span(a:Float64Array){return a[a.length-1]-a[0]}
// Clamp to the nearest cell center outside the interpolation interval.
export function weights(a:Float64Array,x:number){
  const mid=(i:number)=>(a[i]+a[i+1])/2
  let lo=0,hi=a.length-2
  if(x<=mid(lo))return {lo,hi:lo,t:0}
  if(x>=mid(hi))return {lo:hi,hi,t:0}
  while(hi-lo>1){const i=(lo+hi)>>>1;if(mid(i)<=x)lo=i;else hi=i}
  return {lo,hi,t:(x-mid(lo))/(mid(hi)-mid(lo))}
}
type Pair=ReturnType<typeof weights>
export function bilinear(f:Field,p:number,k:number,x:Pair,y:Pair){
  const a=f.values[p], nz=f.shape[2]??1,ny=f.shape[1]
  const val=(i:number,j:number)=>a[(i*ny+j)*nz+k]
  const row=(j:number)=>val(x.lo,j)*(1-x.t)+val(x.hi,j)*x.t
  return row(y.lo)*(1-y.t)+row(y.hi)*y.t
}
export function interpolated(f:Field,p:number,probe:Probe){
  const [x,y]=probe.cursor!
  return bilinear(f,p,probe[2],weights(f.axes[0],x),weights(f.axes[1],y))
}
export function defaults(c:Case){return {tpms:c.geometry.tpms,nx:c.solver.Nx,ny:c.solver.Ny,nz:c.solver.Nz,ta:c.fluid_A.T_in_K, tb:c.fluid_B.T_in_K, ua:c.fluid_A.u_mps, ub:c.fluid_B.u_mps, wall:c.geometry.t_wall_mm, cell:c.geometry.L_cell_mm}}
