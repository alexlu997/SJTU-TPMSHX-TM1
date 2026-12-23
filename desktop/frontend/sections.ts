import parameters from '../../src/tm1/model_configs/model_parameters_v1.json' with {type:'json'}
import type {Topology} from './data'

export const period=64
const tau=2*Math.PI
export function levels(topology:Topology,cell:number,wall:number,delta=0){
  const [a,b]=parameters.geometry.level_set_coefficients[topology],r=wall/cell
  const c=a*r+b*r*r
  return [delta-c,delta+c]
}

// Sample one period in the two free axes. The origin matches signed_wall_grid.
export function section(topology:Topology,cell:number,wall:number,u:number,v:number,fixedMm:number,delta=0){
  const axis=3-u-v,s=[0,0,0],c=[0,0,0]
  const phase=tau*(fixedMm/cell)
  s[axis]=Math.sin(phase);c[axis]=Math.cos(phase)
  const values=new Float64Array(period*period)
  for(let j=0;j<period;j++){
    s[v]=Math.sin(tau*j/period);c[v]=Math.cos(tau*j/period)
    for(let i=0;i<period;i++){
      s[u]=Math.sin(tau*i/period);c[u]=Math.cos(tau*i/period)
      values[j*period+i]=topology==='Gyroid'?s[0]*c[1]+s[1]*c[2]+s[2]*c[0]:
        s[0]*s[1]*s[2]+s[0]*c[1]*c[2]+c[0]*s[1]*c[2]+c[0]*c[1]*s[2]
    }
  }
  const at=(i:number,j:number)=>values[(j%period)*period+i%period]
  return levels(topology,cell,wall,delta).map(level=>{
    let path=''
    for(let j=0;j<period;j++)for(let i=0;i<period;i++){
      const a=at(i,j)-level,b=at(i+1,j)-level,c=at(i+1,j+1)-level,d=at(i,j+1)-level
      const points:string[]=[]
      if((a<0)!==(b<0))points.push(`${(i+a/(a-b)).toFixed(3)},${j}`)
      if((b<0)!==(c<0))points.push(`${i+1},${(j+b/(b-c)).toFixed(3)}`)
      if((d<0)!==(c<0))points.push(`${(i+d/(d-c)).toFixed(3)},${j+1}`)
      if((a<0)!==(d<0))points.push(`${i},${(j+a/(a-d)).toFixed(3)}`)
      // Resolve a four-edge saddle with the bilinear asymptotic decider.
      if(points.length===4&&a*c<b*d)points.push(points.shift()!)
      for(let n=0;n<points.length;n+=2)path+=`M${points[n]}L${points[n+1]}`
    }
    return path
  })
}
