import * as T from 'three'
import type {Preview} from './Plan'
import {caption,flowSymbol,leaders,portColors} from './leaders'

const axes=['x','y','z']
const cube=Array.from({length:8},(_,i)=>[i&1,(i>>1)&1,(i>>2)&1])
const loop=[[0,0],[1,0],[1,1],[0,1],[0,0]]
export function guides(grid:Preview){
  const size=grid.domain_m,diag=Math.hypot(...size)
  const corners=cube.map(bits=>new T.Vector3().fromArray(size.map((s,i)=>s*bits[i])))
  const positions:number[]=[],colors:number[]=[]
  function edge(a:T.Vector3,b:T.Vector3,color:string,opacity:number){
    const c=new T.Color(color).toArray()
    positions.push(...a.toArray(),...b.toArray());colors.push(...c,opacity,...c,opacity)
  }
  for(let i=0;i<8;i++)for(const bit of [1,2,4])if(!(i&bit))edge(corners[i],corners[i+bit],'#364d64',.38)
  const domainCount=positions.length/3
  const ports=grid.ports.map(port=>{
    const {center_m,ranges_m}=port.physical_opening,color=portColors[port.side]
    const inlet=port.role==='inlet',flow=new T.Vector3().fromArray(port.flow_direction).normalize()
    const center=new T.Vector3().fromArray(center_m)
    const outline=loop.map(bits=>{
      const p=center.clone().addScaledVector(flow,(inlet?-1:1)*diag*.00035)
      Object.entries(ranges_m).forEach(([axis,r],i)=>p.setComponent(axes.indexOf(axis),r[bits[i]]))
      return p
    })
    for(let i=0;i<4;i++)edge(outline[i],outline[i+1],color,.98)
    return {port,center,flow,inlet,color}
  })
  const portCount=positions.length/3
  // Reserve the final twelve segments for the three moving planes.
  for(let i=0;i<12;i++)edge(corners[0],corners[0],'#293e50',.82)
  const pos=new T.Float32BufferAttribute(positions,3),rgba=new T.Float32BufferAttribute(colors,4)
  const lines=new T.LineSegments(new T.BufferGeometry().setAttribute('position',pos).setAttribute('color',rgba),
    new T.LineBasicMaterial({vertexColors:true,transparent:true,depthWrite:false}))
  lines.frustumCulled=false
  function update(show:boolean,planes?:T.BufferGeometry){
    for(let i=domainCount;i<portCount;i++)rgba.setW(i,show ? .98 : 0)
    rgba.needsUpdate=true
    let count=portCount
    if(planes){
      const p=planes.attributes.position
      for(let i=0;i<18;i+=6)for(const j of [0,1,1,2,2,5,5,0])pos.setXYZ(count++,p.getX(i+j),p.getY(i+j),p.getZ(i+j))
      pos.needsUpdate=true
    }
    lines.geometry.setDrawRange(0,count)
  }
  update(true)
  return {lines,ports,corners,update,dispose(){lines.geometry.dispose();lines.material.dispose()}}
}

const ns='http://www.w3.org/2000/svg'
export function portLeaders(helpers:ReturnType<typeof guides>,offset:T.Vector3){
  const svg=document.createElementNS(ns,'svg')
  svg.setAttribute('class','port-leaders');svg.setAttribute('pointer-events','none')
  const corners=helpers.corners.map(p=>p.clone().add(offset))
  const ports=helpers.ports.map(({port,center,flow,inlet,color})=>{
    const g=document.createElementNS(ns,'g'),line=document.createElementNS(ns,'polyline')
    const dot=document.createElementNS(ns,'circle'),text=document.createElementNS(ns,'text')
    g.dataset.port=port.face;g.setAttribute('color',color)
    dot.setAttribute('r','4.5');dot.setAttribute('fill','#ffffff');dot.setAttribute('stroke','currentColor');dot.setAttribute('stroke-width','2.1')
    g.append(line,dot,text);svg.append(g)
    const origin=center.clone().add(offset),end=origin.clone().addScaledVector(flow,offset.length()*.25)
    return {g,line,dot,text,origin,end,inlet,flow,name:port.side+(inlet?' 入口':' 出口'),symbol:''}
  })
  function draw(show:boolean,camera:T.Camera,project:(p:T.Vector3)=>number[],w:number,h:number,reserved:number[][]){
    if(!show){for(const {g} of ports)g.toggleAttribute('hidden',true);return}
    const anchors=ports.map(({origin,end,inlet})=>{
      const [x,y]=project(origin),[u,v]=project(end)
      return {x,y,dx:u-x,dy:v-y,inlet}
    })
    const slots=leaders(anchors,w,h,corners.map(project),reserved)
    ports.forEach((item,i)=>{
      const {g,line,dot,text,flow,name,inlet}=item,slot=slots[i]
      g.toggleAttribute('hidden',!slot)
      if(!slot)return
      const {x,y,dx,dy}=anchors[i],{k,e}=slot
      dot.setAttribute('cx',String(x));dot.setAttribute('cy',String(y))
      line.setAttribute('points',`${x},${y} ${k} ${e}`)
      text.setAttribute('x',String((k[0]+e[0])/2));text.setAttribute('y',String(k[1]-6))
      const symbol=flowSymbol(dx,dy,flow.dot(camera.position)>0,item.symbol)
      if(symbol!==item.symbol){item.symbol=symbol;text.textContent=caption(name,symbol,inlet)}
    })
  }
  return {svg,draw}
}

export function triad(){
  const svg=document.createElementNS(ns,'svg')
  svg.setAttribute('class','triad');svg.setAttribute('viewBox','-52 -52 104 104');svg.setAttribute('aria-label','空间方向')
  const items=['#C23B3B','#2E8F43','#2B62B8'].map((color,i)=>{
    const g=document.createElementNS(ns,'g'),line=document.createElementNS(ns,'path'),label=document.createElementNS(ns,'text')
    label.textContent=axes[i].toUpperCase();g.setAttribute('fill',color);g.append(line,label)
    return {i,g,line,label,p:new T.Vector3()}
  })
  function draw(camera:T.Camera){
    for(const {i,p,line,label} of items){
      p.set(0,0,0).setComponent(i,1).transformDirection(camera.matrixWorldInverse)
      const x=p.x,y=-p.y,l=Math.hypot(x,y),angle=Math.atan2(y,x)*180/Math.PI
      line.setAttribute('transform',`rotate(${angle})`)
      const d=34*l
      line.setAttribute('d',d<7?'M-3 0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0':`M0 -1.5H${d-7}v-2.5l8 4 -8 4v-2.5H0Z`)
      label.setAttribute('x',String(l<.2?-10:44*x));label.setAttribute('y',String(l<.2?13:44*y+4))
    }
    items.sort((a,b)=>a.p.z-b.p.z)
    for(const item of items)svg.append(item.g)
  }
  return {svg,draw}
}
