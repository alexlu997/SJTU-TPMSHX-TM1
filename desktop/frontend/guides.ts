import * as T from 'three'
import {mergeGeometries} from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import {studioMaterial} from './geometry'
import type {Preview} from './Plan'

const portColors={A:'#D9531E',B:'#0EA5E9'}
const axes=['x','y','z']
const cube=Array.from({length:8},(_,i)=>[i&1,(i>>1)&1,(i>>2)&1])
const loop=[[0,0],[1,0],[1,1],[0,1],[0,0]]
export function guides(grid:Preview){
  const size=grid.domain_m,diag=Math.hypot(...size),length=.125*diag
  // Clear the projected half-depth at the isometric pose, including back ports.
  const gap=Math.min(.17*diag,.55*Math.min(...size))
  const corners=cube.map(bits=>new T.Vector3().fromArray(size.map((s,i)=>s*bits[i])))
  const positions:number[]=[],colors:number[]=[],parts:T.BufferGeometry[]=[]
  function edge(a:T.Vector3,b:T.Vector3,color:string,opacity:number){
    const c=new T.Color(color).toArray()
    positions.push(...a.toArray(),...b.toArray());colors.push(...c,opacity,...c,opacity)
  }
  for(let i=0;i<8;i++)for(const bit of [1,2,4])if(!(i&bit))edge(corners[i],corners[i+bit],'#364d64',.38)
  const domainCount=positions.length/3
  const ports=grid.ports.map(port=>{
    const {center_m,ranges_m}=port.physical_opening,color=portColors[port.side]
    const inlet=port.role==='inlet',flow=new T.Vector3().fromArray(port.flow_direction).normalize()
    const out=flow.clone().multiplyScalar(inlet?-1:1),center=new T.Vector3().fromArray(center_m)
    const inner=center.clone().addScaledVector(out,gap),outer=inner.clone().addScaledVector(out,length)
    const outline=loop.map(bits=>{
      const p=center.clone().addScaledVector(out,diag*.00035)
      Object.entries(ranges_m).forEach(([axis,r],i)=>p.setComponent(axes.indexOf(axis),r[bits[i]]))
      return p
    })
    for(let i=0;i<4;i++)edge(outline[i],outline[i+1],color,.98)
    const orientation=new T.Quaternion().setFromUnitVectors(new T.Vector3(0,1,0),flow)
    const start=inlet?outer:inner
    function part(g:T.BufferGeometry,dist:number){
      const p=start.clone().addScaledVector(flow,length*dist),c=new T.Color(color)
      g.applyQuaternion(orientation).translate(p.x,p.y,p.z)
      const attr=new T.Float32BufferAttribute(new Float32Array(g.attributes.position.count*3),3)
      for(let i=0;i<attr.count;i++)attr.setXYZ(i,c.r,c.g,c.b)
      g.setAttribute('color',attr);parts.push(g)
    }
    part(new T.CylinderGeometry(.046*length,.046*length,.69*length,24),.345)
    part(new T.ConeGeometry(.114*length,.31*length,24),.845)
    return {port,inner,outer,inlet}
  })
  const arrows=new T.Mesh(mergeGeometries(parts),studioMaterial('arrows'))
  for(const g of parts)g.dispose()
  const portCount=positions.length/3
  // Reserve the final twelve segments for the three moving planes.
  for(let i=0;i<12;i++)edge(corners[0],corners[0],'#293e50',.82)
  const pos=new T.Float32BufferAttribute(positions,3),rgba=new T.Float32BufferAttribute(colors,4)
  const lines=new T.LineSegments(new T.BufferGeometry().setAttribute('position',pos).setAttribute('color',rgba),
    new T.LineBasicMaterial({vertexColors:true,transparent:true,depthWrite:false}))
  arrows.frustumCulled=lines.frustumCulled=false
  function update(show:boolean,planes?:T.BufferGeometry){
    arrows.visible=show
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
  const group=new T.Group().add(arrows,lines)
  return {group,ports,corners,update,dispose(){
    for(const obj of [arrows,lines]){obj.geometry.dispose();obj.material.dispose()}
  }}
}

const ns='http://www.w3.org/2000/svg'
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

// Find an outward slot clear of the projected box, arrow shafts and earlier chips.
export function chipSlot([x,y]:number[],[u,v]:number[],width:number,height:number,corners:number[][],obstacles:number[][]){
  const a=Math.atan2(v-y,u-x),halfW=38,halfH=15
  let best:number[]|undefined,cost=Infinity
  for(let j=0;j<16;j++){
    const angle=a+j*Math.PI/8,dx=Math.cos(angle),dy=Math.sin(angle)
    const pad=halfW*Math.abs(dx)+halfH*Math.abs(dy)
    const bound=Math.max(...corners.map(([cx,cy])=>(cx-u)*dx+(cy-v)*dy))
    const dist=pad+Math.max(5,bound+7)
    for(let shift=0;shift<=96;shift+=24)for(const sign of [1,-1]){
      const left=u+dx*dist-dy*shift*sign,top=v+dy*dist+dx*shift*sign
      const score=dist+shift+28*(1-Math.cos(angle-a))
      if(score>=cost||left<halfW||top<halfH||left>width-halfW||top>height-halfH)continue
      if(obstacles.some(([l,t,r,b])=>l<left+halfW&&r>left-halfW&&t<top+halfH&&b>top-halfH))continue
      best=[left,top];cost=score
    }
  }
  return best
}
