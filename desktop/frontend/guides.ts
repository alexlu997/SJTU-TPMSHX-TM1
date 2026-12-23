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

export type AxisView=`${'+'|'-'}${'X'|'Y'|'Z'}`

export function projectAxis(camera:T.Camera,i:number,p:T.Vector3){
  p.set(0,0,0).setComponent(i,1).transformDirection(camera.matrixWorldInverse)
  return p.set(27*p.x,-27*p.y,p.z)
}

// A pole hides its antipode. Activate the front button again to reverse the view.
export function axisTarget(view:AxisView,depth:number):AxisView|undefined{
  if(depth<-.999)return
  if(depth>.999)return ((view[0]==='+'?'-':'+')+view[1]) as AxisView
  return view
}

export function gizmo(dial:HTMLElement,orient:(view:AxisView)=>void){
  const svg=document.createElementNS(ns,'svg')
  svg.setAttribute('viewBox','-38 -38 76 76');svg.setAttribute('aria-hidden','true');dial.append(svg)
  const items=['#c23b3b','#2e8f43','#2b62b8'].map((color,i)=>{
    const line=document.createElementNS(ns,'line'),axis=axes[i].toUpperCase(),plane=['YZ','XZ','XY'][i]
    line.setAttribute('stroke',color);svg.append(line)
    const ends=[1,-1].map(sign=>{
      const button=document.createElement('button'),view=((sign>0?'+':'-')+axis) as AxisView
      button.type='button';button.dataset.view=view;button.style.setProperty('--axis',color)
      if(sign>0)button.textContent=axis
      button.hidden=true;dial.append(button)
      let target:AxisView|undefined
      button.onclick=()=>{
        const destination=target
        if(!destination)return
        orient(destination)
        if(button.hidden)dial.querySelector<HTMLButtonElement>(`[data-view="${destination}"]`)!.focus({preventScroll:true})
      }
      return (p:T.Vector3)=>{
        const depth=sign*p.z,next=axisTarget(view,depth)
        if(next!==target){
          target=next;button.hidden=!target
          if(target){
            button.title=`沿 ${target} 轴查看（${plane} 平面）`
            button.setAttribute('aria-label',button.title)
          }
        }
        if(!target)return
        button.style.transform=`translate(${sign*p.x}px,${sign*p.y}px) translate(-50%,-50%)`
        button.style.zIndex=String(1001+Math.round(depth*1000))
      }
    })
    return {i,line,ends,p:new T.Vector3()}
  })
  function draw(camera:T.Camera){
    for(const {i,line,ends,p} of items){
      projectAxis(camera,i,p)
      line.setAttribute('x1',String(-p.x));line.setAttribute('y1',String(-p.y))
      line.setAttribute('x2',String(p.x));line.setAttribute('y2',String(p.y))
      for(const update of ends)update(p)
    }
  }
  return {draw,dispose(){dial.replaceChildren()}}
}
