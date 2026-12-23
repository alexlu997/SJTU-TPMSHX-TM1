import * as T from 'three'
import {fluid,type Preview} from './Plan'
import type {Case,Field} from './data'
import {caption,flowSymbol,leaders,overlap,portColors} from './leaders'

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
  const pos=new T.Float32BufferAttribute(positions,3),rgba=new T.Float32BufferAttribute(colors,4)
  const lines=new T.LineSegments(new T.BufferGeometry().setAttribute('position',pos).setAttribute('color',rgba),
    new T.LineBasicMaterial({vertexColors:true,transparent:true,depthWrite:false}))
  lines.frustumCulled=false
  function update(show:boolean){
    for(let i=domainCount;i<portCount;i++)rgba.setW(i,show ? .98 : 0)
    rgba.needsUpdate=true
  }
  return {lines,ports,corners,update,dispose(){lines.geometry.dispose();lines.material.dispose()}}
}

const ns='http://www.w3.org/2000/svg'
// Intersect the projected outward ray with the twelve frame edges. Use the farthest crossing.
function silhouette(corners:number[][],x:number,y:number,u:number,v:number){
  let reach=0
  corners.forEach(([a,b],i)=>{
    for(const bit of [1,2,4])if(!(i&bit)){
      const [c,d]=corners[i+bit],det=u*(d-b)-v*(c-a)
      if(Math.abs(det)<1e-8)continue
      const t=((a-x)*v-(b-y)*u)/det
      if(t>=0&&t<=1)reach=Math.max(reach,((a-x)*(d-b)-(b-y)*(c-a))/det)
    }
  })
  return reach
}
function annotations(helpers:ReturnType<typeof guides>){
  const svg=document.createElementNS(ns,'svg'),ruler=document.createElementNS(ns,'g')
  const line=document.createElementNS(ns,'path'),size=document.createElementNS(ns,'text')
  svg.setAttribute('class','setup-guides');svg.setAttribute('aria-label','外框尺寸与流向示意')
  ruler.setAttribute('class','dimensions');ruler.append(line,size);svg.append(ruler)
  size.textContent=helpers.corners[7].toArray().map(x=>+(x*1000).toFixed(5)).join(' × ')+' mm'
  const arrows=helpers.ports.map(({color})=>{
    const path=document.createElementNS(ns,'path');path.setAttribute('fill',color);svg.append(path)
    return path
  })
  function draw(anchors:{x:number;y:number;dx:number;dy:number;inlet:boolean}[],corners:number[][],w:number,h:number,reserved:number[][]){
    const xs=corners.map(p=>p[0]),left=Math.min(...xs),right=Math.max(...xs)
    const y=Math.max(20,Math.min(...corners.map(p=>p[1]))-68)
    const box=[Math.min(left,w/2-94)-4,y-13,Math.max(right,w/2+94)+4,y+13]
    const visible=left>6&&right<w-6&&y+20<Math.min(...corners.map(p=>p[1]))
    ruler.toggleAttribute('hidden',!visible)
    if(visible){
      reserved.push(box)
      line.setAttribute('d',`M${left} ${y-6}v12m0 -6H${right}m0 -6v12`)
      size.setAttribute('x',String(w/2));size.setAttribute('y',String(y+4))
    }
    anchors.forEach(({x,y,dx,dy,inlet},i)=>{
      const length=Math.hypot(dx,dy),arrow=arrows[i]
      if(length<4){arrow.toggleAttribute('hidden',true);return}
      const dir=(inlet?-1:1)/length,u=dx*dir,v=dy*dir
      const r=silhouette(corners,x,y,u,v)+16
      const start=[x+r*u,y+r*v],end=[x+(r+34)*u,y+(r+34)*v]
      const bounds=[Math.min(start[0],end[0])-7,Math.min(start[1],end[1])-7,
        Math.max(start[0],end[0])+7,Math.max(start[1],end[1])+7]
      const hide=bounds[0]<2||bounds[1]<2||bounds[2]>w-2||bounds[3]>h-2||reserved.some(b=>overlap(b,bounds))||
        anchors.some(({x:a,y:b})=>overlap([a-7,b-7,a+7,b+7],bounds))
      arrow.toggleAttribute('hidden',hide)
      if(hide)return
      reserved.push(bounds)
      arrow.setAttribute('d','M0 -2H22V-6L34 0 22 6V2H0Z')
      arrow.setAttribute('transform',`translate(${inlet?end:start}) rotate(${Math.atan2(dy,dx)*180/Math.PI})`)
    })
  }
  return {svg,draw}
}

export function portLeaders(helpers:ReturnType<typeof guides>,offset:T.Vector3,f?:Field,setup?:Case){
  const svg=document.createElementNS(ns,'svg')
  svg.setAttribute('class','port-leaders');svg.setAttribute('pointer-events','none')
  const extra=setup?annotations(helpers):undefined
  const corners=helpers.corners.map(p=>p.clone().add(offset))
  const ports=helpers.ports.map(({port,center,flow,inlet})=>{
    const g=document.createElementNS(ns,'g'),line=document.createElementNS(ns,'polyline')
    const dot=document.createElementNS(ns,'circle'),text=document.createElementNS(ns,'text')
    g.dataset.port=port.face
    const name=port.side+(inlet?' 入口':' 出口')+(setup?' · '+fluid(setup,port.side):'')
    const title=document.createElementNS(ns,'tspan');text.append(title)
    if(f){
      const value=inlet?f.inletsK[port.side==='A'?0:1]:f.metrics['T_out_'+port.side].value
      const temp=document.createElementNS(ns,'tspan')
      temp.setAttribute('x','0');temp.setAttribute('dy','16');temp.textContent=value==null?'—':`${value.toFixed(1)} K`
      text.append(temp)
    }
    dot.setAttribute('r','3.5');dot.setAttribute('fill','#ffffff');dot.setAttribute('stroke','currentColor');dot.setAttribute('stroke-width','1.5')
    g.append(line,dot,text);svg.append(g)
    const origin=center.clone().add(offset),end=origin.clone().addScaledVector(flow,offset.length()*.25)
    return {g,line,dot,text,title,origin,end,inlet,flow,name,symbol:'',width:0,height:0,baseline:0}
  })
  function draw(show:boolean,camera:T.Camera,project:(p:T.Vector3)=>number[],w:number,h:number,reserved:number[][]){
    extra?.svg.toggleAttribute('hidden',!show)
    if(!show){for(const {g} of ports)g.toggleAttribute('hidden',true);return}
    const anchors=ports.map(item=>{
      const {origin,end,inlet,flow,name}=item,[x,y]=project(origin),[u,v]=project(end)
      const symbol=flowSymbol(u-x,v-y,flow.dot(camera.position)>0,item.symbol)
      if(symbol!==item.symbol){
        item.g.removeAttribute('hidden');item.symbol=symbol;item.title.textContent=caption(name,symbol,inlet)
        const {width,height,y}=item.text.getBBox()
        item.width=width;item.height=height;item.baseline=-y-height/2
      }
      return {x,y,dx:u-x,dy:v-y,inlet,width:item.width,height:item.height}
    })
    const projected=corners.map(project),obstacles=extra?reserved.slice():reserved
    extra?.draw(anchors,projected,w,h,obstacles)
    const slots=leaders(anchors,w,h,projected,obstacles)
    ports.forEach((item,i)=>{
      const {g,line,dot,text}=item,slot=slots[i]
      g.toggleAttribute('hidden',!slot)
      if(!slot)return
      const {x,y}=anchors[i],{k,e}=slot
      dot.setAttribute('cx',String(x));dot.setAttribute('cy',String(y))
      line.setAttribute('points',`${x},${y} ${k} ${e}`)
      text.setAttribute('text-anchor',slot.align)
      text.setAttribute('transform',`translate(${slot.tx} ${k[1]+item.baseline})`)
    })
  }
  return {svg,draw,guide:extra?.svg}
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
