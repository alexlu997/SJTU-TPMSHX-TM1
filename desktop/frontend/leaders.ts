// Use screen coordinates for both the plan and the orthographic viewport.
export const portColors={A:'#d9531e',B:'#078bcb'}
type Anchor={x:number;y:number;dx:number;dy:number;inlet:boolean;width?:number;height?:number}
type Point=number[]
type Rect=number[]
type Leader={k:Point;e:Point;label:Rect;cost:number;tx:number;align:'start'|'end'}

export function flowSymbol(dx:number,dy:number,toward:boolean,previous=''){
  // Hysteresis keeps a slowly rotating view stable near axial and diagonal poses.
  if(Math.hypot(dx,dy)<(previous==='⊙'||previous==='⊗'?4:2))return toward?'⊙':'⊗'
  const bias=previous==='→'||previous==='←' ? .9 : previous==='↑'||previous==='↓' ? 1.1 : 1
  return Math.abs(dx)>=bias*Math.abs(dy)?(dx>0?'→':'←'):(dy>0?'↓':'↑')
}
export function caption(name:string,symbol:string,inlet:boolean){
  return inlet&&(symbol==='↓'||symbol==='↑')?`${symbol} ${name}`:`${name} ${symbol}`
}
export function overlap([l,t,r,b]:Rect,[x,y,u,v]:Rect){return l<u&&r>x&&t<v&&b>y}
export function crosses([x,y]:Point,[u,v]:Point,[l,t,r,b]:Rect){
  if(Math.max(x,u)<l||Math.min(x,u)>r||Math.max(y,v)<t||Math.min(y,v)>b)return false
  // The segment normal is the only remaining separating axis.
  return Math.abs((l+r-2*x)*(v-y)-(t+b-2*y)*(u-x))<=(r-l)*Math.abs(v-y)+(b-t)*Math.abs(u-x)
}

export function intersect(a:Point,b:Point,p:Point,q:Point){
  const side=([x,y]:Point,[u,v]:Point,[r,s]:Point)=>(u-x)*(s-y)-(v-y)*(r-x)
  return side(a,b,p)*side(a,b,q)<0&&side(p,q,a)*side(p,q,b)<0
}

export const arrowPath='M0 -4H22V-9L38 0 22 9V4H0Z'

// Follow the outward ray from this opening to the last projected frame edge.
// The arrow itself always points along the projected physical flow direction.
export function portArrow({x,y,dx,dy,inlet}:Anchor,corners:Point[],scale=1){
  const dir=(inlet?-1:1)/Math.hypot(dx,dy),u=dx*dir,v=dy*dir
  let reach=0
  corners.forEach(([a,b],i)=>{
    for(const bit of [1,2,4])if(!(i&bit)){
      const [c,d]=corners[i+bit],det=u*(d-b)-v*(c-a)
      if(Math.abs(det)<1e-8)continue
      const t=((a-x)*v-(b-y)*u)/det
      if(t>=0&&t<=1)reach=Math.max(reach,((a-x)*(d-b)-(b-y)*(c-a))/det)
    }
  })
  const r=reach+18*scale,near=[x+r*u,y+r*v],far=[x+(r+38*scale)*u,y+(r+38*scale)*v]
  const padX=2+9*scale*Math.abs(v),padY=2+9*scale*Math.abs(u)
  const bounds=[Math.min(near[0],far[0])-padX,Math.min(near[1],far[1])-padY,
    Math.max(near[0],far[0])+padX,Math.max(near[1],far[1])+padY]
  return {bounds,transform:`translate(${inlet?far:near}) rotate(${Math.atan2(dy,dx)*180/Math.PI}) scale(${scale})`}
}

export function leaders(ports:Anchor[],w:number,h:number,corners:Point[],reserved:Rect[],defaultWidth=66){
  const taken=reserved.slice(),lines:Point[][]=[]
  for(const {x,y} of ports)taken.push([x-7,y-7,x+7,y+7])
  return ports.map(({x,y,dx,dy,inlet,width=defaultWidth,height=18},i)=>{
    const a=[x,y],ring=taken[reserved.length+i]
    if(x<6||y<6||x>w-6||y>h-6||reserved.some(b=>overlap(ring,b)))return
    const axial=Math.hypot(dx,dy)<3
    const normal=axial?(inlet?Math.PI:0):Math.atan2(inlet?-dy:dy,inlet?-dx:dx)
    let best:Leader|undefined
    // Try the outward fan first. Allow labels over the model only in tight views.
    for(let j=0;j<16;j++){
      const angle=normal+(j%2?j+1:-j)*Math.PI/16,c=Math.cos(angle),s=Math.sin(angle)
      const reach=Math.max(...corners.map(([u,v])=>(u-x)*c+(v-y)*s))
      for(const d of [56,80,32,110,148,18,194])for(const side of [1,-1]){
        const k=[x+d*c,y+d*s],e=[k[0]+side*14,k[1]],tx=e[0]+side*5
        const l=side>0?tx:tx-width,r=l+width
        if(Math.min(l,k[0])<5||Math.max(r,k[0])>w-5||k[1]<height/2+5||k[1]>h-height/2-5)continue
        // Penalize the label corner nearest the projected domain, not just the bend.
        const near=d+19*side*c+Math.min(0,width*side*c)-height*Math.abs(s)/2
        const cost=24*(1-Math.cos(angle-normal))+Math.abs(d-56)*.35+Math.max(0,reach+10-near)*1.4+
          (side*c<0?38:0)+(Math.abs(s)<.25||Math.abs(c)<.2?16:0)
        if(best&&cost>=best.cost)continue
        const label=[l-3,k[1]-height/2-3,r+3,k[1]+height/2+3]
        if(crosses(a,k,label)||taken.some(b=>overlap(label,b)||crosses(k,e,b)||(!overlap(ring,b)&&crosses(a,k,b))))continue
        if(lines.some(([p,q])=>crosses(p,q,label)||intersect(a,k,p,q)||intersect(k,e,p,q)))continue
        best={k,e,label,cost,tx,align:side>0?'start':'end'}
      }
    }
    if(best){taken.push(best.label);lines.push([a,best.k],[best.k,best.e])}
    return best
  })
}
