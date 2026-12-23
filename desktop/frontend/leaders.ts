// Use screen coordinates for both the plan and the orthographic viewport.
export const portColors={A:'#d9531e',B:'#078bcb'}
type Anchor={x:number;y:number;dx:number;dy:number;inlet:boolean}
type Point=number[]
type Rect=number[]
type Leader={k:Point;e:Point;label:Rect;cost:number}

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

export function leaders(ports:Anchor[],w:number,h:number,corners:Point[],reserved:Rect[],width=66){
  const taken=reserved.slice(),lines:Point[][]=[]
  for(const {x,y} of ports)taken.push([x-7,y-7,x+7,y+7])
  return ports.map(({x,y,dx,dy,inlet},i)=>{
    const a=[x,y],ring=taken[reserved.length+i]
    if(x<6||y<6||x>w-6||y>h-6||reserved.some(b=>overlap(ring,b)))return
    const axial=Math.hypot(dx,dy)<3
    const normal=axial?(inlet?Math.PI:0):Math.atan2(inlet?-dy:dy,inlet?-dx:dx)
    let best:Leader|undefined
    // Try the outward fan first. Allow labels over the model only in tight views.
    for(let j=0;j<16;j++){
      const angle=normal+(j%2?j+1:-j)*Math.PI/16,c=Math.cos(angle),s=Math.sin(angle)
      const reach=Math.max(...corners.map(([u,v])=>(u-x)*c+(v-y)*s))
      for(const d of [56,80,32,110,148])for(const side of [1,-1]){
        const k=[x+d*c,y+d*s],e=[k[0]+side*width,k[1]]
        const l=Math.min(k[0],e[0]),r=l+width
        if(l<5||r>w-5||k[1]<26||k[1]>h-5)continue
        // Do not fold a downward leader back through its own caption.
        if(s>0&&side*c<0)continue
        const cost=24*(1-Math.cos(angle-normal))+Math.abs(d-56)*.35+Math.max(0,reach+24-d)*.6+
          (side*c<0?38:0)+(Math.abs(s)<.25||Math.abs(c)<.2?16:0)
        if(best&&cost>=best.cost)continue
        const label=[l-2,k[1]-23,r+2,k[1]+3]
        if(taken.some(b=>overlap(label,b))||lines.some(([p,q])=>crosses(p,q,label)||intersect(a,k,p,q)))continue
        if(taken.some(b=>!overlap(ring,b)&&crosses(a,k,b)))continue
        best={k,e,label,cost}
      }
    }
    if(best){taken.push(best.label);lines.push([a,best.k])}
    return best
  })
}
