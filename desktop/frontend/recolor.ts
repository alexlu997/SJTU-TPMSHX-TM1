export const fieldCodes=['Ta','Tb','Ts'] as const

function centers(edges:Float64Array){
  const c=new Float64Array(edges.length-1)
  for(let i=0;i<c.length;i++)c[i]=.5*(edges[i]+edges[i+1])
  return c
}

// Find the right insertion point, clamped to [1,n-1].
function bracket(c:Float64Array,x:number){
  if(c.length===1)return {lo:0,hi:0,w:0}
  let lo=0,hi=c.length-1
  x=Math.max(c[0],Math.min(c[hi],x))
  while(hi-lo>1){
    const mid=(lo+hi)>>>1
    if(c[mid]<=x)lo=mid;else hi=mid
  }
  return {lo,hi,w:(x-c[lo])/(c[hi]-c[lo])}
}

// Match trilinear_sample_cell_field: reduce C-order values along z, y, then x.
export function trilinearSampleCellField(values:Float64Array,edges:Float64Array[],positions:Float32Array,
  out:Float32Array=new Float32Array(positions.length/3)){
  const [cx,cy,cz]=edges.map(centers),ny=cy.length,nz=cz.length
  for(let i=0;i<out.length;i++){
    const x=bracket(cx,positions[3*i]),y=bracket(cy,positions[3*i+1]),z=bracket(cz,positions[3*i+2])
    const a=(x.lo*ny+y.lo)*nz,b=(x.lo*ny+y.hi)*nz,c=(x.hi*ny+y.lo)*nz,d=(x.hi*ny+y.hi)*nz
    const c00=values[a+z.lo]*(1-z.w)+values[a+z.hi]*z.w
    const c01=values[b+z.lo]*(1-z.w)+values[b+z.hi]*z.w
    const c10=values[c+z.lo]*(1-z.w)+values[c+z.hi]*z.w
    const c11=values[d+z.lo]*(1-z.w)+values[d+z.hi]*z.w
    const c0=c00*(1-y.w)+c01*y.w,c1=c10*(1-y.w)+c11*y.w
    out[i]=c0*(1-x.w)+c1*x.w
  }
  return out
}
