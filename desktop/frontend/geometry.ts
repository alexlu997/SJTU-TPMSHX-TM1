import * as T from 'three'
import {cell, palette, type Field, type Probe} from './data'
import type {SurfaceData} from './mesh'
import {fieldCodes,trilinearSampleCellField} from './recolor'

// Map the interpolated scalar to the shared sRGB palette, not the reverse.
const ramp=`
uniform vec2 limits;
uniform vec3 lut[7];
vec4 temperature(float kelvin){
  float x=limits.x==limits.y ? 3.0 : 6.0*clamp((kelvin-limits.x)/(limits.y-limits.x),0.0,1.0);
  int i=min(5,int(x));
  return vec4(mix(lut[i],lut[i+1],x-float(i)),1.0);
}`
const lut=palette.map(hex=>new T.Color(hex).convertLinearToSRGB())
function scale(f:Field){return {limits:{value:new T.Vector2(...f.limits)},lut:{value:lut}}}

export function lattice(data:SurfaceData,f?:Field){
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(data.positions,3))
  g.setAttribute('normal',new T.BufferAttribute(data.normals,3))
  g.setIndex(new T.BufferAttribute(data.indices,1))
  if(f&&data.scalars){
    g.setAttribute('kelvin',new T.BufferAttribute(data.scalars.slice(),1))
    const mat=new T.ShaderMaterial({uniforms:scale(f),
      vertexShader:`attribute float kelvin; varying float value;
        void main(){value=kelvin;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
      fragmentShader:ramp+`varying float value; void main(){gl_FragColor=temperature(value);}`})
    return new T.Mesh(g,mat)
  }
  const color={A:0xe67b42,B:0x479fdb,S:0x6ab4aa}[data.descriptor.phase as 'A'|'B'|'S']
  return new T.Mesh(g,new T.MeshPhongMaterial({color,shininess:20,specular:0x373f40}))
}

export function updateLatticeScalars(obj:T.Mesh,data:SurfaceData,f:Field,fieldIndex:number){
  const attr=obj.geometry.getAttribute('kelvin'),out=attr.array as Float32Array
  if(fieldCodes[fieldIndex]===data.descriptor.field)out.set(data.scalars!)
  else trilinearSampleCellField(f.values[fieldIndex],f.axes,data.positions,out)
  attr.needsUpdate=true
}

// A single float texture holds the edge vectors and C-order cell values. A
// slice move changes only three quads, even on a highly elongated grid.
export function gridMaterial(f:Field,field:number){
  const [x,y,z]=f.axes,values=f.values[field],start=x.length+y.length+z.length
  const width=2048,height=Math.ceil((start+values.length)/width)
  const a=new Float32Array(width*height)
  a.set(x);a.set(y,x.length);a.set(z,x.length+y.length);a.set(values,start)
  const tex=new T.DataTexture(a,width,height,T.RedFormat,T.FloatType)
  tex.needsUpdate=true
  const mat=new T.ShaderMaterial({side:T.DoubleSide,uniforms:{...scale(f),cells:{value:tex},shape:{value:new T.Vector3(...f.shape)}},
    vertexShader:`varying vec3 point; void main(){point=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
    fragmentShader:ramp+`
      varying vec3 point;
      uniform highp sampler2D cells;
      uniform ivec3 shape;
      float atIndex(int i){return texelFetch(cells,ivec2(i%2048,i/2048),0).r;}
      int locate(float p,int start,int n){
        int left=0,right=n;
        while(right-left>1){int mid=(left+right)/2;if(atIndex(start+mid)<=p)left=mid;else right=mid;}
        return left;
      }
      void main(){
        int sy=shape.x+1,sz=sy+shape.y+1;
        int i=locate(point.x,0,shape.x),j=locate(point.y,sy,shape.y),k=locate(point.z,sz,shape.z);
        gl_FragColor=temperature(atIndex(sz+shape.z+1+(i*shape.y+j)*shape.z+k));
      }`})
  mat.addEventListener('dispose',()=>tex.dispose())
  return mat
}
export function planes(f:Field,cuts?:number[]){
  const xyz:number[]=[]
  for(let d=0;d<3;d++){
    const axis=f.axes[d],k=cuts?.[d]
    const values=k===undefined?[0,axis[axis.length-1]]:[(axis[k]+axis[k+1])/2]
    const u=(d+1)%3,v=(d+2)%3,p=[0,0,0]
    for(const value of values){
      p[d]=value
      for(const [a,b] of [[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]]){
        p[u]=a*f.axes[u][f.shape[u]];p[v]=b*f.axes[v][f.shape[v]];xyz.push(...p)
      }
    }
  }
  return new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(xyz,3))
}

export function pick(hit:T.Intersection,f:Field,field:string):Probe|null{
  const point=hit.object.worldToLocal(hit.point.clone()).toArray()
  const indices:Probe=[0,0,0]
  for(let d=0;d<3;d++){
    const a=f.axes[d],end=a[a.length-1],x=point[d]
    // Round only float32 storage noise at the outside faces back to the domain.
    const eps=end*2**-22
    if(!Number.isFinite(x)||x < -eps||x>end+eps)return null
    point[d]=Math.max(0,Math.min(end,x))
    indices[d]=cell(a,point[d])
  }
  indices.world=point
  const scalars=(hit.object as T.Mesh).geometry.getAttribute('kelvin'),b=hit.barycoord,face=hit.face
  if(scalars&&b&&face)indices.vertex={field,indices:[face.a,face.b,face.c],weights:b.toArray(),kelvin:b.x*scalars.getX(face.a)+b.y*scalars.getX(face.b)+b.z*scalars.getX(face.c)}
  return indices
}
