import * as T from 'three'
import {cell, type Field, type Probe} from './data'
import {defaultMap,tables,type ColorMap,type Limits} from './colormaps'
import type {SurfaceData} from './mesh'
import {fieldCodes,trilinearSampleCellField} from './recolor'

// Map the interpolated scalar to the shared sRGB palette, not the reverse.
const ramp=`
uniform vec2 limits;
uniform highp sampler2D lut;
vec3 temperature(float kelvin){
  float t=limits.x==limits.y ? 0.5 : clamp((kelvin-limits.x)/(limits.y-limits.x),0.0,1.0);
  return texelFetch(lut,ivec2(int(floor(t*255.0+0.5)),0),0).rgb;
}`
function scale(f:Field){
  const lut=new T.DataTexture(tables[defaultMap].bytes,256,1,T.RGBAFormat,T.UnsignedByteType)
  lut.colorSpace=T.SRGBColorSpace
  lut.magFilter=lut.minFilter=T.NearestFilter
  lut.generateMipmaps=false;lut.needsUpdate=true
  return {limits:{value:new T.Vector2(...f.limits)},lut:{value:lut}}
}
export function setScale(mat:T.ShaderMaterial,map:ColorMap,limits:Limits){
  mat.uniforms.limits.value.set(...limits)
  const lut:T.DataTexture=mat.uniforms.lut.value
  if(lut.image.data!==tables[map].bytes){lut.image.data=tables[map].bytes;lut.needsUpdate=true}
}

// Light in linear RGB. Scale all channels together to preserve chromaticity.
const studio=`
varying vec3 vNormal;
vec3 studio(vec3 base,float lighting){
  if(lighting==0.0)return base;
  vec3 N=normalize(vNormal)*(gl_FrontFacing?1.0:-1.0);
  vec3 V=vec3(0.,0.,1.),key=normalize(vec3(-.45,.65,1.)),fill=normalize(vec3(.75,-.4,.5));
  float face=max(dot(N,V),0.0);
  float gain=.35+.03*N.y+.65*max(dot(N,key),0.)+.12*max(dot(N,fill),0.)+.05*face;
  gain+=.04*pow(1.-face,3.)+.1*pow(max(dot(N,normalize(key+V)),0.),24.);
  if(lighting<1.)gain=clamp(.6+.4*(gain-.32)/.8,.6,1.);
  return base*min(gain,1./max(.001,max(base.r,max(base.g,base.b))));
}`
const output=`
  #include <colorspace_fragment>
}`
export function studioMaterial(source:Field|number|'arrows'){
  const scalar=typeof source==='object',arrows=source==='arrows'
  const mat=new T.ShaderMaterial({toneMapped:false,vertexColors:arrows,
    uniforms:scalar?scale(source):arrows?{}:{phaseColor:{value:new T.Color(source)}},
    vertexShader:`varying vec3 vNormal;
      ${scalar?'attribute float kelvin; varying float value;':'varying vec3 tint;'}
      ${!scalar&&!arrows?'uniform vec3 phaseColor;':''}
      void main(){
        ${scalar?'value=kelvin;':arrows?'tint=color;':'tint=phaseColor;'}
        vNormal=normalMatrix*normal;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);
      }`,
    fragmentShader:studio+(scalar?ramp+'varying float value;':'varying vec3 tint;')+`
      void main(){gl_FragColor=vec4(studio(${scalar?'temperature(value)':'tint'},1.),1.);`+output})
  if(scalar)mat.addEventListener('dispose',()=>mat.uniforms.lut.value.dispose())
  return mat
}

export function lattice(data:SurfaceData,f?:Field){
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(data.positions,3))
  g.setAttribute('normal',new T.BufferAttribute(data.normals,3))
  g.setIndex(new T.BufferAttribute(data.indices,1))
  if(f&&data.scalars){
    g.setAttribute('kelvin',new T.BufferAttribute(data.scalars.slice(),1))
    return new T.Mesh(g,studioMaterial(f))
  }
  const color={A:0xe67b42,B:0x479fdb,S:0x6b8db8}[data.descriptor.phase as 'A'|'B'|'S']
  return new T.Mesh(g,studioMaterial(color))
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
  const mat=new T.ShaderMaterial({side:T.DoubleSide,toneMapped:false,uniforms:{...scale(f),uLighting:{value:.5},cells:{value:tex},shape:{value:new T.Vector3(...f.shape)}},
    vertexShader:`varying vec3 point,vNormal; void main(){point=position;vNormal=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
    fragmentShader:studio+ramp+`
      uniform float uLighting;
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
        vec3 base=temperature(atIndex(sz+shape.z+1+(i*shape.y+j)*shape.z+k));
        gl_FragColor=vec4(studio(base,uLighting),1.);`+output})
  mat.addEventListener('dispose',()=>{tex.dispose();mat.uniforms.lut.value.dispose()})
  return mat
}
export function planes(f:Field,cuts?:number[]){
  const xyz:number[]=[],normals:number[]=[]
  for(let d=0;d<3;d++){
    const axis=f.axes[d],k=cuts?.[d]
    const values=k===undefined?[0,axis[axis.length-1]]:[(axis[k]+axis[k+1])/2]
    const u=(d+1)%3,v=(d+2)%3,p=[0,0,0]
    for(const value of values){
      p[d]=value
      const n=[0,0,0],vertices=[[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]]
      n[d]=value===0?-1:1
      if(n[d]<0)vertices.reverse()
      for(const [a,b] of vertices){
        normals.push(...n)
        p[u]=a*f.axes[u][f.shape[u]];p[v]=b*f.axes[v][f.shape[v]];xyz.push(...p)
      }
    }
  }
  return new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(xyz,3))
    .setAttribute('normal',new T.Float32BufferAttribute(normals,3))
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
