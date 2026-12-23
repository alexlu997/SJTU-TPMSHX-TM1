import * as T from 'three'
import {cell, type Field, type Probe} from './data'
import {defaultMap,tables,type ColorMap,type Limits} from './colormaps'
import type {Preview} from './Plan'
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

// Shade the display color in linear RGB, never the temperature attribute.
const studio=`
uniform vec3 domain;
uniform vec4 uClip;
varying vec3 vNormal,vPos;
vec3 studio(vec3 base){
  vec3 N=normalize(vNormal)*(gl_FrontFacing?1.0:-1.0);
  vec3 L=normalize(vec3(-.45,.65,1.)),viewDir=vec3(0.,0.,-1.);
  vec3 edge=min(vPos,domain-vPos);
  float depth=min(edge.x,min(edge.y,edge.z))/min(domain.x,min(domain.y,domain.z));
  float ambient=mix(1.,.60,smoothstep(0.,.45,depth));
  float specular=.18*pow(max(dot(reflect(viewDir,N),L),0.),28.);
  vec3 sky=vec3(.032,.036,.045)*(.4*N.z+.6);
  base=mix(base,vec3(dot(base,vec3(.2126,.7152,.0722))),.06);
  return ambient*(base*(.45+.65*max(dot(N,L),0.))+sky+specular);
}`
const output=`
  #include <colorspace_fragment>
}`
// Each opening is a zero-depth box in local meters. The fourth component identifies its side.
function openings(grid:Preview){
  const centers:T.Vector4[]=[],extents:T.Vector3[]=[]
  for(const {physical_opening:{center_m,ranges_m},side} of grid.ports){
    centers.push(new T.Vector4(...center_m).setW(side==='A'?0:1))
    extents.push(new T.Vector3().fromArray(['x','y','z'].map(axis=>{
      const range=ranges_m[axis]
      return range?(range[1]-range[0])/2:0
    })))
  }
  return {centers:{value:centers},extents:{value:extents},showPorts:{value:true}}
}
const clay=`
  uniform vec4 centers[4];uniform vec3 extents[4];uniform bool showPorts;
  vec3 porcelain(){
    vec3 base=vec3(.92,.94,.96);
    if(!showPorts)return base;
    float falloff=.17*min(domain.x,min(domain.y,domain.z));
    vec3 tint=vec3(0.);float weight=0.;
    for(int i=0;i<4;i++){
      vec3 d=max(abs(vPos-centers[i].xyz)-extents[i],vec3(0.));
      float amount=exp(-dot(d,d)/(falloff*falloff));
      tint+=amount*mix(vec3(.99,.30,.12),vec3(.05,.52,.80),centers[i].w);
      weight+=amount;
    }
    return mix(base,tint/max(weight,.001),min(weight,1.)*.75);
  }`
function studioMaterial(source:Field|Preview,domain:number[],clip:T.Vector4){
  const scalar=!('ports' in source)
  const mat=new T.ShaderMaterial({toneMapped:false,side:T.DoubleSide,
    uniforms:{domain:{value:new T.Vector3().fromArray(domain)},uClip:{value:clip},
      ...(scalar?scale(source):openings(source))},
    vertexShader:`varying vec3 vNormal,vPos;
      ${scalar?'attribute float kelvin; varying float value;':''}
      void main(){
        ${scalar?'value=kelvin;':''}
        vPos=position;vNormal=normalMatrix*normal;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);
      }`,
    fragmentShader:studio+(scalar?ramp+'varying float value;':clay)+`
      void main(){
        if(dot(vPos,uClip.xyz)+uClip.w<0.)discard;
        gl_FragColor=vec4(studio(${scalar?'temperature(value)':'porcelain()'}),1.);`+output})
  if(scalar)mat.addEventListener('dispose',()=>mat.uniforms.lut.value.dispose())
  return mat
}

// Fit the ellipse to the retained XY footprint with the same plane as the lattice.
export function contactShadow([x,y,z]:number[],clip:T.Vector4){
  const plane=new T.PlaneGeometry(1.55*x,1.85*y)
  const material=new T.ShaderMaterial({transparent:true,depthWrite:false,toneMapped:false,
    uniforms:{span:{value:new T.Vector2(x,y)},uClip:{value:clip}},
    vertexShader:`uniform vec2 span;uniform vec4 uClip;varying vec2 offset;
    void main(){
      vec2 size=vec2(1.);
      if(uClip.x<0.)size.x=uClip.w/span.x;
      if(uClip.y>0.)size.y=1.+uClip.w/span.y;
      vec2 center=(size-1.)*span*vec2(.5,-.5);
      offset=2.*uv-1.;
      gl_Position=projectionMatrix*modelViewMatrix*vec4(position.xy*size+center,0.,1.);
    }`,
    fragmentShader:`varying vec2 offset;void main(){
      float fade=1.-smoothstep(.02,1.,dot(offset,offset));
      gl_FragColor=vec4(.025,.044,.075,.18*fade*fade);`+output})
  const shadow=new T.Mesh(plane,material)
  shadow.position.set(x/2,y/2,-.12*z)
  return shadow
}

// Peel from the sides that face the default camera (+X, -Y, +Z).
export function setClip(plane:T.Vector4,axis:number,d:number){
  const sign=axis===1?1:-1
  plane.set(0,0,0,axis<0?1:Math.fround(-sign*d))
  if(axis>=0)plane.setComponent(axis,sign)
}

export function visibleHit(hits:T.Intersection<T.Mesh<T.BufferGeometry,T.ShaderMaterial>>[]){
  return hits.find(({object,point})=>{
    const clip:T.Vector4|undefined=object.material.uniforms.uClip?.value
    if(!clip)return true
    const p=object.worldToLocal(point.clone())
    return Math.fround(p.x*clip.x+p.y*clip.y+p.z*clip.z)+clip.w>=0
  })
}

export function lattice(data:SurfaceData,clip:T.Vector4,source:Field|Preview){
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(data.positions,3))
  g.setAttribute('normal',new T.BufferAttribute(data.normals,3))
  g.setIndex(new T.BufferAttribute(data.indices,1))
  if(data.scalars)g.setAttribute('kelvin',new T.BufferAttribute(data.scalars.slice(),1))
  return new T.Mesh(g,studioMaterial(source,data.descriptor.domain_m,clip))
}

export function updateLatticeScalars(obj:T.Mesh,data:SurfaceData,f:Field,fieldIndex:number){
  const attr=obj.geometry.getAttribute('kelvin'),out=attr.array as Float32Array
  if(fieldCodes[fieldIndex]===data.descriptor.field)out.set(data.scalars!)
  else trilinearSampleCellField(f.values[fieldIndex],f.axes,data.positions,out)
  attr.needsUpdate=true
}

// A single float texture holds the edge vectors and C-order cell values.
export function gridMaterial(f:Field,field:number){
  const [x,y,z]=f.axes,values=f.values[field],start=x.length+y.length+z.length
  const width=2048,height=Math.ceil((start+values.length)/width)
  const a=new Float32Array(width*height)
  a.set(x);a.set(y,x.length);a.set(z,x.length+y.length);a.set(values,start)
  const tex=new T.DataTexture(a,width,height,T.RedFormat,T.FloatType)
  tex.needsUpdate=true
  const mat=new T.ShaderMaterial({side:T.DoubleSide,toneMapped:false,uniforms:{...scale(f),cells:{value:tex},shape:{value:new T.Vector3(...f.shape)}},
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
        vec3 base=temperature(atIndex(sz+shape.z+1+(i*shape.y+j)*shape.z+k));
        gl_FragColor=vec4(base,1.);`+output})
  mat.addEventListener('dispose',()=>{tex.dispose();mat.uniforms.lut.value.dispose()})
  return mat
}
export function planes(f:Field){
  const xyz:number[]=[],normals:number[]=[]
  for(let d=0;d<3;d++){
    const axis=f.axes[d],values=[0,axis[axis.length-1]]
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
