// Run without a WebView or Worker.
import {fileURLToPath} from 'node:url'
import {after, test} from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {createServer} from 'vite'

const root=fileURLToPath(new URL('../',import.meta.url))
const server=await createServer({root,configFile:false,server:{middlewareMode:true,watch:null,hmr:false},optimizeDeps:{noDiscovery:true}})
after(()=>server.close())
const {maps,defaultMap,tables,colorIndex,extent}=await server.ssrLoadModule('/frontend/colormaps.ts')
const {axisTarget,guides,projectAxis}=await server.ssrLoadModule('/frontend/guides.ts')
const {flowSymbol,leaders,crosses,overlap,portArrow}=await server.ssrLoadModule('/frontend/leaders.ts')
const {contactShadow,gridMaterial,lattice,pick,planes,setClip,setScale,updateLatticeScalars,visibleHit}=await server.ssrLoadModule('/frontend/geometry.ts')
const {scalePoint,pressure,reading,cell}=await server.ssrLoadModule('/frontend/data.ts')
const {relative}=await server.ssrLoadModule('/frontend/dpi.ts')
const {section,levels}=await server.ssrLoadModule('/frontend/sections.ts')
const {compact,request}=await server.ssrLoadModule('/frontend/workbench/SetupInspector.tsx')

test('compact inputs never change the raw request',()=>{
  const form={tpms:'Gyroid',nx:'92',ny:'14',nz:'10',ta:'422.0583382933427',tb:'300.03908245097393',ua:'22.059876',ub:'.1337456'}
  const before=request(3,form)
  assert.deepEqual(['ta','tb','ua','ub'].map(k=>compact(form[k],k[0]==='t'?'K':'m/s')),['422.06','300.04','22.06','0.1337'])
  assert.equal(compact('7','mm'),'7');assert.equal(compact('','mm'),'')
  assert.deepEqual(request(3,form),before);assert.equal(before.ta,422.0583382933427)
})

test('both signed wall contours use the model coefficients and the actual face phase',async()=>{
  const {default:model}=await import('../../src/tm1/model_configs/model_parameters_v1.json',{with:{type:'json'}})
  for(const topology of ['Gyroid','Diamond']){
    const [a,b]=model.geometry.level_set_coefficients[topology],r=.6/7,c=a*r+b*r*r
    assert.deepEqual(levels(topology,7,.6,.01),[.01-c,.01+c])
    for(const [u,v] of [[0,1],[0,2],[2,1]]){
      const pair=section(topology,7,.6,u,v,0)
      assert.equal(new Set(pair).size,2);assert.ok(pair.every(d=>d.startsWith('M')))
      assert.notDeepEqual(pair,section(topology,7,.6,u,v,1.1))
      assert.notDeepEqual(pair,section(topology,7,.7,u,v,0))
    }
  }
})

test('each arrow stays outside the frame on its physical port centerline',()=>{
  const corners=Array.from({length:8},(_,i)=>[i&1?500:100,i&2?300:100])
  const ports=[{x:100,y:200,dx:1,dy:0,inlet:true},{x:500,y:200,dx:1,dy:0,inlet:false},
    {x:440,y:100,dx:0,dy:1,inlet:true},{x:160,y:300,dx:0,dy:1,inlet:false}]
  const arrows=ports.map(p=>portArrow(p,corners))
  assert.deepEqual(arrows.map(a=>a.transform),['translate(44,200) rotate(0) scale(1)','translate(518,200) rotate(0) scale(1)',
    'translate(440,44) rotate(90) scale(1)','translate(160,318) rotate(90) scale(1)'])
  assert.ok(arrows.every(a=>!overlap(a.bounds,[100,100,500,300])))
  assert.deepEqual(portArrow({...ports[0],x:140},corners),arrows[0])
})

test('leaders clear the bottom clip bar and adjacent controls',()=>{
  for(const w of [894,1073,640,629,721,1962]){
    const h=417,d=w<920?150:202,y=h-(w<920?46:10)
    const reserved=[[12,h-(w<720?125:98),w<720?102:w<760?202:210,h-10],[w/2-d,y-41,w/2+d,y],[w-104,.17*h,w-12,.83*h]]
    assert.ok(reserved.every((r,i)=>!reserved.slice(i+1).some(b=>overlap(r,b))))
    const ports=[{x:w/2,y:290,dx:0,dy:20,inlet:false,height:32}]
    const [slot]=leaders(ports,w,h,[[0,0],[w,300]],reserved)
    assert.ok(slot&&reserved.every(b=>!overlap(b,slot.label)&&!crosses([w/2,290],slot.k,b)&&!crosses(slot.k,slot.e,b)))
  }
})
const {trilinearSampleCellField}=await server.ssrLoadModule('/frontend/recolor.ts')
const axes=[[0,.125,.5,1],[0,.25,1],[0,.75,1]].map(a=>new Float64Array(a))
const f={axes,shape:[3,2,2],values:[Float64Array.from({length:12},(_,i)=>300+i)],limits:[300,311]}
function probe(obj,x,y){
  const group=new T.Group()
  group.position.set(-.5,-.5,-.5);group.add(obj);group.updateMatrixWorld(true)
  const ray=new T.Raycaster(new T.Vector3(x-.5,y-.5,2),new T.Vector3(0,0,-1))
  const [hit]=ray.intersectObject(obj)
  assert.ok(hit)
  return pick(hit,f,'Ta')
}

test('scientific tables clamp and round sRGB samples, including a constant field',()=>{
  assert.equal(defaultMap,'Turbo')
  assert.deepEqual(maps,['Turbo','Coolwarm','Viridis','Plasma','Inferno'])
  assert.deepEqual([...tables.Plasma.bytes.slice(0,4)],[13,8,135,255])
  assert.deepEqual([...tables.Plasma.bytes.slice(-4)],[240,249,33,255])
  for(const name of maps){
    const {bytes,css}=tables[name]
    assert.equal(bytes.length,1024);assert.equal(css.length,256)
    for(let i=0;i<256;i++)assert.equal(bytes[4*i+3],255)
  }
  assert.deepEqual([...tables.Coolwarm.bytes.slice(0,4)],[59,76,192,255])
  assert.deepEqual([...tables.Coolwarm.bytes.slice(508,516)],[220,220,221,255,222,220,219,255])
  assert.deepEqual([...tables.Coolwarm.bytes.slice(-4)],[180,4,38,255])
  const limits=extent(new Float64Array([309,300,310,304]))
  assert.deepEqual(limits,[300,310])
  assert.deepEqual([290,300,305,310,320].map(t=>colorIndex(t,limits)),[0,0,128,255,255])
  assert.equal(colorIndex(5,[5,5]),128)
})

test('changing the scale updates the LUT in place without touching grid data',()=>{
  const mat=gridMaterial(f,0),{lut,cells,limits}=mat.uniforms,tex=lut.value,grid=cells.value
  assert.equal(tex.image.data,tables.Turbo.bytes)
  assert.equal(tex.colorSpace,T.SRGBColorSpace);assert.equal(tex.minFilter,T.NearestFilter)
  assert.equal(tex.generateMipmaps,false);assert.equal(mat.toneMapped,false)
  setScale(mat,'Inferno',[301,303]);const version=tex.version
  assert.equal(lut.value,tex);assert.equal(tex.image.data,tables.Inferno.bytes)
  assert.deepEqual(limits.value.toArray(),[301,303]);assert.equal(cells.value,grid)
  setScale(mat,'Inferno',[300,311]);assert.equal(tex.version,version)
  let released=false;tex.addEventListener('dispose',()=>{released=true});mat.dispose();assert.ok(released)
})

test('the six exterior faces follow winding and axis order',()=>{
  const g=planes(f),{position,normal}=g.attributes
  assert.equal(position.count,36)
  for(let i=0;i<position.count;i+=3){
    const n=new T.Vector3().fromBufferAttribute(normal,i),axis=Math.floor(i/12)
    assert.equal(n.getComponent(axis),i%12<6?-1:1)
    const tri=new T.Triangle().setFromAttributeAndIndices(position,i,i+1,i+2)
    assert.equal(tri.getNormal(new T.Vector3()).dot(n),1)
  }
  g.dispose()
})

test('temperature endpoints clamp without expanding the LUT; probes retain the selected source',()=>{
  const limits=[300,418]
  assert.deepEqual(scalePoint(422,limits),{y:0,outside:'超上限'})
  assert.deepEqual(scalePoint(299,limits),{y:100,outside:'低于下限'})
  assert.deepEqual(scalePoint(300,[300,300]),{y:50,outside:''})
  assert.deepEqual(scalePoint(359,limits),{y:50,outside:''})
  const p=Object.assign([0,0,0],{phase:1}),f={values:[[300],[301]],shape:[1,1]}
  assert.equal(reading(f,p),301);p.vertex={kelvin:301.25};assert.equal(reading(f,p),301.25)
})
test('pressure labels keep small drops in pascals',()=>{
  assert.deepEqual([24257.98,721.44,0.0001,0,null].map(pressure),['24.26 kPa','0.72 kPa','0.0001 Pa','0 Pa','—'])
})
test('overlapping axial ports use separate labels and avoid controls',()=>{
  const ports=[true,false].map(inlet=>({x:200,y:150,dx:0,dy:0,inlet,width:60,height:35}))
  const gizmo=[7,209,201,295],scale=[295,15,393,285]
  for(const reserved of [[gizmo],[gizmo,scale]]){
    const slots=leaders(ports,400,300,[[120,65],[280,235]],reserved)
    assert.ok(!overlap(slots[0].label,slots[1].label))
    for(const {k,e,label} of slots)for(const rect of reserved){
      assert.ok(Math.abs(Math.abs(k[0]-e[0])-14)<1e-12);assert.equal(k[1],e[1]);assert.ok(label[3]-label[1]>=35)
      assert.ok(!overlap(label,rect)&&!crosses([200,150],k,rect)&&!crosses(k,e,rect))
    }
  }
  assert.equal(flowSymbol(0,0,true),'⊙');assert.equal(flowSymbol(0,0,false),'⊗')
  assert.equal(flowSymbol(3,0,true,'⊙'),'⊙');assert.equal(flowSymbol(10,10.2,false,'→'),'→')
  assert.equal(flowSymbol(-10,0,false),'←');assert.equal(flowSymbol(0,-10,false),'↑')
  assert.equal(flowSymbol(0,10,false),'↓')
})

test('gizmo axes follow the camera and the front pole flips to its hidden antipode',()=>{
  const camera=new T.OrthographicCamera(),p=new T.Vector3()
  camera.up.set(0,0,1)
  function look(x,y,z){
    camera.position.set(x,y,z);camera.lookAt(0,0,0);camera.updateMatrixWorld()
  }
  look(1,-1,1)
  for(const [i,axis] of ['X','Y','Z'].entries()){
    projectAxis(camera,i,p)
    assert.ok(Math.abs(p.z-(i===1?-1:1)/Math.sqrt(3))<1e-12)
    assert.ok(Math.abs(Math.hypot(p.x,p.y)-31*Math.sqrt(2/3))<1e-12)
    assert.equal(axisTarget('+'+axis,p.z),'+'+axis)
    assert.equal(axisTarget('-'+axis,-p.z),'-'+axis)
  }
  assert.ok(p.y<0)
  for(const [i,axis] of ['X','Y','Z'].entries())for(const sign of [1,-1]){
    look(i===0?sign:0,i===1?sign:i===2?-1e-6:0,i===2?sign:0)
    projectAxis(camera,i,p)
    assert.ok(Math.hypot(p.x,p.y)<.001)
    const front=(sign>0?'+':'-')+axis,back=(sign>0?'-':'+')+axis
    assert.equal(axisTarget(front,sign*p.z),back)
    assert.equal(axisTarget(back,-sign*p.z),undefined)
  }
})

test('port outlines toggle in place without spare slice frames',()=>{
  const h=guides({domain_m:[1,1,1],ports:['inlet','outlet'].map((role,i)=>({side:'A',role,flow_direction:[1,0,0],
    physical_opening:{center_m:[i,.5,.5],ranges_m:{y:[0,1],z:[0,1]}}}))})
  const frame=h.lines.geometry,rgba=frame.attributes.color
  assert.ok(h.lines.isLineSegments);assert.equal(frame.attributes.position.count,24+2*8)
  assert.deepEqual(h.ports.map(p=>p.center.toArray()),[[0,.5,.5],[1,.5,.5]])
  h.update(false);assert.equal(h.lines.geometry,frame)
  assert.ok(rgba.getW(0)>0);assert.equal(rgba.getW(24),0)
  h.update(true);assert.ok(rgba.getW(24)>.97)
  let released=false;frame.addEventListener('dispose',()=>{released=true})
  h.dispose();assert.ok(released)
})

test('nonuniform cell centers, interior, outer clamps and singleton axes',()=>{
  const points=new Float32Array([.3125,.125,.875, .1875,.375,.625, -1,2,0, .75,.625,.375, .01,.25,.99])
  assert.deepEqual(trilinearSampleCellField(f.values[0],axes,points),new Float32Array([305,303.5,302,310,301.5]))
  const single=[axes[0],new Float64Array([0,1]),new Float64Array([0,1])]
  assert.deepEqual(trilinearSampleCellField(new Float64Array([1,2,4]),single,points),new Float32Array([2,1.5,1,4,1]))
})

test('recolor updates the live probe and preserves geometry, material and wire scalars',()=>{
  const positions=new Float32Array([0,0,.5,1,0,.5,0,1,.5]),scalars=trilinearSampleCellField(f.values[0],axes,positions)
  const data={positions,normals:new Float32Array(9),indices:new Uint32Array([0,1,2]),descriptor:{field:'Ta',domain_m:[1,1,1]},scalars}
  const obj=lattice(data,new T.Vector4(),f),{geometry,material}=obj,attr=geometry.getAttribute('kelvin'),array=attr.array
  const original=scalars.slice(),before=probe(obj,.25,.125).vertex.kelvin
  assert.notEqual(array.buffer,scalars.buffer)
  updateLatticeScalars(obj,data,{...f,values:[f.values[0],f.values[0].map(v=>v+10)]},1)
  assert.equal(probe(obj,.25,.125).vertex.kelvin,before+10)
  assert.deepEqual(scalars,original);assert.equal(data.descriptor.field,'Ta')
  updateLatticeScalars(obj,data,f,0)
  assert.equal(obj.geometry,geometry);assert.equal(obj.material,material)
  assert.equal(geometry.getAttribute('kelvin'),attr);assert.equal(attr.array,array);assert.equal(attr.version,2)
  assert.deepEqual(array,original);assert.equal(probe(obj,.25,.125).vertex.kelvin,before)
  geometry.dispose();material.dispose()
})

test('shell picks half-open nonuniform cells, including the maximum corner',()=>{
  const material=gridMaterial(f,0),obj=new T.Mesh(planes(f),material)
  assert.deepEqual(probe(obj,.125,.25).slice(),[1,1,1])
  assert.deepEqual(probe(obj,.124,.24).slice(),[0,0,1])
  assert.deepEqual(probe(obj,1,1).slice(),[2,1,1])
  assert.equal(material.uniforms.cells.value.image.data[10+11],311)
  let released=false
  material.uniforms.cells.value.addEventListener('dispose',()=>{released=true})
  obj.geometry.dispose();material.dispose();assert.ok(released)
})

test('CSS picks select the same 2D and 3D cells at 150% and 200% scale',()=>{
  const obj=new T.Mesh(planes(f),gridMaterial(f,0))
  const camera=new T.OrthographicCamera(0,1,1,0,.1,5);camera.position.z=2;camera.updateMatrixWorld()
  for(const scale of [1.5,2]){
    const [x,y]=relative({clientX:360/scale,clientY:780/scale},{left:60/scale,top:80/scale,width:1200/scale,height:800/scale})
    assert.deepEqual([cell(axes[0],x),cell(axes[1],y)],[1,0])
    const ray=new T.Raycaster();ray.setFromCamera(new T.Vector2(2*x-1,2*y-1),camera)
    assert.deepEqual(pick(ray.intersectObject(obj)[0],f,'Ta').slice(),[1,0,1])
  }
  obj.geometry.dispose();obj.material.dispose()
})

test('clipping skips the near face, picks the nearest retained back face and rejects an empty ray',()=>{
  const positions=new Float32Array([0,0,.8,1,0,.8,0,1,.8, 0,0,.3,0,1,.3,1,0,.3, 0,0,.1,1,0,.1,0,1,.1])
  const obj=lattice({positions,normals:new Float32Array(27),indices:new Uint32Array([0,1,2,3,4,5,6,7,8]),
    descriptor:{domain_m:[1,1,1]},scalars:new Float32Array([320,320,320,310,310,310,300,300,300])},new T.Vector4(),f)
  obj.position.set(-.5,-.5,-.5);obj.updateMatrixWorld()
  const hits=new T.Raycaster(new T.Vector3(-.25,-.375,2),new T.Vector3(0,0,-1)).intersectObject(obj)
  assert.equal(hits.length,3)
  const plane=obj.material.uniforms.uClip.value
  assert.equal(obj.material.side,T.DoubleSide);assert.equal(visibleHit(hits),hits[0])
  setClip(plane,2,.3);assert.equal(plane.w,Math.fround(.3))
  assert.equal(visibleHit(hits),hits[1]);assert.ok(hits[1].face.normal.z<0)
  const p=pick(hits[1],f,'Ta');assert.equal(p.vertex.kelvin,310);assert.deepEqual(p.slice(),[1,0,0])
  setClip(plane,2,.05);assert.equal(visibleHit(hits),undefined)
  setClip(plane,1,.126);assert.equal(visibleHit(hits),undefined)
  setClip(plane,1,.125);assert.equal(visibleHit(hits),hits[0])
  setClip(plane,0,.24);assert.equal(visibleHit(hits),undefined)
  setClip(plane,-1,0);assert.equal(visibleHit(hits),hits[0])
  assert.deepEqual(obj.material.uniforms.domain.value.toArray(),[1,1,1])
  for(const term of ['gl_FrontFacing','discard','smoothstep','reflect','temperature(value)'])assert.ok(obj.material.fragmentShader.includes(term))
  obj.geometry.dispose();obj.material.dispose()
})

test('contact shadow faces up below the domain and consumes no texture or depth writes',()=>{
  const clip=new T.Vector4(),shadow=contactShadow([2,3,4],clip),{geometry,material}=shadow
  assert.deepEqual(shadow.position.toArray(),[1,1.5,-.48]);assert.equal(geometry.index.count,6)
  assert.equal(geometry.attributes.normal.getZ(0),1);assert.equal(material.side,T.FrontSide)
  assert.equal(material.transparent,true);assert.equal(material.depthWrite,false)
  assert.equal(material.uniforms.uClip.value,clip);assert.doesNotMatch(material.fragmentShader,/sampler/)
  assert.ok(Object.values(material.uniforms).every(u=>!u.value.isTexture))
  geometry.dispose();material.dispose()
})

test('indexed lattice probes interpolate vertex kelvin, not cell or palette values',()=>{
  const obj=lattice({positions:new Float32Array([0,0,.5,1,0,.5,0,1,.5]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),
    descriptor:{domain_m:[1,1,1]},indices:new Uint32Array([0,1,2]),scalars:new Float32Array([300,304,308])},new T.Vector4(),f)
  const p=probe(obj,.25,.125)
  assert.deepEqual(p.world,[.25,.125,.5]);assert.deepEqual(p.slice(),[1,0,0])
  assert.deepEqual(p.vertex,{field:'Ta',kelvin:302,indices:[0,1,2],weights:[.625,.25,.125]});assert.equal(f.values[0][4],304)
  obj.geometry.dispose();obj.material.dispose()
})
