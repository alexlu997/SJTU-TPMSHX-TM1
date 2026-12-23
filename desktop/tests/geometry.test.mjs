// Run without a WebView or Worker.
import {fileURLToPath} from 'node:url'
import {after, test} from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {createServer} from 'vite'

const root=fileURLToPath(new URL('../',import.meta.url))
const server=await createServer({root,configFile:false,server:{middlewareMode:true,watch:null,hmr:false},optimizeDeps:{noDiscovery:true}})
after(()=>server.close())
const {gridMaterial,lattice,pick,planes,updateLatticeScalars}=await server.ssrLoadModule('/frontend/geometry.ts')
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

test('nonuniform cell centers, interior, outer clamps and singleton axes',()=>{
  const points=new Float32Array([.3125,.125,.875, .1875,.375,.625, -1,2,0, .75,.625,.375, .01,.25,.99])
  assert.deepEqual(trilinearSampleCellField(f.values[0],axes,points),new Float32Array([305,303.5,302,310,301.5]))
  const single=[axes[0],new Float64Array([0,1]),new Float64Array([0,1])]
  assert.deepEqual(trilinearSampleCellField(new Float64Array([1,2,4]),single,points),new Float32Array([2,1.5,1,4,1]))
})

test('recolor updates the live probe and preserves geometry, material and wire scalars',()=>{
  const positions=new Float32Array([0,0,.5,1,0,.5,0,1,.5]),scalars=trilinearSampleCellField(f.values[0],axes,positions)
  const data={positions,normals:new Float32Array(9),indices:new Uint32Array([0,1,2]),descriptor:{field:'Ta'},scalars}
  const obj=lattice(data,f),{geometry,material}=obj,attr=geometry.getAttribute('kelvin'),array=attr.array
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

test('CSS picks select the same 2D and 3D cells at 150% and 200% scale',async()=>{
  const {relative}=await server.ssrLoadModule('/frontend/dpi.ts')
  const {cell}=await server.ssrLoadModule('/frontend/data.ts')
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

test('moving the XY slice updates its physical depth and cell index',()=>{
  for(const [k,z] of [[0,.375],[1,.875]]){
    const obj=new T.Mesh(planes(f,[2,1,k]),gridMaterial(f,0))
    const p=probe(obj,.25,.125)
    assert.deepEqual(p.world,[.25,.125,z]);assert.deepEqual(p.slice(),[1,0,k]);assert.equal(p.vertex,undefined)
    obj.geometry.dispose();obj.material.dispose()
  }
})

test('indexed lattice probes interpolate vertex kelvin, not cell or palette values',()=>{
  const obj=lattice({positions:new Float32Array([0,0,.5,1,0,.5,0,1,.5]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),
    indices:new Uint32Array([0,1,2]),scalars:new Float32Array([300,304,308])},f)
  const p=probe(obj,.25,.125)
  assert.deepEqual(p.world,[.25,.125,.5]);assert.deepEqual(p.slice(),[1,0,0])
  assert.deepEqual(p.vertex,{field:'Ta',kelvin:302,indices:[0,1,2],weights:[.625,.25,.125]});assert.equal(f.values[0][4],304)
  obj.geometry.dispose();obj.material.dispose()
})
