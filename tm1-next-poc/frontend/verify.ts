import {invoke} from '@tauri-apps/api/core'
import {bilinear,cell,idx,presets,weights,type Field,type Report} from './data'
const q=(s:string)=>document.querySelector(s)
const text=(s:string)=>q(s)?.textContent||''
function assert(ok:unknown,what:string){if(!ok)throw new Error(what)}
function click(s:string){const b=[...document.querySelectorAll('button')].find(b=>b.textContent===s&&!b.disabled);if(!b)throw Error('button: '+s);b.click()}
async function wait(check:()=>unknown,label:string){
  const t=performance.now()
  while(!check()){
    if(q('[role=alert]'))throw Error(text('[role=alert]'))
    if(performance.now()-t>90000)throw Error(label+': '+text('.status')+' '+text('.plan'))
    await new Promise(r=>setTimeout(r,50))
  }
}
function edit(input:HTMLInputElement,v:string){
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value')!.set!.call(input,v)
  input.dispatchEvent(new Event('input',{bubbles:true}))
}
export async function verify(){
  const cases:unknown[]=[],report:Record<string,unknown>={passed:false,cases}
  try{
    await wait(()=>q('.plan svg'),'connect');report.readyMs=performance.now()
    const nx=q('.counts input') as HTMLInputElement
    edit(nx,'86');await wait(()=>text('footer').includes('86 × 24'),'manual edit')
    click('推荐网格');await wait(()=>q('.recommend'),'suggestion');assert(nx.value==='86','manual count changed')
    click('TPMS 晶格');await wait(()=>text('.plan').includes('M0.3'),'placeholder')
    click('端口布局');await wait(()=>q('.plan svg'),'layout')
    const shapes=[[20,40],[8,6,4],[84,24],[92,14,10]]
    for(let i=0;i<4;i++){
      const label=presets[i],shape=shapes[i],dim3=shape.length===3
      ;(q('.project>button') as HTMLElement).click();await wait(()=>q('.menu button'),'presets');(document.querySelectorAll('.menu button')[i] as HTMLElement).click()
      await wait(()=>text('.project').includes(label)&&text('footer').includes(shape.join(' × '))&&q('.plan svg'),label+' preview')
      assert(document.querySelectorAll('[data-face]').length===4,'ports')
      if(i>=2){
        const range=JSON.parse(q('[data-face=y_max]')!.getAttribute('data-range')!).x
        assert(Math.abs(range[0]-.133)<1e-12&&Math.abs(range[1]-.175)<1e-12,'physical B inlet')
        if(dim3)assert(text('.diagnostics').includes('y 方向仅 14 格')&&text('.diagnostics').includes('未对齐'),'stream warning')
      }
      click('求解网格');await wait(()=>q('.plan path[stroke="#526765"]')?.getAttribute('d'),'grid lines')
      const diagnostics=text('.diagnostics')
      click('开始计算')
      if(dim3){
        await wait(()=>q('.surface canvas')||text('.surface').includes('WebGL'),label+' WebGL')
        assert((q('.surface canvas') as HTMLCanvasElement)?.getContext('webgl2'),'WebGL2 unavailable')
        click('切片')
      }
      await wait(()=>q('.plot canvas')?.getAttribute('height'),label+' field')
      const canvas=q('.plot canvas') as HTMLCanvasElement,box=canvas.getBoundingClientRect()
      assert(Math.abs(box.width/box.height-(i===1?2:182/42))<.01,'aspect ratio')
      assert(document.querySelectorAll('.plot').length===3,'phase count')
      assert(text('aside').includes(shape.join(' × '))&&text('footer').includes(dim3?'W':'W/m'),'grid and units')
      const pixel=()=>canvas.getContext('2d')!.getImageData(0,0,canvas.width,canvas.height).data
      const original=pixel();assert(original.some((v,j)=>j%4===3&&v!==0),'blank field')
      canvas.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:box.x+box.width*.47,clientY:box.y+box.height*.52}))
      await wait(()=>text('aside').includes('固体 原值'),'cell probe');click('连续插值')
      await wait(()=>text('aside').includes('插值显示')&&pixel().some((v,j)=>v!==original[j]),'continuous mode')
      const wire=(window as unknown as {tm1Check:Report&{sha256:string}}).tm1Check
      assert(wire.descriptor.cell_shape.join()===shape.join(),'wire shape')
      cases.push({label,wire,diagnostics,summary:text('footer'),status:text('.status'),probe:text('.scroll section:nth-child(2)'),width:box.width,height:box.height})
      click('算例');await wait(()=>q('.plan svg'),'setup')
    }
    const t=performance.now(),raw=await invoke<ArrayBuffer>('probe_transport'),dt=performance.now()-t
    const values=new Float64Array(raw)
    assert(values.length===3000000&&values.every((v,i)=>v===i),'f64 transport')
    report.transport={bytes:raw.byteLength,ms:dt,source:'synthetic ascending f64'}
    const axis=new Float64Array([0,.01,.1,.3]);assert(cell(axis,.01)===1&&cell(axis,.099)===1&&cell(axis,.3)===2,'edges')
    assert(idx({shape:[8,6,4]} as Field,[2,3,1])===61,'C order')
    const f={shape:[3,3],values:[new Float64Array([0,1,2,10,11,12,20,21,22])]} as Field
    assert(Math.abs(bilinear(f,0,0,weights(axis,.03),weights(axis,.1275))-6.5)<1e-12,'nonuniform interpolation')
    assert(bilinear(f,0,0,weights(axis,0),weights(axis,.3))===2,'clamped edges')
    report.passed=true
  }catch(e){report.error=String(e)}
  await invoke('record_check',{report})
}
