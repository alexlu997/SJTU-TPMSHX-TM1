import {invoke} from '@tauri-apps/api/core'
import {call,fieldTimings as marks} from './bridge'
import {phases,type Field} from './data'
import {transfers} from './mesh'
import {fieldCodes} from './recolor'

const q=(s:string)=>document.querySelector<HTMLElement>(s)
const now=()=>performance.now()
const frame=()=>new Promise<number>(resolve=>requestAnimationFrame(resolve))
const sample=()=>call<{spans:{name:string;ms:number}[];sinceMainMs:number}>('bench_sample')
const scene=(mode:number,field?:string)=>q(`.scene[data-mode="${mode}"][data-ready=true]${field?`[data-field="${field}"]`:''}`)
let interrupted=false
function visible(){
  if(interrupted||document.visibilityState!=='visible'||!document.hasFocus())throw Error('性能测试窗口失去焦点或不可见')
}
async function wait(check:()=>unknown,label:string){
  const start=now()
  while(!check()){
    const error=q('[role=alert]')||q('.scene-status:not([role])')
    if(error&&!error.textContent?.includes('正在提取'))throw Error(error.textContent||label)
    if(now()-start>90000)throw Error(label+'超时')
    await frame()
  }
}
function click(text:string,scope=''){
  const b=[...document.querySelectorAll<HTMLButtonElement>(`${scope} button`)].find(b=>b.textContent===text&&!b.disabled)
  if(!b)throw Error('找不到按钮：'+text)
  b.click()
}
async function setting(group:string,value:string){
  const button=q('.palette > button')!
  button.click();await wait(()=>q('.palette [role=dialog]'),'显示设置')
  click(value,`[aria-label="${group}"]`)
  button.click();await wait(()=>!q('.palette [role=dialog]'),'关闭设置')
}
async function latency(action:()=>void,ready:()=>unknown){
  const start=now();action();await wait(ready,'交互');await frame();visible();return now()-start
}
function viewport(){
  const canvas=q('.surface canvas') as HTMLCanvasElement,gl=canvas.getContext('webgl2')!
  const ext=gl.getExtension('WEBGL_debug_renderer_info')
  return {renderer:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),dpr:devicePixelRatio,
    css:[canvas.clientWidth,canvas.clientHeight],buffer:[gl.drawingBufferWidth,gl.drawingBufferHeight],window:[innerWidth,innerHeight]}
}
async function rotate(){
  visible()
  click('等轴')
  const turn=window.tm1Rotate!
  let drawTriangles=0
  for(let i=0;i<15;i++){await frame();drawTriangles=turn()}
  const size=viewport(),intervals:number[]=[]
  let prev=await frame(),start=prev
  do{
    if(turn()!==drawTriangles)throw Error('旋转时三角面数发生变化')
    const next=await frame();intervals.push(next-prev);prev=next
  }while(prev-start<2500)
  visible()
  if(turn!==window.tm1Rotate||JSON.stringify(size)!==JSON.stringify(viewport()))throw Error('测试期间视口发生变化：'+JSON.stringify([size,viewport()]))
  const sorted=intervals.slice().sort((a,b)=>a-b),percentile=(p:number)=>sorted[Math.ceil(p*sorted.length)-1]
  return {viewport:size,drawTriangles,triangles:Number(q('[data-triangles]')?.dataset.triangles)||null,intervals,medianMs:percentile(.5),p95Ms:percentile(.95),rafFps:intervals.length*1000/(prev-start)}
}
async function lattice(field:string){
  const count=transfers.consumed
  const ms=await latency(()=>click('晶格'),()=>scene(1,field)&&transfers.consumed>count)
  return {ms,triangles:Number(q('[data-triangles]')?.dataset.triangles)}
}
async function recolor(detail:string){
  const before={...transfers},intervals:number[]=[]
  // Start and finish on Ta, with a separate cold switch to Ts.
  for(let i=0;i<21;i++){
    const index=2-i%3,code=fieldCodes[index]
    intervals.push(await latency(()=>click(phases[index],'.tools'),()=>scene(1,code)&&transfers.displayField===code))
  }
  // Include any delayed mesh request in the counters, not in the timings.
  await new Promise(resolve=>setTimeout(resolve,200))
  const firstMs=intervals.shift()!,sorted=intervals.slice().sort((a,b)=>a-b)
  return {detail,firstMs,intervals,medianMs:(sorted[9]+sorted[10])/2,p95Ms:sorted[18],maxMs:sorted[19],
    described:transfers.described-before.described,opened:transfers.opened-before.opened,consumed:transfers.consumed-before.consumed,
    rebuilds:transfers.geometryRebuilds-before.geometryRebuilds,recolors:transfers.recolorCount-before.recolorCount}
}
async function soak(){
  const rows=[]
  for(let i=0;i<30;i++){
    const code=i%2?'Ts':'Ta',phase=i%2?'A':'B'
    click(i%2?'固体':'流体 A','.tools')
    await wait(()=>scene(0,code),'场切换')
    await lattice(code)
    await setting('晶格相',i%2?'流体 A':'流体 B')
    await wait(()=>scene(1,code)?.dataset.phase===phase&&!transfers.pending,'晶格相')
    click('剖切');await wait(()=>scene(2,code)&&q('.clip-controls'),'剖切')
    click('二维');await wait(()=>q('.plot canvas'),'卸载');await frame()
    const memory=window.tm1GPU!()
    rows.push({round:i+1,memory,...await sample()})
    if(memory.geometries||memory.textures||transfers.pending||transfers.errors||transfers.opened!==transfers.consumed+transfers.discarded)throw Error('切换后仍有资源未释放')
    click('三维');await wait(()=>scene(0,code),'三维');visible()
  }
  return rows
}
export async function run(replay:()=>Promise<Field>){
  const report:Record<string,unknown>={passed:false,userAgent:navigator.userAgent}
  try{
    await wait(()=>q('.plan svg')&&document.hasFocus(),'连接或窗口焦点')
    window.addEventListener('blur',()=>{interrupted=true})
    document.addEventListener('visibilitychange',()=>{interrupted=true})
    report.startup=await sample()
    const monitor=await invoke<{mode:string}>('bench_monitor');report.monitor=monitor
    if(monitor.mode!=='startup'){
      if(monitor.mode==='job'){
        const f=await replay();report.job={id:f.job_id,result:f.result_id,shape:f.shape,converged:f.converged,inletsK:f.inletsK,metrics:f.metrics}
      }else{
        q('.project>button')!.click();await wait(()=>q('.menu button'),'预设')
        document.querySelectorAll<HTMLButtonElement>('.menu button')[3].click()
        await wait(()=>q('footer')?.textContent?.includes('92 × 14 × 10')&&q('.plan svg'),'上海三维')
        if(monitor.mode==='diamond'){
          click('Diamond');await frame();await wait(()=>q('.plan svg')&&q('header .primary:not(:disabled)'),'Diamond')
        }
        click('开始计算')
      }
      await wait(()=>marks.submitted&&scene(0,'Ts'),'首帧');await frame();const nextFrame=now()
      const rust=await sample(),sum=(names:string[])=>rust.spans.filter(s=>names.includes(s.name)).reduce((a,b)=>a+b.ms,0)
      report.field={...marks,rust,describeMs:marks.described-marks.start,bytesMs:marks.received-marks.described,
        bytesIpcResidualMs:marks.received-marks.described-sum(['read','validate','releaseRpc']),unpackMs:marks.unpacked-marks.received,
        renderSubmitMs:marks.submitted-marks.unpacked,throughSubmitMs:marks.submitted-marks.start,throughRafMs:nextFrame-marks.start}
      report.label=q('.field-head')?.textContent
      report.shell=await rotate()
      q('.gizmo [data-view="+Z"]')!.click();await frame()
      const canvas=q('.surface canvas')!,rect=canvas.getBoundingClientRect()
      report.probeMs=await latency(()=>canvas.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:rect.left+.47*rect.width,clientY:rect.top+.53*rect.height})),()=>q('.readings button'))
      report.cachedFieldMs=await latency(()=>click('流体 A','.tools'),()=>scene(0,'Ta'))
      report.mesh=await lattice('Ta')
      report.meshSpans=await sample()
      const baseline={...transfers}
      click('剖切');await wait(()=>scene(2,'Ta')&&q('.clip-controls'),'剖切')
      const cut=q('.clip-controls')!.getBoundingClientRect(),frameBox=q('.scene-frame')!.getBoundingClientRect()
      if(Math.abs(cut.left+cut.right-frameBox.left-frameBox.right)>1||
        Math.abs(frameBox.bottom-cut.bottom-(frameBox.width<920?46:10))>1)throw Error('剖切控制条未底部居中')
      const slider=q('.clip-controls input') as HTMLInputElement,label=q('.clip-controls output')!,before=label.textContent
      report.clipMs=await latency(()=>{
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value')!.set!.call(slider,'.75')
        slider.dispatchEvent(new Event('input',{bubbles:true}))
      },()=>label.textContent!==before)
      click('晶格');await wait(()=>scene(1,'Ta'),'恢复晶格')
      for(const k of ['described','opened','consumed','geometryRebuilds','recolorCount'] as const)
        if(transfers[k]!==baseline[k])throw Error('剖切改变晶格：'+k)
      const switches:unknown[]=[];report.recolor=switches
      const rotations:unknown[]=[];report.latticeRotation=rotations
      for(const detail of ['低','中','高']){
        if(detail!=='低'){
          const count=transfers.consumed
          await setting('精细度',detail);await wait(()=>scene(1,'Ta')&&transfers.consumed>count,'精细度')
        }
        if(monitor.mode==='scene'||monitor.mode==='diamond'){
          const row=await recolor(detail);switches.push(row)
          if(row.p95Ms>=300||row.described||row.opened||row.consumed||row.rebuilds||row.recolors!==21||transfers.pending||transfers.errors)
            throw Error(detail+'精细度重着色未通过')
        }
        rotations.push({detail,...await rotate(),...await sample()})
      }
      if(monitor.mode==='scene'){
        const count=transfers.consumed
        await setting('精细度','低');await wait(()=>scene(1,'Ta')&&transfers.consumed>count,'低精度')
        click('外表面');await wait(()=>scene(0,'Ta'),'外表面')
        click('固体','.tools');await wait(()=>scene(0,'Ts'),'固体');report.baseline=await sample()
        report.soak=await soak();report.transfers={...transfers}
      }
    }
    visible();report.passed=true
  }catch(error){report.error=String(error)}
  await invoke('record_bench',{report})
}
