import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {benchmark,call as invoke,fieldTimings,open} from './bridge'
import {Box,Check,ChevronDown,CircleAlert,Cpu,FolderOpen,Info,Layers,PanelRight,Pause,Play,RotateCcw,Sparkles,Square,X} from 'lucide-react'
import {center,defaults,idx,interpolated,phases,presets,unpack,type Field,type Input,type Job,type Probe,type Session,type Report} from './data'
import {Fields} from './Fields'
import {Plan,type Preview} from './Plan'
import './theme.css'

const readouts=[['Q','换热量 Q'],['dP_A','A 侧压降'],['dP_B','B 侧压降'],['T_out_A','A 侧出口温度'],['T_out_B','B 侧出口温度']]
const inputs=[['cell','胞元尺寸','mm'],['wall','壁厚','mm'],['ta','A 侧入口温度','K'],['ua','A 侧入口速度','m/s'],['tb','B 侧入口温度','K'],['ub','B 侧入口速度','m/s']]
const num=(x:number,d=2)=>x.toFixed(d)
function Row({name,value,cls=''}:{name:string;value:React.ReactNode;cls?:string}){return <div className="row"><span>{name}</span><strong className={cls}>{value}</strong></div>}
function RunInfo({f,job,probe}:{f:Field;job:Job;probe:Probe|null}){
  const r=f.requirements,energy=f.metrics.energy_imbalance_rel.value,ok=f.status==='eligible'
  return <><section><h3>求解状态</h3><Row name="收敛状态" value={f.converged?'已收敛':'未收敛'} cls={f.converged?'green':'warn'}/>
    <Row name="实际网格" value={f.shape.join(' × ')}/><Row name="单元数" value={f.shape.reduce((a,b)=>a*b,1).toLocaleString()}/></section>
    <section data-probe={probe?.world&&'__TM1_SELF_CHECK__' in window?JSON.stringify({world:probe.world,index:probe.slice(),vertex:probe.vertex}):undefined}><h3>定点读数</h3>{probe?<><Row name="光标 / mm" value={(probe.world??probe.cursor!).map(v=>num(1000*v,4)).join('，')}/>
      <Row name="单元索引（从 0 起）" value={probe.slice(0,f.shape.length).join('，')}/>
      {probe.vertex&&<Row name={`${probe.vertex.field} 顶点插值`} value={num(probe.vertex.kelvin,6)+' K'} cls="green"/>}
      <Row name="中心 / mm" value={f.axes.map((a,i)=>num(center(a,probe[i]),4)).join('，')}/>
      {phases.map((s,i)=><div key={i}><Row name={s+' 原值'} value={String(f.values[i][idx(f,probe)])+' K'}/>{probe.smooth&&<Row cls="green" name="插值显示" value={num(interpolated(f,i,probe),6)+' K'}/>}</div>)}</>:<p>点击场图或切片，读取原始单元温度。</p>}</section>
    <section><h3>结果核查</h3><Row name="能量不平衡率" value={energy==null?'—':num(energy*100,4)+' %'}/>
      <Row name="物理检查" cls={r.physical?'green':'warn'} value={r.physical?'通过':'未通过'}/>
      <Row name="适用范围" cls={r.applicability?'green':'warn'} value={r.applicability?'通过':'未通过'}/>
      <Row name="设计资格" cls={ok?'green':'warn'} value={ok?'通过计算门槛':f.status==='rejected'?'未通过':'未核实'}/>
      {job.warnings.length>0&&<details><summary>计算原始诊断（{job.warnings.length}）</summary>{job.warnings.map((v,i)=><p key={i}>{v.message}</p>)}</details>}
    </section><div className="grow"/><div className="notice"><Info/>{!ok?'未通过设计资格，不作为设计推荐。':job.warnings.length?'请核查网格与计算诊断。通过计算门槛不代表实验验证。':'结果仅代表当前计算条件。'}</div></>
}
type Form=Record<string,string>
function request(preset:number,{tpms,...form}:Form):Input{
  if(tpms!=='Gyroid'&&tpms!=='Diamond')throw Error('未知晶格拓扑')
  const values=Object.fromEntries(Object.entries(form).map(([k,v])=>[k,Number(v)]))
  if(['nx','ny','nz'].some(k=>!Number.isSafeInteger(values[k])||values[k]<1)||preset%2===1&&values.nz<2)throw Error('网格数量须为正整数，三维 Nz 至少为 2。')
  if(Object.values(values).some(v=>!Number.isFinite(v)||v<=0))throw Error('请输入有效的正数。')
  return {preset,tpms,...values}
}
async function readFields(id:string,tpms:Input['tpms'],grid:Preview){
  if(benchmark)fieldTimings.start=performance.now()
  const report=await invoke<Report>('describe',{id}),d=report.descriptor
  if(benchmark)fieldTimings.described=performance.now()
  if(d.job_id!==id){await invoke('fields',{id:d.resource_id,discard:true});throw Error('结果已失效')}
  const raw=await invoke<ArrayBuffer>('fields',{id:d.resource_id,discard:false})
  if(benchmark){fieldTimings.received=performance.now();fieldTimings.bytes=raw.byteLength}
  const f=unpack(raw,report,tpms,grid)
  if(benchmark)fieldTimings.unpacked=performance.now()
  if('__TM1_SELF_CHECK__' in window){
    const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',raw))
    Object.assign(window,{tm1Field:f,tm1Check:{...report,sha256:Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('')}})
  }
  return f
}
function App(){
  const [session,setSession]=useState<Session>(),[preset,setPreset]=useState(2),[form,setForm]=useState<Form>({})
  const [panel,setPanel]=useState('检查器'),[project,setProject]=useState(false),[page,setPage]=useState('算例设置')
  const [busy,setBusy]=useState(false),[msg,setMsg]=useState('正在连接计算服务…'),[err,setErr]=useState(''),[job,setJob]=useState<Job>()
  const [field,setField]=useState<Field>(),[probe,setProbe]=useState<Probe|null>(null)
  const [snapshot,setSnapshot]=useState<{grid:Preview;input:Input}>(),[gridError,setGridError]=useState(''),[suggested,setSuggested]=useState<Form>()
  const grid=snapshot?.grid
  const revision=useRef(0),requestId=useRef(0),epoch=useRef(0),connecting=useRef(false)
  const [offline,setOffline]=useState('')
  const result=page==='计算结果'&&field&&job,c=session?.cases[preset],locked=busy||job?.state==='paused'
  function change(next:Form){
    revision.current++;requestId.current++;setSnapshot(undefined);setGridError('');setSuggested(undefined);setForm(next)
    setField(undefined);setJob(undefined);setProbe(null);setErr('');setMsg('参数已更改')
  }
  function reset(s:Session,i:number){
    setPreset(i);change(Object.fromEntries(Object.entries(defaults(s.cases[i])).map(([k,v])=>[k,String(v)])))
    setPage('算例设置');setPanel('检查器');setProject(false);setMsg('就绪')
  }
  async function connect(){
    if(connecting.current)return
    connecting.current=true;setMsg('正在连接计算服务…');setErr('')
    try{
      const s=await open();setSession(s);setOffline('')
      if(!form.tpms)reset(s,2)
      else setMsg('已重新连接，保留当前输入')
    }catch(e){setMsg('未连接');setOffline(String(e))}
    finally{connecting.current=false}
  }
  useEffect(()=>{
    const lost=(e:Event)=>{
      epoch.current++;revision.current++;requestId.current++;setSession(undefined);setBusy(false)
      setJob(undefined);setSnapshot(undefined);setSuggested(undefined);setGridError('');setField(undefined);setProbe(null)
      setPage('算例设置');setProject(false);setMsg('未连接');setOffline((e as CustomEvent<string>).detail)
    }
    const escape=(e:KeyboardEvent)=>{if(e.key==='Escape')setProject(false)}
    window.addEventListener('tm1-offline',lost);window.addEventListener('keydown',escape);void connect()
    if(benchmark)void import('./benchmark').then(m=>m.run(async()=>{
      const r=await invoke<{job:Job;topology:Input['tpms'];grid:Preview}>('bench_replay')
      const field=await readFields(r.job.id,r.topology,r.grid)
      setJob(r.job);setField(field);setPage('计算结果');return field
    }))
    return ()=>{window.removeEventListener('keydown',escape);window.removeEventListener('tm1-offline',lost)}
  },[])
  useEffect(()=>{
    if(!c)return
    const id=++requestId.current
    const {ta,tb,ua,ub}=defaults(c)
    const timer=setTimeout(async()=>{
      try{
        const input=request(preset,{...form,ta:String(ta),tb:String(tb),ua:String(ua),ub:String(ub)})
        const p=await invoke<Preview>('preview',{input,suggest:false})
        if(p.format!=='tm1.grid-preview/0')throw Error('网格预览协议不匹配')
        if(id===requestId.current)setSnapshot({grid:p,input})
      }catch(e){if(id===requestId.current)setGridError(String(e))}
    },180)
    return ()=>{clearTimeout(timer);requestId.current++}
  },[c,preset,form])
  async function suggest(){
    const rev=revision.current
    try{
      const base=Object.fromEntries(Object.entries(defaults(c!)).map(([k,v])=>[k,String(v)]))
      const s=await invoke<Record<string,number>>('preview',{input:request(preset,{...base,tpms:form.tpms,cell:form.cell,wall:form.wall}),suggest:true})
      if(rev===revision.current)setSuggested({nx:String(s.Nx),ny:String(s.Ny),nz:String(s.Nz)})
    }catch(e){if(rev===revision.current)setErr(String(e))}
  }
  async function run(resume=false){
    if(!snapshot?.grid.axes)return
    const current=epoch.current
    setBusy(true);setErr('');setProject(false);setMsg(resume?'正在恢复…':'正在预检…');setField(undefined);setProbe(null);setPage('算例设置');if(!resume)setJob(undefined)
    try{
      let s=resume?await invoke<Job>('job',{action:'resume'}):await invoke<Job>('simulate',{input:request(preset,form)})
      while(['submitted','running'].includes(s.state)){
        setJob(s);setMsg(s.state==='submitted'?'正在启动…':`计算中${s.progress==null?'':' · '+s.progress+'%'}`)
        await new Promise(resolve=>setTimeout(resolve,180));if(current!==epoch.current)return
        s=await invoke<Job>('job',{action:'status'})
      }
      setJob(s)
      if(s.state==='completed'){
        setMsg('正在读取结果…');const f=await readFields(s.id,snapshot.input.tpms,snapshot.grid)
        if(current!==epoch.current)return
        setField(f);setPage('计算结果');setMsg('计算完成')
      }else if(s.state==='paused'){
        setMsg('已暂停')
        if(s.resumeFailed)setErr('恢复未完成，已保留原检查点。请核查后重试。')
      }
      else if(s.state==='cancelled')setMsg('已取消')
      else throw Error('计算未完成，请检查输入与求解记录。')
    }catch(e){if(current===epoch.current){setErr(String(e));setMsg(resume?'恢复未完成，请核查':'请核查')}}finally{if(current===epoch.current)setBusy(false)}
  }
  const running=busy&&job&&['submitted','running'].includes(job.state)
  const switchPanel=(s:string)=>{setPanel(panel===s?'':s);setProject(false)}
  const report=(action:string)=>invoke('job',{action}).catch(e=>setErr(String(e)))
  return <div className="app" onClick={()=>setProject(false)}>
    <header><div className="brand">TM</div><h1>{page}</h1><i/>
      <div className="project" onClick={e=>e.stopPropagation()}><button disabled={!session||locked} onClick={()=>setProject(!project)} aria-expanded={project}><FolderOpen/><strong>{presets[preset]}</strong>{preset>1?'空气–水':'空气–空气'}<ChevronDown/></button>
      {project&&<div className="menu"><small>本地预设 · 切换将重置输入</small>{session!.cases.map((a,i)=><button key={i} onClick={()=>reset(session!,i)}><Box/>{presets[i]}　{Object.values(a.solver).slice(0,i%2+2).join(' × ')}{i===preset&&<Check/>}</button>)}</div>}</div>
      <div className="grow"/>
      <div role="status" className="status">{result?<><span className={field.converged?'green':'warn'}>{field.converged?'已收敛':'未收敛'}</span><span className={field.status==='eligible'&&!job.warnings.length?'green':'warn'}>{field.status!=='eligible'?'设计资格未通过':job.warnings.length?'计算有警告':'通过计算门槛'}</span></>:msg}</div>
      {result?<button className="primary" onClick={()=>invoke('show_files').catch(e=>setErr(String(e)))}><FolderOpen/>结果目录</button>:running?<><button onClick={()=>report('pause')}><Pause/>暂停</button><button className="primary" onClick={()=>report('cancel')}><Square/>取消</button></>:<button className="primary" disabled={!grid?.axes||busy} onClick={()=>run(job?.state==='paused')}><Play/>{job?.state==='paused'?'恢复计算':'开始计算'}</button>}
      <i/>{['检查器','助手'].map((name,i)=><button key={name} aria-pressed={panel===name} onClick={()=>switchPanel(name)}>{i?<Sparkles/>:<PanelRight/>}{name}</button>)}
    </header>
    <main><nav><button aria-pressed={!result} onClick={()=>{setPage('算例设置');setPanel('检查器')}}><Box/>算例</button><button disabled={!field} aria-pressed={!!result} onClick={()=>setPage('计算结果')}><Layers/>结果</button><div className="grow"/><Cpu/><small>本机</small></nav>
      <article>{(offline||err)&&<div className="error" role="alert"><CircleAlert/><span>{offline||err}</span>{!session?<button onClick={connect}>{form.tpms?'重新连接':'重试'}</button>:<button aria-label="关闭提示" onClick={()=>setErr('')}><X/></button>}</div>}
       {result?<Fields key={field.result_id} f={field} probe={probe} onPick={setProbe}/>:c?<Plan p={grid} input={snapshot?.input} locked={locked} c={c} error={gridError}/>:<div className="grow"/>}
       <footer>{result?readouts.map(([key,label])=>{const m=field.metrics[key];return <div key={key}><small>{label}</small><strong>{m.value==null?'—':num(m.value)}</strong> {m.unit}</div>}):c&&<><div><small>求解网格</small><strong>{grid?.actual_shape?.join(' × ')??'—'}</strong></div><div><small>入口 A · 空气</small><strong>{form.ta?+num(+form.ta):'—'}</strong> K</div><div><small>入口 B · {preset>1?'水':'空气'}</small><strong>{form.tb?+num(+form.tb):'—'}</strong> K</div></>}</footer>
      </article>
      {panel&&<aside><div className="tools"><PanelRight/><strong>{panel}</strong><div className="grow"/><button aria-label="收起面板" onClick={()=>setPanel('')}><X/></button></div>
        <div className="scroll">{panel==='助手'?<section><h3>智能设计助手</h3><p>当前为桌面计算验证版，尚未接入模型。输入参数和计算结果均保留在本机。</p><button onClick={()=>setPanel('检查器')}>返回检查器</button></section>:result?<RunInfo f={field} job={job} probe={probe}/>:c&&<>
        <section><h3>网格数量<button disabled={locked} onClick={suggest}>推荐网格</button></h3>
        <div className="counts">{['Nx','Ny','Nz'].map((axis,i)=>{const key=axis.toLowerCase();return <label key={axis}>{axis}<input type="number" min={i===2&&preset%2?2:1} step="1" disabled={locked||i===2&&preset%2===0} value={form[key]} onChange={e=>change({...form,[key]:e.target.value})}/></label>})}</div>
        {suggested&&<h3 className="recommend">建议 {Object.values(suggested).slice(0,preset%2+2).join(' × ')}<button disabled={locked} onClick={()=>change({...form,...suggested})}>应用推荐</button></h3>}</section>
        <section><h3>结构参数<button disabled={locked} onClick={()=>reset(session!,preset)}><RotateCcw/>还原预设</button></h3><div className="row"><span>拓扑类型</span><div className="seg">{['Gyroid','Diamond'].map(tpms=><button key={tpms} disabled={locked} aria-pressed={form.tpms===tpms} onClick={()=>change({...form,tpms})}>{tpms}</button>)}</div></div>
        {inputs.map(([k,label,unit],i)=><div key={k}>{(i===2||i===4)&&<h3 className="split"><span className={i===2?'a':'b'}>{i===2?'流体 A':'流体 B'}</span>{i===4&&preset>1?'水':'空气'} · {num((i===2?c.fluid_A:c.fluid_B).P_in_Pa/1000,3)} kPa</h3>}
          <label className="row"><span>{label}</span><div className="number"><input aria-label={label} type="number" min="0" step="any" disabled={locked} value={form[k]} onChange={e=>change({...form,[k]:e.target.value})}/>{unit}</div></label></div>)}
        </section>
        <section><Row name="本机引擎" value={session!.hello.package_version}/><Row name="原生模块" value={session!.hello.native_libraries.length+' 个已加载'} cls="green"/></section>
        <div className="grow"/><div className="notice"><Info/>每次计算使用独立目录，不覆盖原始示例。{job?.state==='paused'?'关闭窗口后本版不支持恢复。':''}</div></>}
        </div>
      </aside>}
    </main>
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
if ('__TM1_SELF_CHECK__' in window) void import('./verify').then(m=>m.verify())
