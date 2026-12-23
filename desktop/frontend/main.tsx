import {useEffect, useLayoutEffect, useRef, useState, type ReactNode} from 'react'
import {createRoot} from 'react-dom/client'
import {CircleAlert, PanelRight, X} from 'lucide-react'
import {benchmark, call, open} from './bridge'
import {presets, pressure, type Field, type Job, type Probe, type Session} from './data'
import {Fields} from './Fields'
import {gridErrorMessage, Plan} from './Plan'
import {Header} from './workbench/Header'
import {HistoryRail} from './workbench/HistoryRail'
import {SetupInspector, request} from './workbench/SetupInspector'
import {RunInspector} from './workbench/RunInspector'
import {useDraft} from './workbench/useDraft'
import {loadRun, type Run, type Selection} from './workbench/history'
import './theme.css'

function Metrics({metrics}: Pick<Field,'metrics'>) {
  const {Q} = metrics
  return <>
    <div><small>换热量 Q</small><strong title={String(Q.value)}>{Q.value?.toLocaleString('en-US', {minimumFractionDigits: 1, maximumFractionDigits: 1}) ?? '—'}</strong> {Q.unit}</div>
    {['A','B'].map(side => {
      const t = metrics['T_out_'+side].value, pa = metrics['dP_'+side].value
      return <div key={side}><small>流体 {side}</small>
        <span>出口 <strong>{t?.toFixed(1) ?? '—'}</strong> K</span>
        <span title={pa == null ? undefined : `${pa} Pa`}>压降 <strong>{pressure(pa)}</strong></span>
      </div>
    })}
  </>
}

const smallScreen = matchMedia('(width < 1120px)')
function Drawer({side, close, children}: {side: string; close: () => void; children: ReactNode}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
    const el = dialog.current!
    el.showModal()
    el.querySelector<HTMLElement>('.verdict, .setup')?.focus()
    return () => el.close()
  }, [])
  return <dialog ref={dialog} className={'drawer '+side} aria-label={side === 'left' ? '算例与运行历史' : '检查器'}
    onCancel={e => {e.preventDefault(); close()}} onClick={e => {if (e.target === e.currentTarget) close()}}>
    {children}
  </dialog>
}

function App() {
  const [session, setSession] = useState<Session>()
  const [offline, setOffline] = useState('')
  const [panel, setPanel] = useState('检查器')
  const [narrow, setNarrow] = useState(smallScreen.matches)
  const [drawer, setDrawer] = useState<'left' | 'right' | null>(null)
  useEffect(() => {
    function resize() {setDrawer(null); setNarrow(smallScreen.matches)}
    smallScreen.addEventListener('change', resize)
    return () => smallScreen.removeEventListener('change', resize)
  }, [])
  const close = () => setDrawer(null)
  const [project, setProject] = useState(false)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState('正在连接计算服务…')
  const [err, setErr] = useState('')
  const [job, setJob] = useState<Job>()
  const [runs, setRuns] = useState<Run[]>([])
  const [selection, setSelection] = useState<Selection>()
  const [probe, setProbe] = useState<Probe | null>(null)
  const epoch = useRef(0), connecting = useRef(false)
  const draft = useDraft(session, () => {setErr(''); setMsg('参数已更改')}, setErr)
  const {preset, form, c, snapshot} = draft
  const grid = snapshot?.grid
  const ready = !!grid?.axes && !grid.errors.length
  const gridError = draft.gridError || grid?.errors.map(gridErrorMessage).join(' ') ||
    (grid && !grid.axes ? '网格无效，请检查参数。' : '')
  const alert = offline || err || (!selection && gridError)
  const paused = job?.state === 'paused'
  const locked = busy || paused

  function setup() {
    close()
    setSelection(undefined)
    setProbe(null)
    setPanel('检查器')
    setProject(false)
    setMsg(paused ? '已暂停' : '就绪')
  }
  function reset(i: number) {
    draft.reset(session!, i)
    setup()
  }
  async function connect() {
    if (connecting.current) return
    connecting.current = true
    setMsg('正在连接计算服务…')
    setErr('')
    try {
      const s = await open()
      setSession(s)
      setOffline('')
      if (!form.tpms) draft.reset(s, 2)
      setMsg(form.tpms ? '已重新连接，保留当前输入' : '就绪')
    } catch (e) {
      setMsg('未连接')
      setOffline(String(e))
    } finally {connecting.current = false}
  }
  useEffect(() => {
    const lost = (e: Event) => {
      epoch.current++
      draft.invalidate()
      setup()
      setRuns([])
      setJob(undefined)
      setSession(undefined)
      setBusy(false)
      setMsg('未连接')
      setOffline((e as CustomEvent<string>).detail + ' 本次会话历史已清空，输入已保留。')
    }
    const escape = (e: KeyboardEvent) => {if (e.key === 'Escape') setProject(false)}
    window.addEventListener('tm1-offline', lost)
    window.addEventListener('keydown', escape)
    void connect()
    if (benchmark) void import('./benchmark').then(m => m.run(async () => {
      const replay = await call<Pick<Run, 'job' | 'topology' | 'grid'>>('bench_replay')
      const result = await loadRun({...replay, number: 1, label: '基准回放'})
      setRuns([result.run])
      setSelection(result)
      return result.field
    }))
    return () => {
      window.removeEventListener('keydown', escape)
      window.removeEventListener('tm1-offline', lost)
    }
  }, [])

  async function display(run: Run, current: number) {
    setMsg(`正在读取结果 #${run.number}…`)
    const result = await loadRun(run)
    if (current !== epoch.current) return
    if (!run.summary) setRuns(list => list.map(r => r === run ? result.run : r))
    setSelection(result)
    setPanel('检查器')
    setMsg('计算完成')
  }
  async function execute(previous?: Run) {
    if (busy || (!previous && !ready)) return
    close()
    const current = epoch.current
    setBusy(true)
    setErr('')
    setup()
    try {
      if (previous) return await display(previous, current)
      setMsg(paused ? '正在恢复…' : '正在预检…')
      if (!paused) setJob(undefined)
      let s = paused ? await call<Job>('job', {action: 'resume'}) :
        await call<Job>('simulate', {input: request(preset, form)})
      while (['submitted','running'].includes(s.state)) {
        setJob(s)
        setMsg(s.state === 'submitted' ? '正在启动…' : '计算中')
        await new Promise(resolve => setTimeout(resolve, 180))
        if (current !== epoch.current) return
        s = await call<Job>('job', {action: 'status'})
      }
      setJob(s)
      if (s.state === 'completed') {
        const run = {number: runs.length + 1, label: presets[preset], job: s, topology: snapshot!.input.tpms, grid: grid!}
        // Keep the completed job selectable even if its first read fails.
        setRuns(list => [run, ...list])
        await display(run, current)
      } else if (s.state === 'paused') {
        setMsg('已暂停')
        if (s.resumeFailed) setErr('恢复未完成，已保留原检查点。请核查后重试。')
      } else if (s.state === 'cancelled') setMsg('已取消')
      else throw Error('计算未完成，请检查输入与求解记录。')
    } catch (e) {
      if (current === epoch.current) {
        setErr(String(e))
        setMsg(paused ? '已暂停，请核查' : '请核查')
      }
    } finally {
      if (current === epoch.current) setBusy(false)
    }
  }
  const report = (e: unknown) => setErr(String(e))
  const history = <HistoryRail version={session?.hello.package_version} runs={runs} selected={selection?.run}
    busy={busy} setup={setup} select={execute} close={narrow ? close : undefined}/>
  const inspector = <aside>
    <div className="tools"><PanelRight/><strong>检查器</strong><div className="grow"/>
      <button aria-label="收起面板" onClick={narrow ? close : () => setPanel('')}><X/></button>
    </div>
    <div className="scroll">{selection ? <RunInspector selection={selection} probe={probe} onClear={() => setProbe(null)}/> : session &&
      <SetupInspector session={session} preset={preset} form={form} suggested={draft.suggested} locked={locked}
        paused={paused} suggest={draft.suggest} reset={() => reset(preset)} change={draft.change}/>}
    </div>
  </aside>
  return <div className="app" onClick={() => setProject(false)}>
    <Header session={session} preset={preset} project={project} setProject={setProject} reset={reset}
      selection={selection} job={job} busy={busy} ready={ready} message={msg}
      history={narrow ? {count:runs.length, open:() => setDrawer('left')} : undefined}
      panel={narrow ? (drawer === 'right' ? '检查器' : '') : panel} setPanel={narrow ? () => setDrawer('right') : setPanel}
      run={() => execute()} control={action => call('job', {action}).catch(report)}
      files={jobId => call('show_files', {jobId}).catch(report)}/>
    <main>
      {!narrow && history}
      <article>
        {alert && <div className="error" role="alert"><CircleAlert/><span>{alert}</span>
          {!session ? <button onClick={connect}>{form.tpms ? '重新连接' : '重试'}</button> :
            err && <button aria-label="关闭提示" onClick={() => setErr('')}><X/></button>}
        </div>}
        {selection ? <Fields key={selection.run.job.id} f={selection.field} probe={probe} onPick={setProbe}/> :
          c ? <Plan p={grid} input={snapshot?.input} locked={locked} c={c} invalid={!!gridError}/> : <div className="grow"/>}
        <footer className={selection ? 'metrics' : ''}>{selection ? <Metrics metrics={selection.field.metrics}/> : c && <>
          <div><small>求解网格</small><strong>{grid?.actual_shape?.join(' × ') ?? '—'}</strong></div>
          <div><small>入口 A · 空气</small><strong>{form.ta ? +Number(form.ta).toFixed(2) : '—'}</strong> K</div>
          <div><small>入口 B · {preset > 1 ? '水' : '空气'}</small><strong>{form.tb ? +Number(form.tb).toFixed(2) : '—'}</strong> K</div>
        </>}</footer>
      </article>
      {!narrow && panel && inspector}
      {narrow && drawer && <Drawer key={drawer} side={drawer} close={close}>{drawer === 'left' ? history : inspector}</Drawer>}
    </main>
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
if ('__TM1_SELF_CHECK__' in window) void import('./verify').then(m => m.verify())
