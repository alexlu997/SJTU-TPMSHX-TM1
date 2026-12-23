import {Box, Check, ChevronDown, FolderOpen, History, PanelRight, Pause, Play, Square} from 'lucide-react'
import sjtuLogo from '../assets/sjtu-emblem.svg'
import {presets, type Job, type Session} from '../data'
import type {Selection} from './history'

type Props = {
  session?: Session
  preset: number
  project: boolean
  setProject: (value: boolean) => void
  reset: (preset: number) => void
  selection?: Selection
  job?: Job
  busy: boolean
  ready: boolean
  message: string
  history?: {count: number; open: () => void}
  panel: string
  setPanel: (name: string) => void
  run: () => void
  control: (action: 'pause' | 'cancel') => void
  files: (jobId: string) => void
}

export function Header({session, preset, project, setProject, reset, selection, job, busy, ready,
  message, history, panel, setPanel, run, control, files}: Props) {
  const paused = job?.state === 'paused'
  const running = busy && job && ['submitted','running'].includes(job.state)
  const f = selection?.field
  const progress = running && job.state === 'running' ? job.progress : null
  const issue = f?.requirements.applicability === false ? '适用范围未通过' :
    f?.status === 'rejected' ? '设计资格未通过' : f?.status !== 'eligible' ? '设计资格未核实' :
    selection?.run.job.warnings.length ? '计算有警告' : null
  return <header>
    {history && <button className="history-trigger" aria-label={`算例和运行历史，${history.count} 条`} aria-haspopup="dialog" onClick={history.open}>
      <History/><small>{history.count}</small></button>}
    <img className="brand" src={sjtuLogo} alt="SJTU"/><h1>{selection ? `计算结果 #${selection.run.number}` : '算例设置'}</h1><i/>
    {selection ? <strong>{selection.run.label} · {selection.run.topology}</strong> :
      <div className="project" onClick={e => e.stopPropagation()}>
        <button disabled={!session || busy || paused} onClick={() => setProject(!project)} aria-expanded={project}>
          <FolderOpen/><strong>{presets[preset]}</strong>{preset > 1 ? '空气–水' : '空气–空气'}<ChevronDown/>
        </button>
        {project && session && <div className="menu"><small>本地预设 · 切换将重置输入</small>
          {session.cases.map((a,i) => <button key={i} onClick={() => reset(i)}>
            <Box/><span>{presets[i]}</span><span>{Object.values(a.solver).slice(0,i%2+2).join(' × ')}</span>{i === preset && <Check/>}
          </button>)}
        </div>}
      </div>}
    <div className="grow"/>
    <div role="status" className="status">
      {selection && f ? <button aria-label="查看结果核查" aria-haspopup={history ? 'dialog' : undefined} onClick={() => {
        setPanel('检查器')
        requestAnimationFrame(() => document.querySelector<HTMLElement>('.verdict')?.focus())
      }}>
        {paused && <span className="caution">{presets[preset]} 已暂停</span>}
        <span className={f.converged ? 'ok' : 'caution'}>{f.converged ? '已收敛' : '未收敛'}</span>
        <span className={issue ? 'caution' : 'ok'}>{issue ?? '通过计算门槛'}</span>
      </button> : <span className={busy ? 'active' : ready && session && !paused && message === '就绪' ? 'ok' : 'caution'}>
        {message}
        {progress != null && <><progress aria-label="计算进度" max={100} value={progress}/><b>{progress}%</b></>}
      </span>}
    </div>
    {selection ? <button className="primary" onClick={() => files(selection.run.job.id)}><FolderOpen/>结果目录</button> :
      running ? <>
        <button onClick={() => control('pause')}><Pause/>暂停</button>
        <button className="primary" onClick={() => control('cancel')}><Square/>取消</button>
      </> : <button className="primary" disabled={!ready || busy} onClick={run}><Play/>{paused ? '恢复计算' : '开始计算'}</button>}
    <i/><button aria-haspopup={history ? 'dialog' : undefined} aria-pressed={!!panel} onClick={() => setPanel(panel ? '' : '检查器')}><PanelRight/>检查器</button>
  </header>
}
