import {Box, Check, ChevronDown, FolderOpen, PanelRight, Pause, Play, Sparkles, Square} from 'lucide-react'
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
  panel: string
  setPanel: (name: string) => void
  run: () => void
  control: (action: 'pause' | 'cancel') => void
  files: (jobId: string) => void
}

export function Header({session, preset, project, setProject, reset, selection, job, busy, ready,
  message, panel, setPanel, run, control, files}: Props) {
  const paused = job?.state === 'paused'
  const running = busy && job && ['submitted','running'].includes(job.state)
  const f = selection?.field
  return <header>
    <div className="brand">TM</div><h1>{selection ? `计算结果 #${selection.run.number}` : '算例设置'}</h1><i/>
    {selection ? <strong>{selection.run.label} · {selection.run.topology}</strong> :
      <div className="project" onClick={e => e.stopPropagation()}>
        <button disabled={!session || busy || paused} onClick={() => setProject(!project)} aria-expanded={project}>
          <FolderOpen/><strong>{presets[preset]}</strong>{preset > 1 ? '空气–水' : '空气–空气'}<ChevronDown/>
        </button>
        {project && session && <div className="menu"><small>本地预设 · 切换将重置输入</small>
          {session.cases.map((a,i) => <button key={i} onClick={() => reset(i)}>
            <Box/>{presets[i]}　{Object.values(a.solver).slice(0,i%2+2).join(' × ')}{i === preset && <Check/>}
          </button>)}
        </div>}
      </div>}
    <div className="grow"/>
    <div role="status" className="status">
      {selection && f ? <>
        {paused && <span>{presets[preset]} 已暂停</span>}
        <span className={f.converged ? 'green' : 'warn'}>{f.converged ? '已收敛' : '未收敛'}</span>
        <span className={f.status === 'eligible' && !selection.run.job.warnings.length ? 'green' : 'warn'}>
          {f.status !== 'eligible' ? '设计资格未通过' : selection.run.job.warnings.length ? '计算有警告' : '通过计算门槛'}
        </span>
      </> : message}
    </div>
    {selection ? <button className="primary" onClick={() => files(selection.run.job.id)}><FolderOpen/>结果目录</button> :
      running ? <>
        <button onClick={() => control('pause')}><Pause/>暂停</button>
        <button className="primary" onClick={() => control('cancel')}><Square/>取消</button>
      </> : <button className="primary" disabled={!ready || busy} onClick={run}><Play/>{paused ? '恢复计算' : '开始计算'}</button>}
    <i/>{['检查器','助手'].map((name,i) => <button key={name} aria-pressed={panel === name}
      onClick={() => setPanel(panel === name ? '' : name)}>{i ? <Sparkles/> : <PanelRight/>}{name}</button>)}
  </header>
}
