import {Box, Cpu, History, X} from 'lucide-react'
import {qualification, type Run} from './history'

type Props = {
  close?: () => void
  version?: string
  runs: Run[]
  selected?: Run
  busy: boolean
  setup: () => void
  select: (run: Run) => void
}

export function HistoryRail({version, runs, selected, busy, setup, select, close}: Props) {
  return <nav aria-label="算例导航">
    {close && <button className="close-history" aria-label="收起历史" onClick={close}><X/></button>}
    <button className="setup" aria-label="算例设置" aria-pressed={!selected} disabled={busy} onClick={setup}>
      <Box/>算例
    </button>
    <h3><History/>运行历史 <small>{runs.length}</small></h3>
    <div className="history">
      {!runs.length && <p>计算完成后，可在这里切换结果。</p>}
      {runs.map(run => {
        const s = run.summary
        const grid = (s?.shape ?? run.grid.actual_shape)?.join('×')
        const title = `#${run.number} ${run.label} · ${run.topology} · ${grid}`
        return <button key={run.job.id} data-job={run.job.id} data-run={run.number}
          aria-pressed={selected?.number === run.number} disabled={busy}
          onClick={() => select(run)} title={title}>
          <span className="run-title"><b>#{run.number}</b><strong>{run.label}</strong><small>{grid}</small></span>
          <small>{run.topology}</small>
          {s ? <>
            <span className="quantity">Q {s.q.value?.toFixed(2) ?? '—'} {s.q.unit}</span>
            <span className="run-badges">
              <small className={s.converged ? 'ok' : 'caution'}>{s.converged ? '已收敛' : '未收敛'}</small>
              <small className={s.status === 'eligible' && s.applicability ? 'ok' : 'caution'}>
                {s.applicability === false ? '范围超限' : s.status === 'eligible' ? '资格通过' : qualification(s.status)}
              </small>
            </span>
          </> : <small>已完成 · 读取结果</small>}
        </button>
      })}
    </div>
    <small>{busy ? '任务处理中，暂不可切换' : '仅限当前会话，断线或重启后不可恢复。'}</small>
    <strong className={version ? 'green' : 'warn'}><Cpu/>{version ? `本机已连接 · v${version}` : '本机未连接'}</strong>
  </nav>
}
