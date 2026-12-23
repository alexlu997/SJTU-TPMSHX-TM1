import {Box, Cpu, History} from 'lucide-react'
import {qualification, type Run} from './history'

type Props = {
  generation?: number
  runs: Run[]
  selected?: Run
  busy: boolean
  setup: () => void
  select: (run: Run) => void
}

export function HistoryRail({generation, runs, selected, busy, setup, select}: Props) {
  return <nav aria-label="算例导航">
    <button className="setup" aria-label="算例设置" aria-pressed={!selected} disabled={busy} onClick={setup}>
      <Box/>算例
    </button>
    <h3><History/>运行历史 <small>{runs.length}</small></h3>
    <div className="history">
      {!runs.length && <p>计算完成后，可在这里切换结果。</p>}
      {runs.map(run => {
        const s = run.summary
        const title = `#${run.number} ${run.label} · ${run.topology}`
        return <button key={run.job.id} data-job={run.job.id} data-run={run.number}
          aria-pressed={selected?.number === run.number} disabled={busy}
          onClick={() => select(run)} title={title}>
          <strong><b>#{run.number}</b> {run.label}</strong>
          <small>{run.topology} · {(s?.shape ?? run.grid.actual_shape)?.join('×')}</small>
          {s ? <>
            <span className="quantity">Q {s.q.value?.toFixed(2) ?? '—'} {s.q.unit}</span>
            <small className={s.converged ? 'green' : 'warn'}>{s.converged ? '已收敛' : '未收敛'}</small>
            <small className={s.status === 'eligible' ? 'green' : 'warn'}>设计资格 · {qualification(s.status)}</small>
          </> : <small>已完成 · 读取结果</small>}
        </button>
      })}
    </div>
    <small>{busy ? '任务处理中，暂不可切换' : '仅限当前会话，断线或重启后不可恢复。'}</small>
    <strong className={generation ? 'green' : 'warn'}><Cpu/>{generation ? `本机已连接 · 会话 ${generation}` : '本机未连接'}</strong>
  </nav>
}
