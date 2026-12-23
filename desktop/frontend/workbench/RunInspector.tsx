import {center, idx, interpolated, phases, reading, type Field, type Probe} from '../data'
import {qualification, type Selection} from './history'

function Row({name, value, cls = ''}: {name: string; value: string; cls?: string}) {
  return <div className="row"><span>{name}</span><strong className={cls}>{value}</strong></div>
}

function Temperature({name, kelvin, main = false}: {name: string; kelvin: number; main?: boolean}) {
  return <div className="row"><span>{name}</span>
    <strong className={main ? 'reading' : ''} title={`${kelvin} K`} data-exact={kelvin}>{kelvin.toFixed(4)} K</strong>
  </div>
}

function Readings({f, probe}: {f: Field; probe: Probe}) {
  const position = probe.world ?? probe.cursor!
  return <>
    <Temperature main name={probe.vertex ? `${probe.vertex.field} 顶点插值` : phases[probe.phase!]+' 单元值'} kelvin={reading(f,probe)}/>
    <Row name="光标 / mm" value={position.map(v => (1000*v).toFixed(4)).join('，')}/>
    <Row name="单元索引（从 0 起）" value={probe.slice(0,f.shape.length).join('，')}/>
    <Row name="中心 / mm" value={f.axes.map((a,i) => center(a,probe[i]).toFixed(4)).join('，')}/>
    {phases.map((s,i) => <div className="cell-value" key={s}>
      <Temperature name={s+' 原值'} kelvin={f.values[i][idx(f,probe)]}/>
      {probe.smooth && <Temperature name="插值显示" kelvin={interpolated(f,i,probe)}/>}
    </div>)}
  </>
}

export function RunInspector({selection, probe, onClear}: {selection: Selection; probe: Probe | null; onClear: () => void}) {
  const {field: f, run: {job: {warnings}}} = selection
  const energy = f.metrics.energy_imbalance_rel.value
  const {physical, applicability} = f.requirements
  const failed = [!f.converged && '求解未收敛', physical === false && '物理核查未通过', applicability === false && '超出适用范围'].filter(Boolean)
  const ok = !failed.length && physical && applicability && f.status === 'eligible'
  const rejected = failed.length > 0 || f.status === 'rejected'
  const badge = (passed: boolean) => passed ? 'badge green' : 'badge warn'
  const check = (v: boolean) => v === true ? '通过' : v === false ? '未通过' : '未核实'
  return <>
    <section tabIndex={-1} className={'verdict'+(ok ? ' pass' : '')}>
      <h3>{ok ? '通过计算门槛' : rejected ? '不可用于设计' : '设计资格未核实'}</h3>
      <p>{ok ? '当前算例通过核查，不代表实验验证。' : failed.length ? failed.join('、')+'。' : rejected ? '设计资格未通过。' : '核查信息不完整，请核实后再使用。'}</p>
      {warnings.length > 0 && <details><summary>查看原始诊断 ({warnings.length})</summary>
        {warnings.map((v,i) => <p key={i}>{v.message}</p>)}
      </details>}
    </section>
    <section><h3>结果核查</h3>
      <Row name="收敛状态" value={f.converged ? '已收敛' : '未收敛'} cls={badge(f.converged)}/>
      <Row name="能量不平衡率" value={energy == null ? '—' : (energy*100).toFixed(4)+' %'}/>
      <Row name="物理检查" cls={badge(physical)} value={check(physical)}/>
      <Row name="适用范围" cls={badge(applicability)} value={check(applicability)}/>
      <Row name="设计资格" cls={badge(ok)} value={qualification(f.status)}/>
    </section>
    <section className="readings" data-probe={probe?.world && '__TM1_SELF_CHECK__' in window ?
      JSON.stringify({world: probe.world, index: probe.slice(), vertex: probe.vertex}) : undefined}>
      <h3>定点读数{probe && <button onClick={onClear}>清除</button>}</h3>
      {probe ? <Readings f={f} probe={probe}/> : <p>点击场图或切片，读取原始单元温度。</p>}
    </section>
    <section><h3>计算网格</h3>
      <Row name="尺寸 / mm" value={f.grid.domain_m.map(v => +(v*1000).toFixed(3)).join(' × ')}/>
      <Row name="实际网格" value={f.shape.join(' × ')}/>
      <Row name="单元数" value={f.shape.reduce((a,b) => a*b,1).toLocaleString()}/>
    </section>
  </>
}
