import {Info} from 'lucide-react'
import {center, idx, interpolated, phases, type Field, type Probe} from '../data'
import {qualification, type Selection} from './history'

function Row({name, value, cls = ''}: {name: string; value: string; cls?: string}) {
  return <div className="row"><span>{name}</span><strong className={cls}>{value}</strong></div>
}

function Temperature({name, kelvin, original = false}: {name: string; kelvin: number; original?: boolean}) {
  return <div className="row"><span>{name}</span>
    <strong className={original ? '' : 'green'} title={`${kelvin} K`} data-exact={original ? kelvin : undefined}>
      {kelvin.toFixed(4)} K
    </strong>
  </div>
}

function Readings({f, probe}: {f: Field; probe: Probe}) {
  const position = probe.world ?? probe.cursor!
  return <>
    <Row name="光标 / mm" value={position.map(v => (1000*v).toFixed(4)).join('，')}/>
    <Row name="单元索引（从 0 起）" value={probe.slice(0,f.shape.length).join('，')}/>
    {probe.vertex && <Temperature name={`${probe.vertex.field} 顶点插值`} kelvin={probe.vertex.kelvin}/>}
    <Row name="中心 / mm" value={f.axes.map((a,i) => center(a,probe[i]).toFixed(4)).join('，')}/>
    {phases.map((s,i) => <div key={s}>
      <Temperature name={s+' 原值'} kelvin={f.values[i][idx(f,probe)]} original/>
      {probe.smooth && <Temperature name="插值显示" kelvin={interpolated(f,i,probe)}/>}
    </div>)}
  </>
}

export function RunInspector({selection, probe}: {selection: Selection; probe: Probe | null}) {
  const {field: f, run: {job: {warnings}}} = selection
  const energy = f.metrics.energy_imbalance_rel.value
  const ok = f.status === 'eligible'
  const badge = (passed: boolean) => passed ? 'badge green' : 'badge warn'
  return <>
    <section><h3>求解状态</h3>
      <Row name="收敛状态" value={f.converged ? '已收敛' : '未收敛'} cls={badge(f.converged)}/>
      <Row name="实际网格" value={f.shape.join(' × ')}/>
      <Row name="单元数" value={f.shape.reduce((a,b) => a*b,1).toLocaleString()}/>
    </section>
    <section data-probe={probe?.world && '__TM1_SELF_CHECK__' in window ?
      JSON.stringify({world: probe.world, index: probe.slice(), vertex: probe.vertex}) : undefined}>
      <h3>定点读数</h3>
      {probe ? <Readings f={f} probe={probe}/> : <p>点击场图或切片，读取原始单元温度。</p>}
    </section>
    <section><h3>结果核查</h3>
      <Row name="能量不平衡率" value={energy == null ? '—' : (energy*100).toFixed(4)+' %'}/>
      <Row name="物理检查" cls={badge(f.requirements.physical)} value={f.requirements.physical ? '通过' : '未通过'}/>
      <Row name="适用范围" cls={badge(f.requirements.applicability)} value={f.requirements.applicability ? '通过' : '未通过'}/>
      <Row name="设计资格" cls={badge(ok)} value={qualification(f.status)}/>
      {warnings.length > 0 && <details><summary>计算原始诊断（{warnings.length}）</summary>
        {warnings.map((v,i) => <p key={i}>{v.message}</p>)}
      </details>}
    </section>
    <div className="grow"/>
    <div className="notice"><Info/>{!ok ? '未通过设计资格，不作为设计推荐。' :
      warnings.length ? '请核查网格与计算诊断。通过计算门槛不代表实验验证。' : '结果仅代表当前计算条件。'}</div>
  </>
}
