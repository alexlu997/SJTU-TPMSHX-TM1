import {Info, RotateCcw} from 'lucide-react'
import type {Input, Session} from '../data'

export type Form = Record<string, string>
const inputs = [
  ['cell', '胞元尺寸', 'mm'], ['wall', '壁厚', 'mm'],
  ['ta', 'A 侧入口温度', 'K'], ['ua', 'A 侧入口速度', 'm/s'],
  ['tb', 'B 侧入口温度', 'K'], ['ub', 'B 侧入口速度', 'm/s'],
]

export function request(preset: number, {tpms, ...form}: Form): Input {
  if (tpms !== 'Gyroid' && tpms !== 'Diamond') throw Error('未知晶格拓扑')
  const values = Object.fromEntries(Object.entries(form).map(([k,v]) => [k, Number(v)]))
  if (['nx','ny','nz'].some(k => !Number.isSafeInteger(values[k]) || values[k] < 1) || preset % 2 === 1 && values.nz < 2)
    throw Error('网格数量须为正整数，三维 Nz 至少为 2。')
  if (Object.values(values).some(v => !Number.isFinite(v) || v <= 0)) throw Error('请输入有效的正数。')
  return {preset, tpms, ...values}
}

type Props = {
  session: Session
  preset: number
  form: Form
  suggested?: Form
  locked: boolean
  paused: boolean
  suggest: () => void
  reset: () => void
  change: (form: Form) => void
}

export function SetupInspector({session, preset, form, suggested, locked, paused, suggest, reset, change}: Props) {
  const c = session.cases[preset]
  return <>
    <section>
      <h3>网格数量<button disabled={locked} onClick={suggest}>推荐网格</button></h3>
      <div className="counts">{['Nx','Ny','Nz'].map((axis,i) => {
        const key = axis.toLowerCase()
        return <label key={axis}>{axis}
          <input type="number" min={i === 2 && preset % 2 ? 2 : 1} step="1"
            disabled={locked || i === 2 && preset % 2 === 0} value={form[key]}
            onChange={e => change({...form, [key]: e.target.value})}/>
        </label>
      })}</div>
      {suggested && <h3 className="recommend">建议 {Object.values(suggested).slice(0,preset%2+2).join(' × ')}
        <button disabled={locked} onClick={() => change({...form, ...suggested})}>应用推荐</button>
      </h3>}
    </section>
    <section>
      <h3>结构参数<button disabled={locked} onClick={reset}><RotateCcw/>还原预设</button></h3>
      <div className="row"><span>拓扑类型</span><div className="seg">
        {['Gyroid','Diamond'].map(tpms => <button key={tpms} disabled={locked}
          aria-pressed={form.tpms === tpms} onClick={() => change({...form, tpms})}>{tpms}</button>)}
      </div></div>
      {inputs.map(([k,label,unit],i) => <div key={k}>
        {(i === 2 || i === 4) && <h3 className="split">
          <span className={i === 2 ? 'a' : 'b'}>{i === 2 ? '流体 A' : '流体 B'}</span>
          {i === 4 && preset > 1 ? '水' : '空气'} · {((i === 2 ? c.fluid_A : c.fluid_B).P_in_Pa/1000).toFixed(3)} kPa
        </h3>}
        <label className="row"><span>{label}</span><div className="number">
          <input aria-label={label} type="number" min="0" step="any" disabled={locked} value={form[k]}
            onChange={e => change({...form, [k]: e.target.value})}/>{unit}
        </div></label>
      </div>)}
    </section>
    <section>
      <div className="row">本机引擎<strong>{session.hello.package_version}</strong></div>
      <div className="row">原生模块<strong className="green">{session.hello.native_libraries.length} 个已加载</strong></div>
    </section>
    <div className="grow"/>
    <div className="notice"><Info/>每次计算使用独立目录，不覆盖原始示例。{paused && '关闭窗口后不支持恢复。'}</div>
  </>
}
