import {useEffect, useRef, useState} from 'react'
import {call} from '../bridge'
import {defaults, type Input, type Session} from '../data'
import type {Preview} from '../Plan'
import {request, type Form} from './SetupInspector'

const strings = (values: object) => Object.fromEntries(Object.entries(values).map(([k,v]) => [k, String(v)]))

export function useDraft(session: Session | undefined, onEdit: () => void, onError: (error: string) => void) {
  const [preset, setPreset] = useState(2)
  const [form, setForm] = useState<Form>({})
  const [snapshot, setSnapshot] = useState<{grid: Preview; input: Input}>()
  const [gridError, setGridError] = useState('')
  const [suggested, setSuggested] = useState<Form>()
  const revision = useRef(0)
  const c = session?.cases[preset]

  function invalidate() {
    revision.current++
    setSnapshot(undefined)
    setSuggested(undefined)
    setGridError('')
  }
  function change(next: Form) {
    invalidate()
    setForm(next)
    onEdit()
  }
  function reset(s: Session, i: number) {
    setPreset(i)
    change(strings(defaults(s.cases[i])))
  }
  useEffect(() => {
    if (!c) return
    const id = revision.current
    const {ta,tb,ua,ub} = defaults(c)
    const timer = setTimeout(async () => {
      try {
        const input = request(preset, {...form, ...strings({ta,tb,ua,ub})})
        const grid = await call<Preview>('preview', {input, suggest: false})
        if (grid.format !== 'tm1.grid-preview/0') throw Error('网格预览协议不匹配')
        if (id === revision.current) setSnapshot({grid, input})
      } catch (e) {
        if (id === revision.current) setGridError(String(e))
      }
    }, 180)
    return () => clearTimeout(timer)
  }, [c, preset, form])

  async function suggest() {
    if (!c) return
    const id = revision.current
    try {
      const {tpms, cell, wall} = form
      const input = request(preset, {...strings(defaults(c)), tpms, cell, wall})
      const s = await call<Record<string,number>>('preview', {input, suggest: true})
      if (id === revision.current) setSuggested(strings({nx: s.Nx, ny: s.Ny, nz: s.Nz}))
    } catch (e) {
      if (id === revision.current) onError(String(e))
    }
  }
  return {preset, form, c, snapshot, gridError, suggested, reset, change, suggest, invalidate}
}
