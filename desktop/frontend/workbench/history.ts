import {benchmark, call, fieldTimings} from '../bridge'
import {unpack, type Field, type Job, type Metric, type Report, type Topology} from '../data'
import type {Preview} from '../Plan'

// Retain the preview and summary, never the field buffers or mesh handles.
export type Run = Readonly<{
  number: number
  label: string
  job: Job
  topology: Topology
  grid: Preview
  summary?: {shape: number[]; q: Metric; converged: boolean; status: string; applicability: boolean}
}>
export type Selection = {run: Run; field: Field}

export function qualification(status: string) {
  return status === 'eligible' ? '通过计算门槛' : status === 'rejected' ? '未通过' : '未核实'
}

export async function loadRun(run: Run): Promise<Selection> {
  const {job: {id}, topology, grid} = run
  if (benchmark) fieldTimings.start = performance.now()
  const report = await call<Report>('describe', {id})
  const d = report.descriptor
  if (benchmark) fieldTimings.described = performance.now()
  if (d.job_id !== id) {
    await call('fields', {id: d.resource_id, discard: true})
    throw Error('结果已失效')
  }
  const raw = await call<ArrayBuffer>('fields', {id: d.resource_id, discard: false})
  if (benchmark) {
    fieldTimings.received = performance.now()
    fieldTimings.bytes = raw.byteLength
  }
  const field = unpack(raw, report, topology, grid)
  if (benchmark) fieldTimings.unpacked = performance.now()
  if ('__TM1_SELF_CHECK__' in window) {
    const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', raw))
    const sha256 = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
    Object.assign(window, {tm1Field: field, tm1Check: {...report, sha256}})
  }
  const {shape, metrics: {Q: q}, converged, status, requirements: {applicability}} = field
  return {field, run: {...run, summary: {shape, q, converged, status, applicability}}}
}
