from __future__ import annotations

import asyncio
from dataclasses import replace
import os
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.client import WorkerClient
from tm1.applications.worker.field_exchange import FieldExchange, FORMAT as BLOCK_FORMAT
from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, PartialBCConfig, SolverConfig,
)
from tm1.data_types.field_result import FieldResult
from tm1.data_types.metric_spec import MetricSpec
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.file_io.hdf5_data import write_record
from tm1.file_io.metrics_io import save_metrics
from tm1.file_io.result_io import load_result_field, save_result
from tm1.preprocess.api import prepare_case
from tm1.preprocess.grid_preview import FORMAT as PREVIEW_FORMAT, preview_grid_config
from tm1.run_control.module_ports import RunControl, resolve_control

from .client import worker


def _shanghai_config(*, is_3d: bool) -> ComputeConfig:
    return ComputeConfig(
        geometry=GeometryConfig(
            tpms='Gyroid', L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042,
            L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0,
        ),
        fluid_A=FluidConfig(type='air', u_mps=22.058558981502337, T_in_K=422.0583382933427, P_in_Pa=192362.40144727775),
        fluid_B=FluidConfig(type='water', u_mps=0.13366189204916, T_in_K=300.03908245097393, P_in_Pa=101972.60139558925),
        bc_A=PartialBCConfig(
            dir=0, in_ctr=0.021, in_w=0.042, out_ctr=0.021, out_w=0.042,
            in_z_ctr=0.021 if is_3d else None, in_z_w=0.042 if is_3d else None,
            out_z_ctr=0.021 if is_3d else None, out_z_w=0.042 if is_3d else None,
        ),
        bc_B=PartialBCConfig(
            dir=3, in_ctr=0.154, in_w=0.042, out_ctr=0.028, out_w=0.042,
            in_z_ctr=0.021 if is_3d else None, in_z_w=0.042 if is_3d else None,
            out_z_ctr=0.021 if is_3d else None, out_z_w=0.042 if is_3d else None,
        ),
        solver=SolverConfig(Nx=92 if is_3d else 84, Ny=14 if is_3d else 24, Nz=10 if is_3d else 1),
    )


def _save_reference_pair(tmp_path: Path, *, result_id='r1', metrics_source_id='r1', bad_nan=False, drop_ts=False):
    dx = np.array([0.01, 0.02], dtype=np.float64)
    dy = np.array([0.02], dtype=np.float64)
    ta = np.array([[400.0], [390.0]], dtype=np.float64)
    tb = np.array([[300.0], [310.0]], dtype=np.float64)
    ts = np.array([[350.0], [348.0]], dtype=np.float64)
    if bad_nan:
        ts[1, 0] = np.nan
    fields = {'Ta': ta, 'Tb': tb}
    if not drop_ts:
        fields['Ts'] = ts
    field_meta = {
        name: {'unit': 'K', 'axes': ('x', 'y'), 'location': 'cell', 'state': 'final'}
        for name in fields
    }
    res = FieldResult(
        result_id=result_id, case_id='c1', backend_id='native', backend_version='example',
        grid={
            'dimension': 2, 'length_unit': 'm', 'axis_order': ('x', 'y'),
            'dx': dx, 'dy': dy,
            'x_edges': np.r_[0.0, np.cumsum(dx)],
            'y_edges': np.r_[0.0, np.cumsum(dy)],
        },
        fields=fields, field_metadata=field_meta,
        run_status={'converged': True, 'execution': 'completed'},
    )
    perf = PerformanceResult(
        result_id='m1', source_result_id=metrics_source_id,
        metrics={'Q': MetricValue(10.0, MetricSpec('Q', 'W/m', 'available'))},
    )
    res_path, met_path = tmp_path / 'results.h5', tmp_path / 'metrics.json'
    if bad_nan:
        write_record(res_path, res, 'FieldResult')
    else:
        save_result(res, res_path)
    save_metrics(perf, met_path)
    return res_path, met_path


def test_preview_grid_zero_property_isolation_and_2d_with_lz(monkeypatch):
    import tm1.preprocess.api as prep_api

    def boom(*args, **kwargs):
        raise AssertionError('preview_grid must not invoke prepare_case or inlet flow resolution')

    monkeypatch.setattr(prep_api, 'prepare_case', boom)
    monkeypatch.setattr(prep_api, 'resolve_inlet_flow_config', boom)
    monkeypatch.setitem(sys.modules, 'CoolProp', None)

    # Partial config without fluids, with Lz_m present and Nz=1 -> must be 2D omitting z.
    out = preview_grid_config({
        'geometry': {'L_dom_m': 0.182, 'H_dom_m': 0.042, 'Lz_m': 0.042, 'L_cell_mm': 7.0, 't_wall_mm': 0.6},
        'solver': {'Nx': 20, 'Ny': 40, 'Nz': 1},
        'bc_A': {'dir': 0},
        'bc_B': {'dir': 3},
    })
    assert out['format'] == PREVIEW_FORMAT
    assert out['dimension'] == 2
    assert out['requested_shape'] == [20, 40]
    assert out['actual_shape'] == [20, 40]
    assert out['domain_m'] == [0.182, 0.042]
    assert set(out['axes']) == {'x', 'y'}
    assert all(p['full_face'] for p in out['ports'])
    assert out['errors'] == []

    # sCO2 config without fluid velocities still previews cleanly.
    sco2 = _shanghai_config(is_3d=True).to_dict()
    sco2['fluid_A'] = {'type': 'sco2'}
    sco2['fluid_B'] = {'type': 'water'}
    out3 = preview_grid_config(sco2)
    assert out3['dimension'] == 3 and out3['actual_shape'] == [92, 14, 10] and out3['errors'] == []


def test_preview_grid_exact_solver_parity_and_shanghai_ports():
    air_2d = ComputeConfig.from_json(Path('examples/cases/air_2d.json'))
    air_3d = ComputeConfig.from_json(Path('examples/cases/air_3d.json'))
    sh_2d = _shanghai_config(is_3d=False)
    sh_3d = _shanghai_config(is_3d=True)
    fixed_3d = replace(
        sh_3d,
        solver=replace(sh_3d.solver, Nx=52, Ny=24, Nz=10),
        flags=replace(sh_3d.flags, fixed_port_x_cells=(2, 12, 24, 12, 2)),
    )

    for label, cfg, expected_kind in [
        ('air_2d', air_2d, 'uniform'),
        ('air_3d', air_3d, 'uniform'),
        ('shanghai_2d', sh_2d, 'port-aligned'),
        ('shanghai_3d', sh_3d, 'uniform'),
        ('fixed_3d', fixed_3d, 'fixed-x-uniform-yz'),
    ]:
        prev = preview_grid_config(cfg.to_dict())
        case = prepare_case(cfg, case_id=f'parity-{label}')
        assert prev['errors'] == [], (label, prev['errors'])
        assert prev['grid_kind'] == expected_kind
        for axis in ('x', 'y', 'z')[:prev['dimension']]:
            expected_edges = np.r_[0.0, np.cumsum(case.grid['d' + axis])]
            np.testing.assert_allclose(prev['axes'][axis]['edges'], expected_edges, rtol=0.0, atol=1e-12)

    sh2_prev = preview_grid_config(sh_2d.to_dict())
    np.testing.assert_allclose(sh2_prev['axes']['x']['breaks'], [0.007, 0.049, 0.133, 0.175], rtol=0.0, atol=1e-12)

    sh3_prev = preview_grid_config(sh_3d.to_dict())
    b_in = next(p for p in sh3_prev['ports'] if p['side'] == 'B' and p['role'] == 'inlet')
    b_out = next(p for p in sh3_prev['ports'] if p['side'] == 'B' and p['role'] == 'outlet')
    assert b_in['flow_direction'] == [0, -1, 0] and b_out['flow_direction'] == [0, -1, 0]
    assert b_in['full_face'] is False
    np.testing.assert_allclose(b_in['physical_opening']['ranges_m']['x'], [0.133, 0.175], rtol=0.0, atol=1e-12)
    assert b_in['discrete_coverage']['axes']['x'] == {
        'cell_count': 22, 'first_index': 67, 'last_index': 88, 'aligned_edges': False,
    }
    assert any(
        w['code'] == 'grid.stream_under_resolved' and w['details']['side'] == 'B' and w['details']['cells'] == 14
        for w in sh3_prev['warnings']
    )


def test_preview_grid_errors_and_worker_wire(tmp_path):
    bad = _shanghai_config(is_3d=False).to_dict()
    bad['bc_B']['in_ctr'] = 0.175  # [0.154, 0.196] exceeds 0.182 m
    out = preview_grid_config(bad)
    assert out['actual_shape'] is None and out['grid_kind'] is None and out['axes'] is None and out['ports'] == []
    assert any(e['code'] == 'grid.port_out_of_domain' for e in out['errors'])

    with worker(tmp_path) as client:
        ok = client.call('case.preview_grid', {'config': _shanghai_config(is_3d=True).to_dict()})
        assert ok['actual_shape'] == [92, 14, 10]
        err_unknown = client.response(client.send('case.preview_grid', {'config': {}, 'extra': 1}))['error']
        assert (err_unknown['code'], err_unknown['data']['code']) == (-32602, 'protocol.invalid_arguments')
        err_old = client.response(client.send('case.preview_grid', {
            'config': {'geometry': {'L_dom_m': 0.1, 'H_dom_m': 0.04}, 'solver': {'Nx': 10, 'Ny': 10, 'Nz': 1},
                       'flags': {'port_wall_refine': True}},
        }))['error']
        assert (err_old['code'], err_old['data']['code']) == (-32000, 'input.invalid')
        client.call('sys.shutdown', {})


def test_field_exchange_88_byte_reference_and_error_cases(tmp_path):
    res_path, met_path = _save_reference_pair(tmp_path)
    ex = FieldExchange(tmp_path / 'exchange')
    try:
        assert ex.enabled and len(ex.session_token) == 32
        snap = {'job_id': 'j1', 'route': 'run.full', 'state': 'completed',
                'outputs': {'result': str(res_path), 'metrics': str(met_path)}}
        desc = ex.export_job(snap, expected_result_id='r1')
        assert desc['format'] == BLOCK_FORMAT
        assert desc['byte_length'] == 88
        assert desc['cell_shape'] == [2, 1]
        assert desc['edges'] == [
            {'axis': 'x', 'shape': [3], 'offset_bytes': 0},
            {'axis': 'y', 'shape': [2], 'offset_bytes': 24},
        ]
        assert [f['offset_bytes'] for f in desc['fields']] == [40, 56, 72]
        raw = (ex.session_dir / f"{desc['resource_id']}.bin").read_bytes()
        expected_raw = struct.pack('<11d', 0.0, 0.01, 0.03, 0.0, 0.02, 400.0, 390.0, 300.0, 310.0, 350.0, 348.0)
        assert raw == expected_raw
        assert struct.unpack_from('<d', raw, 80)[0] == 348.0
        assert ex.release(desc['resource_id']) == {'released': True}
        assert not (ex.session_dir / f"{desc['resource_id']}.bin").exists()
        assert ex.release(desc['resource_id']) == {'released': False}

        # Cap enforcement: exact cap succeeds, second concurrent reservation returns block.busy, over cap returns block.too_large.
        small = FieldExchange(tmp_path / 'small_cap', cap_bytes=88)
        try:
            d1 = small.export_job(snap)
            with pytest.raises(ProtocolError) as busy:
                small.export_job(snap)
            assert busy.value.data['code'] == 'block.busy'
            small.release(d1['resource_id'])
        finally:
            small.close()

        tiny = FieldExchange(tmp_path / 'tiny_cap', cap_bytes=80)
        try:
            with pytest.raises(ProtocolError) as big:
                tiny.export_job(snap)
            assert big.value.data['code'] == 'block.too_large'
        finally:
            tiny.close()

        # Identity mismatch & missing field & NaN rejection.
        with pytest.raises(ProtocolError) as mism:
            ex.export_job(snap, expected_result_id='wrong')
        assert mism.value.data['code'] == 'result.identity_mismatch'

        m_dir = tmp_path / 'mism'
        m_dir.mkdir()
        r_m, m_m = _save_reference_pair(m_dir, result_id='r1', metrics_source_id='r2')
        with pytest.raises(ProtocolError) as mism2:
            ex.export_job(dict(snap, outputs={'result': str(r_m), 'metrics': str(m_m)}))
        assert mism2.value.data['code'] == 'result.identity_mismatch'

        n_dir = tmp_path / 'nan'
        n_dir.mkdir()
        r_n, m_n = _save_reference_pair(n_dir, bad_nan=True)
        with pytest.raises(ProtocolError) as nan_err:
            ex.export_job(dict(snap, outputs={'result': str(r_n), 'metrics': str(m_n)}))
        assert nan_err.value.data['code'] == 'result.invalid'

        d_dir = tmp_path / 'drop'
        d_dir.mkdir()
        r_d, m_d = _save_reference_pair(d_dir, drop_ts=True)
        with pytest.raises(ProtocolError) as miss_err:
            ex.export_job(dict(snap, outputs={'result': str(r_d), 'metrics': str(m_d)}))
        assert miss_err.value.data['code'] == 'result.field_missing'

        # Traversal / invalid resource_id rejected with -32602.
        with pytest.raises(ProtocolError) as trav:
            ex.release('../escape')
        assert trav.value.number == -32602
    finally:
        sdir = ex.session_dir
        ex.close()
        assert sdir is not None and not sdir.exists()


def test_async_worker_client_handles_job_events_and_field_block_wire(tmp_path):
    exchange_root = tmp_path / 'exchange'
    out_dir = tmp_path / 'run-out'
    cfg = ComputeConfig.from_json(Path('examples/cases/air_2d.json')).to_dict()
    control = resolve_control(RunControl())
    env = dict(os.environ, TM1_FIELD_EXCHANGE_ROOT=str(exchange_root), PYTHONPATH=str(Path('src').resolve()))
    cmd = [sys.executable, '-B', str(Path('main.py').resolve()), 'worker', '--job-store', str(tmp_path / 'jobs'),
           '--native-library', str(control.native_library)]
    if control.native_table_directory:
        cmd.extend(('--native-table-directory', str(control.native_table_directory)))

    async def scenario():
        seen = []
        client = await WorkerClient.start(cmd, cwd=Path.cwd(), env=env, log=tmp_path / 'worker.stderr.log',
                                          on_event=lambda method, params: seen.append((method, params)))
        try:
            hello = await client.hello()
            token = hello['field_exchange_session']
            assert isinstance(token, str) and len(token) == 32
            assert 'case.preview_grid' in hello['operations']
            assert 'result.export_field_block' in hello['operations']
            assert 'result.release_block' in hello['operations']

            # Submit real 2D air solve and verify unsolicited job.event notifications do NOT break WorkerClient.
            snap = await client.call('job.submit', {
                'route': 'run.full', 'idempotency_key': 'm02-air-2d', 'cpu_limit': 1,
                'args': {'config': cfg, 'output_dir': str(out_dir)},
            })
            job_id = snap['job_id']
            while snap['state'] in ('submitted', 'running'):
                await asyncio.sleep(0.05)
                snap = await client.call('job.status', {'job_id': job_id})
            assert snap['state'] == 'completed', snap
            assert any(m == 'job.event' for m, _ in seen)

            # Export field block over data plane and verify bit-for-bit parity with TM1 readers.
            desc = await client.call('result.export_field_block', {'job_id': job_id})
            assert desc['cell_shape'] == [20, 40]
            block_path = exchange_root / token / f"{desc['resource_id']}.bin"
            raw = block_path.read_bytes()
            assert len(raw) == desc['byte_length']
            result_h5 = Path(snap['outputs']['result'])
            for field_desc in desc['fields']:
                expected = np.ascontiguousarray(load_result_field(result_h5, field_desc['name']).values, dtype='<f8')
                off = field_desc['offset_bytes']
                actual = np.frombuffer(raw, dtype='<f8', count=expected.size, offset=off).reshape(expected.shape)
                np.testing.assert_array_equal(actual, expected)

            rel = await client.call('result.release_block', {'resource_id': desc['resource_id']})
            assert rel == {'released': True}
            assert not block_path.exists()
            return token
        finally:
            await client.close()

    token = asyncio.run(scenario())
    assert not (exchange_root / token).exists()


def test_preview_grid_geometry_diagnostics_and_flags_validation(monkeypatch):
    # Reproduces Astra's High finding: Shanghai 2D L_cell_mm=50.0 (> 42 mm) emits geometry.invalid without TypeError.
    inv_cell_cfg = _shanghai_config(is_3d=False).to_dict()
    inv_cell_cfg['geometry']['L_cell_mm'] = 50.0
    out_inv_cell = preview_grid_config(inv_cell_cfg)
    assert out_inv_cell['actual_shape'] is None
    assert any(e['code'] == 'geometry.invalid' and 'detail' in e['details'] for e in out_inv_cell['errors'])

    # Geometry warning case (e.g. ~2.5 cells across 42 mm domain) emits geometry.warning cleanly.
    warn_cfg = _shanghai_config(is_3d=False).to_dict()
    warn_cfg['geometry']['L_cell_mm'] = 18.0
    out_warn = preview_grid_config(warn_cfg)
    assert out_warn['errors'] == [] and out_warn['actual_shape'] == [84, 24]
    assert any(w['code'] == 'geometry.warning' and 'detail' in w['details'] for w in out_warn['warnings'])

    # Invalid geometry (wall >= cell) returns structured geometry.invalid error.
    inv_cfg = _shanghai_config(is_3d=False).to_dict()
    inv_cfg['geometry']['t_wall_mm'] = 8.0
    out_inv = preview_grid_config(inv_cfg)
    assert out_inv['actual_shape'] is None and any(e['code'] == 'geometry.invalid' for e in out_inv['errors'])

    # Exception branch from validate_geometry also maps cleanly to geometry.invalid.
    import tm1.preprocess.grid_preview as gp_mod
    monkeypatch.setattr(gp_mod, 'validate_geometry', lambda *a, **kw: (_ for _ in ()).throw(ValueError('synthetic geom error')))
    out_exc = preview_grid_config(_shanghai_config(is_3d=False).to_dict())
    assert out_exc['actual_shape'] is None and any(e['code'] == 'geometry.invalid' and e['message'] == 'synthetic geom error' for e in out_exc['errors'])

    # Non-mapping flags rejected before coercion.
    for bad_flags in ([], 123, 'invalid'):
        cfg = _shanghai_config(is_3d=False).to_dict()
        cfg['flags'] = bad_flags
        with pytest.raises(ValueError, match='flags must be a mapping'):
            preview_grid_config(cfg)


def test_field_exchange_edge_mismatch_collision_and_safe_errors(tmp_path, monkeypatch):
    import tm1.applications.worker.field_exchange as fe_mod
    res_path, met_path = _save_reference_pair(tmp_path)
    ex = FieldExchange(tmp_path / 'exchange')
    snap = {'job_id': 'j1', 'route': 'run.full', 'state': 'completed',
            'outputs': {'result': str(res_path), 'metrics': str(met_path)}}
    try:
        # Reject field snapshot whose stored edges differ from header even with same shape & result_id.
        orig_load = fe_mod.load_result_field

        def shifted_edges(path, name):
            sel = orig_load(path, name)
            if name == 'Tb':
                bad_grid = dict(sel.grid, x_edges=np.array([0.0, 0.015, 0.03], dtype=np.float64))
                return replace(sel, grid=bad_grid)
            return sel

        monkeypatch.setattr(fe_mod, 'load_result_field', shifted_edges)
        with pytest.raises(ProtocolError) as edge_err:
            ex.export_job(snap)
        assert edge_err.value.data['code'] == 'result.invalid'
        assert ex._reserved_bytes == 0
        monkeypatch.setattr(fe_mod, 'load_result_field', orig_load)

        # Publication collision must preserve pre-existing file, raise block.io without leaking paths, and release capacity.
        fixed_id = 'a' * 32
        sentinel = ex.session_dir / f'{fixed_id}.bin'
        sentinel.write_bytes(b'keep-me')
        monkeypatch.setattr(fe_mod.secrets, 'token_hex', lambda n: fixed_id)
        with pytest.raises(ProtocolError) as col_err:
            ex.export_job(snap)
        assert col_err.value.data['code'] == 'block.io'
        assert str(ex.session_dir) not in col_err.value.data['message']
        assert sentinel.read_bytes() == b'keep-me'
        assert ex._reserved_bytes == 0

        # Temp-file collision must preserve pre-existing .tmp-* file and release capacity cleanly.
        tmp_id = 'b' * 32
        tmp_sentinel = ex.session_dir / f'.tmp-{tmp_id}.bin'
        tmp_sentinel.write_bytes(b'keep-tmp')
        monkeypatch.setattr(fe_mod.secrets, 'token_hex', lambda n: tmp_id)
        with pytest.raises(ProtocolError) as tmp_col:
            ex.export_job(snap)
        assert tmp_col.value.data['code'] == 'block.io'
        assert tmp_sentinel.read_bytes() == b'keep-tmp'
        assert ex._reserved_bytes == 0

        # Persistent PermissionError on .tmp-* unlink must retain reservation against cap until retry succeeds.
        cap_ex = FieldExchange(tmp_path / 'tmp_fail_cap', cap_bytes=88)
        try:
            orig_unlink = Path.unlink
            block_tmp = {'active': True}

            def flaky_unlink(self, *args, **kwargs):
                if block_tmp['active'] and self.name.startswith('.tmp-'):
                    raise PermissionError('locked temp file')
                return orig_unlink(self, *args, **kwargs)

            monkeypatch.setattr(Path, 'unlink', flaky_unlink)
            ids = iter(['c' * 32, 'd' * 32])
            monkeypatch.setattr(fe_mod.secrets, 'token_hex', lambda n: next(ids))
            with pytest.raises(ProtocolError) as fail_err:
                cap_ex.export_job(snap)
            assert fail_err.value.data['code'] == 'block.io'
            assert cap_ex._reserved_bytes == 88
            # Next export cannot bypass the 88-byte cap while stuck .tmp-* remains.
            with pytest.raises(ProtocolError) as busy_err:
                cap_ex.export_job(snap)
            assert busy_err.value.data['code'] == 'block.busy'
            # Once lock clears, retry reclaims the stuck temp file and allows export to succeed.
            block_tmp['active'] = False
            desc = cap_ex.export_job(snap)
            assert desc['byte_length'] == 88
            cap_ex.release(desc['resource_id'])
            assert cap_ex._reserved_bytes == 0
        finally:
            cap_ex.close()
    finally:
        ex.close()

