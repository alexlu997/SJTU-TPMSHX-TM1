from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.field_exchange import FieldExchange
from tm1.applications.worker.surface_mesh import (
    FORMAT as MESH_FORMAT,
    GeometryCache,
    export_lattice_mesh,
    export_surface_mesh,
)
from tm1.file_io.result_io import load_result_design_field, load_result_field, load_result_header
from tm1.postprocess.lattice_mesh import (
    GradedCellUnsupportedError,
    MeshLimitError,
    extract_lattice_mesh_native,
    extract_lattice_mesh_vtk_reference,
    trilinear_sample_cell_field,
    trilinear_sample_grid,
)

from .client import HELLO, worker

_CASES_DIR = Path(__file__).resolve().parents[3] / 'examples' / 'cases'


def _load_case(name: str) -> dict:
    return json.loads((_CASES_DIR / name).read_text(encoding='utf-8'))


def _unpack_mesh_bytes(raw: bytes, desc: dict) -> dict[str, np.ndarray]:
    assert len(raw) == desc['byte_length']
    out: dict[str, np.ndarray] = {}
    for name, spec in desc['arrays'].items():
        dtype = np.dtype('<f4' if spec['dtype'] == 'float32-le' else '<u4')
        start = spec['offset_bytes']
        end = start + spec['byte_length']
        arr = np.frombuffer(raw[start:end], dtype=dtype).reshape(tuple(spec['shape']))
        out[name] = arr
    return out


def _triangle_area_m2(positions: np.ndarray, indices: np.ndarray) -> float:
    if indices.shape[0] == 0:
        return 0.0
    p = positions.astype(np.float64)
    v0 = p[indices[:, 0]]
    v1 = p[indices[:, 1]]
    v2 = p[indices[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    return float(0.5 * np.linalg.norm(cr, axis=1).sum())


def test_trilinear_samplers_match_scipy_nonuniform():
    scipy_interp = pytest.importorskip('scipy.interpolate')
    rng = np.random.default_rng(42)
    dx = np.array([0.001, 0.0025, 0.0015, 0.003, 0.002], dtype=np.float64)
    dy = np.array([0.002, 0.001, 0.004, 0.0015], dtype=np.float64)
    dz = np.array([0.0015, 0.003, 0.002], dtype=np.float64)
    edges = [np.r_[0.0, np.cumsum(w)] for w in (dx, dy, dz)]
    centers = tuple(0.5 * (e[:-1] + e[1:]) for e in edges)
    values = 300.0 + 40.0 * rng.random((dx.size, dy.size, dz.size))

    # Include points outside the outermost cell centers to verify boundary clamping.
    pts = np.column_stack([
        rng.uniform(-0.001, edges[0][-1] + 0.001, 500),
        rng.uniform(-0.001, edges[1][-1] + 0.001, 500),
        rng.uniform(-0.001, edges[2][-1] + 0.001, 500),
    ])
    clipped = np.column_stack([np.clip(pts[:, d], centers[d][0], centers[d][-1]) for d in range(3)])
    ref = scipy_interp.RegularGridInterpolator(centers, values)(clipped)
    got = trilinear_sample_cell_field(values, centers, pts)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    axes = tuple(np.linspace(0.0, e[-1], n) for e, n in zip(edges, (11, 9, 7)))
    got_grid = trilinear_sample_grid(values, centers, axes)
    mesh_pts = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    ref_grid = trilinear_sample_cell_field(values, centers, mesh_pts).reshape(11, 9, 7)
    np.testing.assert_allclose(got_grid, ref_grid, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('topology', ('Gyroid', 'Diamond'))
@pytest.mark.parametrize('phase', ('A', 'B', 'S'))
def test_native_lattice_matches_vtk_golden_reference(topology: str, phase: str):
    pytest.importorskip('pyvista')
    domain_m = (0.014, 0.010, 0.008)
    native = extract_lattice_mesh_native(
        topology=topology, domain_m=domain_m, L_mm=7.0, t_mm=0.6, delta=0.1,
        phase=phase, detail='medium',
    )
    vtk_ref = extract_lattice_mesh_vtk_reference(
        topology=topology, domain_m=domain_m, L_mm=7.0, t_mm=0.6, delta=0.1,
        phase=phase, detail='medium',
    )
    assert native.vertex_count > 0 and native.triangle_count > 0
    assert native.bounds_m is not None and vtk_ref['bounds_m'] is not None
    np.testing.assert_allclose(native.bounds_m[0], vtk_ref['bounds_m'][0], atol=2e-5)
    np.testing.assert_allclose(native.bounds_m[1], vtk_ref['bounds_m'][1], atol=2e-5)

    native_area = _triangle_area_m2(native.positions, native.indices)
    vtk_area = vtk_ref['area_m2']
    rel_diff = abs(native_area - vtk_area) / max(vtk_area, 1e-12)
    assert rel_diff < 0.02, f'{topology}/{phase} area diff {rel_diff:.4f}'

    # Verify outward unit normals and valid 0-based indices.
    nlen = np.linalg.norm(native.normals.astype(np.float64), axis=1)
    assert np.all(np.isfinite(native.positions))
    assert np.all(np.isfinite(native.normals))
    assert np.all((nlen >= 0.999) & (nlen <= 1.001))
    assert int(native.indices.max()) < native.vertex_count


def test_native_lattice_rejects_graded_l_and_caps():
    graded_l = np.full((4, 3, 2), 7.0)
    graded_l[0, 0, 0] = 6.5
    with pytest.raises(GradedCellUnsupportedError):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.01, 0.01, 0.01),
            L_mm=graded_l, t_mm=0.5, phase='S', detail='low',
        )
    with pytest.raises(MeshLimitError):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.01, 0.01, 0.01),
            L_mm=5.0, t_mm=0.5, phase='S', detail='low',
            max_sample_points=10,
        )


def test_setup_lattice_mesh_rpc_validation_and_empty_phase(tmp_path):
    exchange = FieldExchange(tmp_path / 'exchange')
    cache = GeometryCache()
    try:
        air3d = _load_case('air_3d.json')
        for topology in ('Gyroid', 'Diamond'):
            cfg = json.loads(json.dumps(air3d))
            cfg['geometry']['tpms'] = topology
            desc = export_lattice_mesh(exchange, cache, config=cfg, phase='S', detail='low')
            assert desc['format'] == MESH_FORMAT
            assert desc['source'] == 'config'
            assert desc['topology'] == topology
            assert desc['phase'] == 'S'
            assert desc['phase_rule'] == '|φ| ≤ C'
            assert desc['field'] is None and desc['unit'] is None
            assert 'scalars' not in desc['arrays']
            assert desc['resource_id'] is not None
            raw = (exchange.session_dir / f"{desc['resource_id']}.bin").read_bytes()
            arrs = _unpack_mesh_bytes(raw, desc)
            assert arrs['positions'].shape == (desc['vertex_count'], 3)
            assert arrs['normals'].shape == (desc['vertex_count'], 3)
            assert arrs['indices'].shape == (desc['triangle_count'], 3)
            assert exchange.release(desc['resource_id']) == {'released': True}

        # Empty phase returns resource_id=None and byte_length=0 without writing a file.
        empty_cfg = json.loads(json.dumps(air3d))
        empty_cfg['geometry']['delta_levelset'] = 10.0
        empty_desc = export_lattice_mesh(exchange, cache, config=empty_cfg, phase='B', detail='low')
        assert empty_desc['vertex_count'] == 0 and empty_desc['triangle_count'] == 0
        assert empty_desc['byte_length'] == 0 and empty_desc['resource_id'] is None
        assert empty_desc['bounds_m'] is None

        # 2D config rejected with geometry.not_3d.
        air2d = _load_case('air_2d.json')
        with pytest.raises(ProtocolError) as exc_2d:
            export_lattice_mesh(exchange, cache, config=air2d, phase='S', detail='low')
        assert exc_2d.value.data['code'] == 'geometry.not_3d'

        # Obsolete wall-refinement flag rejected cleanly.
        bad_cfg = json.loads(json.dumps(air3d))
        bad_cfg.setdefault('flags', {})['wall_refine_3d'] = False
        with pytest.raises(ProtocolError) as exc_old:
            export_lattice_mesh(exchange, cache, config=bad_cfg, phase='S', detail='low')
        assert exc_old.value.data['code'] == 'geometry.invalid'
    finally:
        exchange.close()


def test_worker_result_surface_mesh_end_to_end_and_cache(tmp_path):
    exchange_root = tmp_path / 'exchange'
    air3d = _load_case('air_3d.json')
    air3d['geometry']['tpms'] = 'Diamond'
    air3d['solver'] = {'Nx': 6, 'Ny': 5, 'Nz': 4}
    out_dir = tmp_path / 'run_diamond_3d'
    env = {**os.environ, 'TM1_FIELD_EXCHANGE_ROOT': str(exchange_root)}

    with worker(tmp_path, env=env) as client:
        hello = client.call('protocol.hello', HELLO)
        assert 'geometry.export_lattice_mesh' in hello['operations']
        assert 'result.export_surface_mesh' in hello['operations']
        session_dir = exchange_root / hello['field_exchange_session']

        # Unknown parameter strictly rejected (-32602).
        ident = client.send('geometry.export_lattice_mesh', {'config': air3d, 'phase': 'S', 'bogus': 1})
        err_msg = client.response(ident)
        assert err_msg['error']['code'] == -32602

        # Setup preview over real Worker RPC.
        preview_desc = client.call('geometry.export_lattice_mesh', {'config': air3d, 'phase': 'S', 'detail': 'low'})
        assert preview_desc['topology'] == 'Diamond'
        assert (session_dir / f"{preview_desc['resource_id']}.bin").is_file()
        assert client.call('result.release_block', {'resource_id': preview_desc['resource_id']}) == {'released': True}

        # Submit real Diamond 3D solve.
        submitted = client.call('job.submit', {
            'route': 'run.full',
            'idempotency_key': 'm03-diamond-3d',
            'cpu_limit': 1,
            'args': {'config': air3d, 'output_dir': str(out_dir)},
        })
        job_id = submitted['job_id']
        st = client.wait_state(job_id, ('completed', 'failed', 'cancelled'), timeout=60)
        assert st['state'] == 'completed', st

        # Export field block and surface mesh concurrently (both share 128 MiB session, independent handles).
        fb_desc = client.call('result.export_field_block', {'job_id': job_id})
        result_id = fb_desc['result_id']

        mesh_ts = client.call('result.export_surface_mesh', {
            'job_id': job_id, 'expected_result_id': result_id,
            'phase': 'S', 'field': 'Ts', 'detail': 'low',
        })
        assert mesh_ts['format'] == MESH_FORMAT
        assert mesh_ts['source'] == 'result'
        assert mesh_ts['topology'] == 'Diamond'
        assert mesh_ts['result_id'] == result_id
        assert mesh_ts['field'] == 'Ts' and mesh_ts['unit'] == 'K'

        raw_ts = (session_dir / f"{mesh_ts['resource_id']}.bin").read_bytes()
        arrs_ts = _unpack_mesh_bytes(raw_ts, mesh_ts)

        # Verify sampled vertex scalars match direct HDF5 + trilinear_sample_cell_field exactly.
        result_path = Path(st['outputs']['result'])
        header = load_result_header(result_path, include_model_parameters=False)
        ts_sel = load_result_field(result_path, 'Ts')
        centers = tuple(
            0.5 * (np.asarray(header.grid[ax + '_edges'])[:-1] + np.asarray(header.grid[ax + '_edges'])[1:])
            for ax in ('x', 'y', 'z')
        )
        expected_scalars = trilinear_sample_cell_field(ts_sel.values, centers, arrs_ts['positions']).astype(np.float32)
        np.testing.assert_array_equal(arrs_ts['scalars'], expected_scalars)

        # Switching field on same phase hits GeometryCache (identical positions/normals/indices) and keeps field block alive!
        mesh_ta = client.call('result.export_surface_mesh', {
            'job_id': job_id, 'expected_result_id': result_id,
            'phase': 'S', 'field': 'Ta', 'detail': 'low',
        })
        raw_ta = (session_dir / f"{mesh_ta['resource_id']}.bin").read_bytes()
        arrs_ta = _unpack_mesh_bytes(raw_ta, mesh_ta)
        np.testing.assert_array_equal(arrs_ta['positions'], arrs_ts['positions'])
        np.testing.assert_array_equal(arrs_ta['indices'], arrs_ts['indices'])
        assert not np.array_equal(arrs_ta['scalars'], arrs_ts['scalars'])

        # Wrong expected_result_id rejected with result.identity_mismatch.
        ident_bad = client.send('result.export_surface_mesh', {
            'job_id': job_id, 'expected_result_id': 'wrong-id',
            'phase': 'S', 'field': 'Ts', 'detail': 'low',
        })
        reply = client.response(ident_bad)
        assert reply['error']['data']['code'] == 'result.identity_mismatch'

        # Releasing meshes leaves field block intact until released.
        assert client.call('result.release_block', {'resource_id': mesh_ts['resource_id']}) == {'released': True}
        assert client.call('result.release_block', {'resource_id': mesh_ta['resource_id']}) == {'released': True}
        assert (session_dir / f"{fb_desc['resource_id']}.bin").is_file()
        assert client.call('result.release_block', {'resource_id': fb_desc['resource_id']}) == {'released': True}


def test_surface_mesh_cache_hits_and_quota_enforcement(tmp_path):
    exchange = FieldExchange(tmp_path / 'exchange', cap_bytes=4 * 1024 * 1024)
    cache = GeometryCache(limit_bytes=16 * 1024 * 1024)
    try:
        air3d = _load_case('air_3d.json')
        d1 = export_lattice_mesh(exchange, cache, config=air3d, phase='A', detail='low')
        assert cache.misses == 1 and cache.hits == 0
        # Export again -> geometry cache hit!
        d2 = export_lattice_mesh(exchange, cache, config=air3d, phase='A', detail='low')
        assert cache.hits == 1
        assert exchange.release(d1['resource_id']) == {'released': True}
        assert exchange.release(d2['resource_id']) == {'released': True}

        # Tiny session cap rejects oversized mesh with mesh.too_large without leaking reservation.
        tiny = FieldExchange(tmp_path / 'tiny', cap_bytes=64)
        try:
            with pytest.raises(ProtocolError) as exc_big:
                export_lattice_mesh(tiny, cache, config=air3d, phase='S', detail='low')
            assert exc_big.value.data['code'] == 'mesh.too_large'
            assert tiny._reserved_bytes == 0
        finally:
            tiny.close()

        # Simulate unlink failure on temp cleanup -> capacity stays held until retry succeeds.
        orig_unlink = Path.unlink
        def _fail_tmp_unlink(self_path, *args, **kwargs):
            if self_path.name.startswith('.tmp-'):
                raise PermissionError('locked temp')
            return orig_unlink(self_path, *args, **kwargs)

        with patch('os.link', side_effect=OSError('link fail')), \
             patch.object(Path, 'unlink', _fail_tmp_unlink):
            with pytest.raises(ProtocolError) as exc_io:
                export_lattice_mesh(exchange, cache, config=air3d, phase='B', detail='low')
            assert exc_io.value.data['code'] == 'block.io'
        assert exchange._reserved_bytes > 0
        # Once unlocked, next reservation retries and frees the stuck reservation.
        d3 = export_lattice_mesh(exchange, cache, config=air3d, phase='B', detail='low')
        assert exchange.release(d3['resource_id']) == {'released': True}
        assert exchange._reserved_bytes == 0
    finally:
        exchange.close()


def test_result_surface_mesh_rejects_2d_and_graded_l(tmp_path):
    exchange = FieldExchange(tmp_path / 'exchange')
    cache = GeometryCache()
    try:
        from tm1.compute import compute
        from tm1.data_types.compute_config import ComputeConfig
        from tm1.file_io.metrics_io import save_metrics
        from tm1.file_io.result_io import save_result

        air2d = _load_case('air_2d.json')
        air2d['solver'] = {'Nx': 8, 'Ny': 6, 'Nz': 1}
        _, res2d, met2d = compute(ComputeConfig.from_dict(air2d))
        r2_path, m2_path = tmp_path / 'r2.h5', tmp_path / 'm2.json'
        save_result(res2d, r2_path)
        save_metrics(met2d, m2_path)
        snap2d = {
            'job_id': 'j2d', 'route': 'run.full', 'state': 'completed',
            'outputs': {'result': str(r2_path), 'metrics': str(m2_path)},
        }
        with pytest.raises(ProtocolError) as exc_2d:
            export_surface_mesh(
                exchange, cache, job_snapshot=snap2d,
                expected_result_id=str(res2d.result_id), phase='S', field='Ts', detail='low',
            )
        assert exc_2d.value.data['code'] == 'geometry.not_3d'

        # Graded L_field_m on a saved 3D result -> geometry.graded_l_unsupported.
        air3d = _load_case('air_3d.json')
        air3d['solver'] = {'Nx': 5, 'Ny': 4, 'Nz': 3}
        _, res3d, met3d = compute(ComputeConfig.from_dict(air3d))
        r3_path, m3_path = tmp_path / 'r3.h5', tmp_path / 'm3.json'
        save_result(res3d, r3_path)
        save_metrics(met3d, m3_path)
        snap3d = {
            'job_id': 'j3d', 'route': 'run.full', 'state': 'completed',
            'outputs': {'result': str(r3_path), 'metrics': str(m3_path)},
        }
        orig_design = load_result_design_field
        def _graded_l_loader(path, field_name):
            sel = orig_design(path, field_name)
            if field_name == 'L_field_m':
                vals = sel.values.copy()
                vals[0, 0, 0] *= 0.9
                return type(sel)(**{**sel.__dict__, 'values': vals})
            return sel

        with patch('tm1.applications.worker.surface_mesh.load_result_design_field', side_effect=_graded_l_loader):
            with pytest.raises(ProtocolError) as exc_graded:
                export_surface_mesh(
                    exchange, cache, job_snapshot=snap3d,
                    expected_result_id=str(res3d.result_id), phase='S', field='Ts', detail='low',
                )
            assert exc_graded.value.data['code'] == 'geometry.graded_l_unsupported'

        # M2: negative t_field_m on any source cell -> result.invalid (never masked by interpolation).
        def _neg_t_loader(path, field_name):
            sel = orig_design(path, field_name)
            if field_name == 't_field_m':
                vals = sel.values.copy()
                vals[2, 2, 1] = -1e-6
                return type(sel)(**{**sel.__dict__, 'values': vals})
            return sel

        with patch('tm1.applications.worker.surface_mesh.load_result_design_field', side_effect=_neg_t_loader):
            with pytest.raises(ProtocolError) as exc_negt:
                export_surface_mesh(
                    exchange, cache, job_snapshot=snap3d,
                    expected_result_id=str(res3d.result_id), phase='S', field='Ts', detail='low',
                )
            assert exc_negt.value.data['code'] == 'result.invalid'

        # M2: missing delta_levelset -> result.invalid.
        orig_header = load_result_header
        def _no_delta_header(path, **kwargs):
            hdr = orig_header(path, **kwargs)
            meta = dict(hdr.metadata)
            params = {k: v for k, v in meta['parameters'].items() if k != 'delta_levelset'}
            meta['parameters'] = params
            return type(hdr)(**{**hdr.__dict__, 'metadata': meta})

        with patch('tm1.applications.worker.surface_mesh.load_result_header', side_effect=_no_delta_header):
            with pytest.raises(ProtocolError) as exc_nodelta:
                export_surface_mesh(
                    exchange, cache, job_snapshot=snap3d,
                    expected_result_id=str(res3d.result_id), phase='S', field='Ts', detail='low',
                )
            assert exc_nodelta.value.data['code'] == 'result.invalid'

        # M3: finite float64 Ts that overflows float32 -> result.invalid with zero stranded quota/files.
        orig_field = load_result_field
        def _overflow_ts(path, field_name):
            sel = orig_field(path, field_name)
            vals = np.full_like(sel.values, 1e45)
            return type(sel)(**{**sel.__dict__, 'values': vals})

        with patch('tm1.applications.worker.surface_mesh.load_result_field', side_effect=_overflow_ts):
            with pytest.raises(ProtocolError) as exc_f32:
                export_surface_mesh(
                    exchange, cache, job_snapshot=snap3d,
                    expected_result_id=str(res3d.result_id), phase='S', field='Ts', detail='low',
                )
            assert exc_f32.value.data['code'] == 'result.invalid'
        assert exchange._reserved_bytes == 0
        assert [p.name for p in exchange.session_dir.iterdir() if p.suffix == '.bin'] == []
    finally:
        exchange.close()


def test_review_regressions_h1_m1_m3_m4_m5_l1_l3(tmp_path):
    from collections import Counter
    import math
    from tm1.physical_models.tpms_geometry import _C_from_tL
    from tm1.postprocess.lattice_mesh import _contraction_order

    # H1: contraction order bounds peak intermediate size <= max(src, dst) for (2, 1000, 1000) -> (313, 73, 73).
    src, dst = (2, 1000, 1000), (313, 73, 73)
    cur = list(src)
    peak = math.prod(cur)
    for ax in _contraction_order(src, dst):
        cur[ax] = dst[ax]
        peak = max(peak, math.prod(cur))
    assert peak <= max(math.prod(src), math.prod(dst))

    # H1: all 8 up/down sampling axis combinations match point trilinear sampler exactly.
    rng = np.random.default_rng(7)
    for dst_shape in (
        (3, 3, 3), (7, 3, 3), (3, 7, 3), (3, 3, 7),
        (7, 7, 3), (7, 3, 7), (3, 7, 7), (7, 7, 7),
    ):
        centers = tuple(np.linspace(0.001, 0.009, 5) for _ in range(3))
        values = rng.uniform(0.3, 0.7, (5, 5, 5))
        axes = tuple(np.linspace(0.0, 0.01, n) for n in dst_shape)
        got = trilinear_sample_grid(values, centers, axes)
        pts = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
        ref = trilinear_sample_cell_field(values, centers, pts).reshape(dst_shape)
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    # M1: exact and near-exact level hits (medium and long-axis high) have 0 unpaired edges and 0 zero-area float32 triangles.
    m1_cases = [
        ((0.012, 0.009, 0.007), 6.0, 0.4, 'medium'),
        ((0.156, 0.006, 0.006), 6.0, 0.4, 'high'),
        ((0.182, 0.007, 0.007), 7.0, 0.6, 'high'),
    ]
    for dom, L_mm, t_mm, det in m1_cases:
        for topo in ('Gyroid', 'Diamond'):
            c_val = float(_C_from_tL(topo, t_mm / L_mm))
            for offset in (0.0, 1e-7):
                mesh = extract_lattice_mesh_native(
                    topology=topo, domain_m=dom, L_mm=L_mm, t_mm=t_mm,
                    phase='S', detail=det, delta=c_val + offset,
                )
                pos = mesh.positions
                idx = mesh.indices
                _, inv = np.unique(pos, axis=0, return_inverse=True)
                wf = inv[idx]
                edges = Counter()
                for a, b, c in wf:
                    for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                        edges[(min(u, v), max(u, v))] += 1
                assert sum(1 for cnt in edges.values() if cnt != 2) == 0, (topo, det, dom, offset)
                p64 = pos.astype(np.float64)
                areas = 0.5 * np.linalg.norm(np.cross(p64[idx[:, 1]] - p64[idx[:, 0]], p64[idx[:, 2]] - p64[idx[:, 0]]), axis=1)
                assert int(np.sum(areas <= 0.0)) == 0, (topo, det, dom, offset)

    # M4: empty meshes never accumulate in GeometryCache even when limit_bytes == 0.
    empty_cache = GeometryCache(limit_bytes=0)
    exchange = FieldExchange(tmp_path / 'exchange')
    try:
        air3d = _load_case('air_3d.json')
        for delta_val in range(10, 20):
            cfg = json.loads(json.dumps(air3d))
            cfg['geometry']['delta_levelset'] = float(delta_val)
            d = export_lattice_mesh(exchange, empty_cache, config=cfg, phase='B', detail='low')
            assert d['vertex_count'] == 0 and d['resource_id'] is None
        assert len(empty_cache._entries) == 0 and empty_cache.size_bytes == 0

        # M3: huge float32-overflowing config rejected with zero files & zero quota.
        huge = json.loads(json.dumps(air3d))
        huge['solver'] = {'Nx': 4, 'Ny': 4, 'Nz': 2}
        huge['geometry'].update(L_dom_m=1e40, H_dom_m=1e40, Lz_m=1e40, L_cell_mm=1e43, t_wall_mm=1e42)
        with pytest.raises(ProtocolError) as exc_huge:
            export_lattice_mesh(exchange, empty_cache, config=huge, phase='S', detail='low')
        assert exc_huge.value.data['code'] == 'geometry.invalid'
        assert exchange._reserved_bytes == 0

        # L1: secrets.token_hex failure leaks 0 reserved bytes.
        with patch('tm1.applications.worker.field_exchange.secrets.token_hex', side_effect=OSError('rng fail')):
            with pytest.raises(OSError):
                exchange.publish_binary(lambda s: 0, 16)
        assert exchange._reserved_bytes == 0
    finally:
        exchange.close()

    # L3: non-integral explicit sample_shape rejected.
    with pytest.raises(ValueError):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.01, 0.01, 0.01), L_mm=5.0, t_mm=0.5,
            phase='S', sample_shape=(10.5, 10, 10),
        )

    # M5: malformed configs & sample ratio overflow return structured RPC errors (never internal.error).
    exchange_root = tmp_path / 'rpc_exchange'
    env = {**os.environ, 'TM1_FIELD_EXCHANGE_ROOT': str(exchange_root)}
    with worker(tmp_path / 'rpc_store', env=env) as client:
        client.call('protocol.hello', HELLO)
        for bad_cfg, expected_code in (
            ({'solver': 5}, 'geometry.invalid'),
            ({'geometry': {'bad': 1}}, 'geometry.invalid'),
            ({'solver': {'Nx': 4, 'Ny': 4, 'Nz': 2}, 'geometry': {'L_dom_m': 1e308, 'H_dom_m': 0.01, 'Lz_m': 0.005, 'L_cell_mm': 5.0, 't_wall_mm': 0.5}}, 'geometry.invalid'),
            ({'solver': {'Nx': 4, 'Ny': 4, 'Nz': 2}, 'geometry': {'L_dom_m': 1e30, 'H_dom_m': 0.01, 'Lz_m': 0.005, 'L_cell_mm': 1e-300, 't_wall_mm': 1e-301}}, 'mesh.too_large'),
        ):
            ident = client.send('geometry.export_lattice_mesh', {'config': bad_cfg, 'phase': 'S', 'detail': 'low'})
            reply = client.response(ident)
            assert reply['error']['code'] == -32000
            assert reply['error']['data']['code'] == expected_code
