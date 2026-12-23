"""Compare saved runs and the actual WebView wire digest with independent API runs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tests.python.worker.client import HELLO, worker
from tests.python.worker.test_m02_contracts import _shanghai_config
from tm1.applications.worker.job_store import TERMINAL
from tm1.compute import compute
from tm1.cpp_interface import _native_geometry
from tm1.file_io.config_io import load_config
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.result_io import load_result
from tm1.postprocess.lattice_mesh import extract_lattice_mesh_native, trilinear_sample_cell_field
from tm1.run_control.module_ports import RunControl

DESKTOP = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('TM1_ROOT', DESKTOP.parent))
NATIVE = os.environ['TPMSHX_NATIVE_SOLVER_EXTENSION']
TABLES = DESKTOP / 'tmp' / 'empty-tables'
TABLES.mkdir(parents=True, exist_ok=True)
SHAPES = ((20, 40), (8, 6, 4), (84, 24), (92, 14, 10), (8, 6, 4))


def reference(i):
    if i == 4:
        cfg = reference(1)
        cfg.geometry.tpms = 'Diamond'
        cfg.fluid_A.T_in_K = 420.125
        cfg.fluid_B.T_in_K = 320.375
        return cfg
    if i < 2:
        return load_config(ROOT / f'examples/cases/air_{i+2}d.json')
    return _shanghai_config(is_3d=i == 3)


def verify(folder, i, wire=None):
    control = RunControl(cpu_threads=1, native_library=NATIVE, native_table_directory=str(TABLES))
    cfg = reference(i)
    _, direct, metrics = compute(cfg, case_id='reference', control=control)
    saved = load_result(folder / 'results.h5')
    report = load_metrics(folder / 'metrics.json')
    assert saved.result_id == report.source_result_id
    assert saved.fields['Ta'].shape == SHAPES[i]
    assert direct.run_status == saved.run_status
    assert metrics.metrics == report.metrics
    design = metrics.qualification['design']
    assert design == report.qualification['design']
    assert direct.fields.keys() == saved.fields.keys()
    for k in direct.fields:
        np.testing.assert_array_equal(saved.fields[k], direct.fields[k], err_msg=k)
    assert direct.grid.keys() == saved.grid.keys()
    for name, value in direct.grid.items():
        np.testing.assert_equal(value, saved.grid[name], err_msg=name)
    expected_design = direct.metadata.get('design_fields', {})
    actual_design = saved.metadata.get('design_fields', {})
    assert expected_design.keys() == actual_design.keys()
    for name, value in expected_design.items():
        np.testing.assert_array_equal(value, actual_design[name], err_msg=name)
    arrays = []
    for axis in direct.grid['axis_order']:
        edges = direct.grid[axis + '_edges']
        np.testing.assert_array_equal(edges, saved.grid[axis + '_edges'])
        arrays.append(edges)
    arrays.extend(direct.fields[k] for k in ('Ta', 'Tb', 'Ts'))
    digest = hashlib.sha256(b''.join(np.asarray(a, dtype='<f8').tobytes(order='C') for a in arrays)).hexdigest()
    if i in (2, 3):
        assert digest == {2: 'e9edc57dee38cdfdf2e1d0d0af31b4000fa72963996c5ffde40ae59285eab4ab',
                          3: 'f8a7e141645b6a3944e1caf68f24b651e8a6ff26681e83b1040a077ef7facd34'}[i]
    if wire is not None:
        assert wire['inletsK'] == [cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K]
        assert set(wire['metrics']) == {'Q', 'T_out_A', 'T_out_B', 'dP_A', 'dP_B', 'energy_imbalance_rel'}
        desc = wire['descriptor']
        assert tuple(desc['cell_shape']) == SHAPES[i] and desc['result_id'] == saved.result_id
        assert wire['sha256'] == digest, (i, wire['sha256'], digest)
        assert wire['status'] == design['status'] and wire['requirements'] == design['requirements']
        assert wire['converged'] == bool(direct.run_status['converged'])
        for name, m in wire['metrics'].items():
            v = metrics.metrics[name]
            assert m == dict(value=v.value, status=v.status, unit=v.spec.unit), name
    assert not any(TABLES.iterdir())
    print(SHAPES[i], 'fields:', len(saved.fields), 'metrics:', len(metrics.metrics), 'wire:', digest,
          'Q:', metrics.metrics['Q'].value, 'design:', design['status'], flush=True)
    return saved, dict(fields=len(saved.fields), design_fields=len(actual_design), metrics=len(metrics.metrics),
                       qualification=design['status'], digest=digest, converged=direct.run_status['converged'])


def compare_sampler(edges, fields, points):
    centers = tuple(.5 * (a[1:] + a[:-1]) for a in edges)
    positions = np.asarray(points, dtype='<f4')
    payload = [[a.tolist() for a in edges], [a.ravel().tolist() for a in fields], positions.ravel().tolist()]
    script = """
    import {readFileSync} from 'node:fs'
    import {trilinearSampleCellField} from './frontend/recolor.ts'
    const [edges,fields,points]=JSON.parse(readFileSync(0,'utf8'))
    for(const field of fields){
      const out=trilinearSampleCellField(new Float64Array(field),edges.map(a=>new Float64Array(a)),new Float32Array(points))
      process.stdout.write(Buffer.from(out.buffer))
    }
    """
    raw = subprocess.check_output(['node', '--experimental-strip-types', '--input-type=module', '-e', script],
                                  input=json.dumps(payload).encode(), cwd=DESKTOP, timeout=30)
    expected = [trilinear_sample_cell_field(a, centers, positions) for a in fields]
    np.testing.assert_array_equal(np.frombuffer(raw, '<f4'), np.asarray(expected, dtype='<f4').ravel())


def test_section_levels():
    rows = [[topology, cell, wall] for topology in ('Gyroid', 'Diamond')
            for cell, wall in [(7, .6), (6.75, .431), (4.25, 1.1)]]
    script = """
    import {readFileSync} from 'node:fs'
    import {levels} from './frontend/sections.ts'
    console.log(JSON.stringify(JSON.parse(readFileSync(0,'utf8')).map(row=>levels(...row))))
    """
    raw = subprocess.check_output(['node', '--experimental-strip-types', '--input-type=module', '-e', script],
                                  input=json.dumps(rows).encode(), cwd=DESKTOP, timeout=30)
    for (topology, cell, wall), pair in zip(rows, json.loads(raw), strict=True):
        c = float(_native_geometry.threshold(topology, wall / cell))
        np.testing.assert_allclose(pair, [-c, c], rtol=2e-15, atol=0)


def test_nonuniform_recolor():
    edges = [np.array(a) for a in ([0, .125, .5, 1], [0, .25, 1], [0, .75, 1])]
    points = [[.3125, .125, .875], [.3, .5, .67], [-1, 2, 0], [1, .625, .375], [.01, .25, .99]]
    values = np.random.default_rng(42).uniform(280, 380, (3, 2, 2))
    compare_sampler(edges, [values], points)
    compare_sampler([*edges[:2], np.array([0., 1.])], [values[:, :, :1]], points)


@pytest.mark.parametrize('i', range(len(SHAPES)))
def test_pipeline(tmp_path, i):
    request = reference(i).to_dict()
    with worker(tmp_path / 'jobs', native_library=NATIVE, native_table_directory=TABLES) as client:
        assert 'result.export_field_block' in client.call('protocol.hello', HELLO)['operations']
        preview = client.call('case.preview_grid', {'config': request})
        assert tuple(preview['actual_shape']) == SHAPES[i]
        job = client.call('job.submit', dict(route='run.full', cpu_limit=1, idempotency_key='test',
            args=dict(config=request, output_dir=str(tmp_path / 'run'), checkpoint_interval_s=60)))
        job = client.wait_state(job['job_id'], TERMINAL)
        assert job['state'] == 'completed', job
    saved, _ = verify(tmp_path / 'run', i)
    if i == 3:
        edges = [saved.grid[ax + '_edges'] for ax in 'xyz']
        points = np.random.default_rng(42).random((4096, 3)) * [a[-1] for a in edges]
        compare_sampler(edges, [saved.fields[k] for k in ('Ta', 'Tb', 'Ts')], points)


def check_clip_ray(mesh, front, clip, domain):
    # Along the isometric ray (-1, 1, -1), x+y and z+y are constant.
    origin = np.array(front['world'])
    vertices = mesh.positions.astype(np.float64)
    uv = vertices[:, [0, 2]] + vertices[:, 1:2] - (origin[[0, 2]] + origin[1])
    triangles = uv[mesh.indices]
    candidates = ((triangles.min(axis=1) <= 0) & (triangles.max(axis=1) >= 0)).all(axis=1)
    ids = mesh.indices[candidates]
    a, b, c = uv[ids].transpose(1, 0, 2)

    def det(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    areas = np.column_stack([det(b, c), det(c, a), det(a, b)])
    total = areas.sum(axis=1)
    hit = ((areas >= 0).all(axis=1) | (areas <= 0).all(axis=1)) & (total != 0)
    weights = areas[hit] / total[hit, None]
    points = np.einsum('ij,ijk->ik', weights, vertices[ids[hit]])
    np.testing.assert_allclose(points[points[:, 1].argmin()], origin, rtol=0, atol=1e-12)
    assert origin[1] < clip['threshold']
    retained = np.flatnonzero(points[:, 1].astype(np.float32) >= clip['threshold'])
    nearest = retained[points[retained, 1].argmin()]
    np.testing.assert_allclose(points[nearest], clip['back']['world'], rtol=0, atol=1e-12)
    v0, v1, v2 = vertices[ids[hit][nearest]]
    assert np.cross(v1 - v0, v2 - v0) @ [-1, 1, -1] > 0  # Back face.
    limit = np.float32(.08 * domain[0])
    assert np.float32(clip['tipProbe']['world'][0]) <= limit < points[:, 0].astype(np.float32).min()


def check_mesh(shot, cfg, topology, phase, saved=None, field=None, probe=None, clip=None):
    transfer = shot['transfers']
    desc = transfer['descriptor']
    assert desc['format'] == 'tm1.surface-mesh/0' and desc['topology'] == topology
    assert desc['phase'] == phase and desc['detail'] == 'low'
    assert shot['occupied'] > 100 and shot['geometries'] == 3 and shot['textures'] == int(saved is not None)
    if saved is None:
        assert desc['source'] == 'config' and desc['field'] is field is None
        g = cfg.geometry
        domain = (g.L_dom_m, g.H_dom_m, g.Lz_m)
        cell, wall, delta = g.L_cell_mm, g.t_wall_mm, g.delta_levelset
        centers = None
    else:
        assert desc['source'] == 'result' and desc['result_id'] == saved.result_id
        params = saved.metadata['parameters']
        assert params['tpms_type'] == topology
        design = saved.metadata['design_fields']
        cell, wall = design['L_field_m'] * 1e3, design['t_field_m'] * 1e3
        delta = params['delta_levelset']
        edges = [saved.grid[ax + '_edges'] for ax in 'xyz']
        domain = tuple(a[-1] for a in edges)
        centers = tuple((a[1:] + a[:-1]) * .5 for a in edges)
    np.testing.assert_array_equal(desc['domain_m'], domain)
    mesh = extract_lattice_mesh_native(topology=topology, phase=phase, detail='low', domain_m=domain,
                                       L_mm=cell, t_mm=wall, delta=delta, centers_m=centers)
    assert mesh.vertex_count == desc['vertex_count'] and mesh.triangle_count == desc['triangle_count']
    h = hashlib.sha256()
    for a in (mesh.positions, mesh.normals, mesh.indices):
        h.update(a)
    assert h.hexdigest() == transfer['geometryHash'], (topology, phase, field, 'geometry')
    size = mesh.nbytes
    if saved is not None:
        wire = trilinear_sample_cell_field(saved.fields[desc['field']], centers, mesh.positions).astype('<f4')
        h.update(wire)
        size += wire.nbytes
        assert transfer['displayField'] == field
        values = wire if field == desc['field'] else trilinear_sample_cell_field(
            saved.fields[field], centers, mesh.positions).astype('<f4')
        assert hashlib.sha256(values).hexdigest() == transfer['displayHash']
        probes = [probe] if probe else []
        if clip:
            check_clip_ray(mesh, probe, clip, domain)
            probes.extend([clip['back'], clip['tipProbe']])
        for point in probes:
            v = point['vertex']
            ids, weights = v['indices'], np.array(v['weights'])
            assert v['field'] == field and np.any(np.all(mesh.indices == ids, axis=1))
            np.testing.assert_allclose(weights @ mesh.positions[ids], point['world'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(weights @ values[ids], v['kelvin'], rtol=0, atol=1e-10)
    assert h.hexdigest() == transfer['lastHash'] and size == desc['byte_length'], (topology, phase, field)
    return size


def check_scene(report, label, saved, i):
    cfg = reference(i)
    setup, scene = report[label + ' setup'], report[label + ' scene']
    meshes = []
    assert scene['shell']['geometries'] == 3 and scene['shell']['textures'] == 2
    clip, solid = scene['clip'], scene['solid']
    assert [cut['name'] for cut in clip['cuts']] == ['Y', 'X', 'Z']
    assert clip['full']['hash'] == solid['hash'] and clip['full']['transfers'] == solid['transfers']
    for cut in clip['cuts']:
        assert cut['half']['hash'] == cut['restored']['hash'] != cut['moved']['hash']
        assert cut['half']['hash'] != solid['hash']
        for shot in (cut['half'], cut['moved'], cut['restored']):
            assert shot['geometries'] == 3 and shot['textures'] == 1
            assert shot['transfers'] == solid['transfers']
    for key, topology, phase in [('gyroid', 'Gyroid', 'S'), ('diamond', 'Diamond', 'S'),
                                 ('a', 'Diamond', 'A'), ('b', 'Diamond', 'B'), ('final', cfg.geometry.tpms, 'S')]:
        meshes.append(check_mesh(setup[key], cfg, topology, phase))
    if i == 1:
        meshes.append(check_mesh(report['stale'], cfg, 'Diamond', 'A'))
    for p in (scene['shellProbe'], scene['meshProbe'], scene['recoloredProbe'], clip['back'], clip['tipProbe']):
        index = tuple(p['index'])
        for axis, x, j in zip('xyz', p['world'], index, strict=True):
            a = saved.grid[axis + '_edges']
            assert a[0] <= x <= a[-1] and j == min(np.searchsorted(a, x, side='right') - 1, len(a) - 2)
        np.testing.assert_array_equal([saved.fields[k][index] for k in ('Ta', 'Tb', 'Ts')], p['values'])
        assert ('vertex' in p) == (p is not scene['shellProbe'])
    wire = scene['solid']['transfers']
    for key in ('recolored', 'restored', 'repeated'):
        for attr in ('described', 'opened', 'consumed', 'geometryRebuilds', 'lastHash', 'geometryHash', 'descriptor'):
            assert scene[key]['transfers'][attr] == wire[attr]
    check_mesh(scene['recolored'], cfg, cfg.geometry.tpms, 'S', saved, 'Ta', scene['recoloredProbe'])
    assert scene['restored']['transfers']['displayHash'] == wire['displayHash']
    for key, phase, field in [('solid', 'S', 'Ts'), ('b', 'B', 'Ta'), ('again', 'S', 'Ta')]:
        assert scene[key]['transfers']['descriptor']['field'] == field
        meshes.append(check_mesh(scene[key], cfg, cfg.geometry.tpms, phase, saved, field,
                                 scene['meshProbe'] if key == 'solid' else None, clip if key == 'solid' else None))
    assert report[label + ' cleanup'] == dict(geometries=0, textures=0)
    return meshes


def check_history(report, saved):
    history = report['history']
    assert history['before'] == history['after'] and history['after'][0] == '11' and '392.75' in history['after']
    assert history['pixels'] == report['initialPixels'] and len(history['pixels']) == 3
    for restored, original in zip((history['first'], history['second']), report['cases'][:2], strict=True):
        for key in ('grid', 'summary', 'status'):
            assert restored[key] == original[key]
        wire = restored['wire']
        for key in ('sha256', 'metrics', 'inletsK', 'converged', 'requirements', 'status'):
            assert wire[key] == original['wire'][key]
        desc = wire['descriptor']
        for key in ('job_id', 'result_id', 'cell_shape', 'format'):
            assert desc[key] == original['wire']['descriptor'][key]
        assert desc['resource_id'] != original['wire']['descriptor']['resource_id']
    scene = report[report['cases'][1]['label'] + ' scene']
    for key in ('shell', 'solid', 'recolored'):
        assert history[key]['hash'] == scene[key]['hash']
    solid, recolored = (history[k]['transfers'] for k in ('solid', 'recolored'))
    for key in ('geometryHash', 'lastHash', 'described', 'opened', 'consumed', 'geometryRebuilds'):
        assert solid[key] == recolored[key]
    assert recolored['displayHash'] == scene['recolored']['transfers']['displayHash']
    assert solid['descriptor']['job_id'] == history['second']['wire']['descriptor']['job_id']
    cfg = reference(1)
    check_mesh(history['recolored'], cfg, cfg.geometry.tpms, 'S', saved, 'Ta')
    return check_mesh(history['solid'], cfg, cfg.geometry.tpms, 'S', saved, 'Ts')


def check_job_inlets(job_file, inlets):
    config = json.loads(job_file.read_text(encoding='utf8'))['args']['config']
    assert inlets == [config[side]['T_in_K'] for side in ('fluid_A', 'fluid_B')]


def check_replay(job_file, benchmark):
    job = benchmark['job']
    assert benchmark['passed'] and job['id'] == job_file.parent.name
    check_job_inlets(job_file, job['inletsK'])
    terminal = json.loads((job_file.parent / 'terminal.json').read_text(encoding='utf8'))
    report = load_metrics(Path(terminal['outputs']['metrics']))
    assert job['result'] == report.source_result_id
    for key, item in job['metrics'].items():
        m = report.metrics[key]
        assert item == dict(value=m.value, status=m.status, unit=m.spec.unit)


def check_webview(dest):
    report = json.loads((dest / 'self-check.json').read_text(encoding='utf-8'))
    assert report['passed'], report.get('error')
    assert len(report['cases']) == len(SHAPES)
    rows, meshes = [], []
    files = list((dest / 'runs').glob('*/run-*/metrics.json'))
    by_id = {load_metrics(p).source_result_id: p.parent for p in files}
    for i, item in enumerate(report['cases']):
        wire = item['wire']
        folder = by_id[wire['descriptor']['result_id']]
        check_job_inlets(folder.parent / 'jobs' / wire['descriptor']['job_id'] / 'job.json', wire['inletsK'])
        saved, row = verify(folder, i, wire)
        if len(SHAPES[i]) == 3:
            meshes.extend(check_scene(report, item['label'], saved, i))
        if i == 1:
            meshes.append(check_history(report, saved))
        rows.append(row)
    stats = report['transfers']
    assert stats['consumed'] == len(meshes) and stats['discarded'] == 1
    assert stats['opened'] == len(meshes) + 1 and stats['pending'] == stats['errors'] == 0
    assert not any((dest / 'exchange').iterdir())
    assert not list((dest / 'runs').glob('*/tables/*'))
    return rows, meshes


if __name__ == '__main__':
    check_webview(DESKTOP)
