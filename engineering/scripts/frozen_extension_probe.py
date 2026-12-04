"""Build and run the relocated desktop extension probe on its target platform."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def field_result(dimension):
    import numpy as np
    from tm1.data_types.field_result import FieldResult

    mass = (np.ones((3, 2)), np.zeros((2, 3)))
    sides = (('A', 1), ('B', -1))
    if dimension == 2:
        def balance(q):
            return {side: dict(physical_boundary_complete=True, h_faces_W_per_m=(
                np.array([[sign * q, 0.], [0., 0.], [0., 0.]]), np.zeros((2, 3))))
                for side, sign in sides}

        flux = dict(model_h=balance(10.), fine=dict(model_h_balance=balance(13.)))
    else:
        mass = (*(face[:, :, None] for face in mass), np.zeros((2, 2, 2)))
        flux = dict(model_h={side: {
            'x-': np.array([[-sign * 10.], [0.]]), 'x+': np.zeros((2, 1)),
            'y-': np.zeros((2, 1)), 'y+': np.zeros((2, 1)),
            'z-': np.zeros((2, 2)), 'z+': np.zeros((2, 2)),
        } for side, sign in sides})
    return FieldResult(result_id='reductions', case_id='case', backend_id='fixture',
        boundary_fluxes=dict(flux, mass_A=mass, mass_B=mass),
        metadata=dict(dimension=dimension, thermal_mode='model_h', diagnostics=dict(
            richardson_info=dict(extrapolated=True), solver_converged=False, residual=np.nan,
            model_h_balance=dict(sides={side: dict(physical_boundary_complete=True) for side, _ in sides}))))


def portable(value):
    if is_dataclass(value):
        return {field.name: portable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(item) for item in value]
    return value.hex() if isinstance(value, float) else value


def geometry_report():
    import numpy as np
    from tm1.cpp_interface import _native_geometry

    cells, walls = np.array([[4., 5.], [6., 7.]]), np.array([[.5, .6], [.7, .8]])
    return {topology: portable({key: value.tolist() for key, value in _native_geometry.standard_fields(
        topology, cells, walls, 15., N=24).items()}) for topology in ('Diamond', 'Gyroid')}


def preparation_report():
    import numpy as np
    from tm1.cpp_interface import _native_df, _native_flow, _native_lut, _native_properties
    from tm1.physical_models import co2_props, sco2_props, tpms_calc, tpms_geometry

    # Reset caches so cold/warm counts and hit statistics are identical across source and frozen runs.
    tpms_geometry.compute_geometry.cache_clear()
    co2_props._scalar.cache_clear()
    sco2_props._prop.cache_clear()
    tpms_calc._compute_cached.cache_clear()
    _native_lut.table_value.cache_clear()

    backend = list(_native_properties.property_backend())
    geom = _native_properties.cached_geometry('Gyroid', 7.0, 0.5, 32).tolist()
    rho = _native_properties.empirical(2, 350.0, 200000.0)
    water_shape, _ = _native_properties.paired_state(
        'water_pt', np.array([300.0, 340.0]), np.array([200000.0, 200000.0]))
    try:
        _native_properties.paired_state('water_pt', np.array([500.0]), np.array([100000.0]))
    except _native_properties.StateError as error:
        failure = error.failure
        water_rejected = [
            error.status, failure.reason, failure.index,
            failure.temperature, failure.pressure, failure.detail, str(error),
        ]
    else:
        raise RuntimeError('native water_pt failed to reject superheated steam at 500 K, 100 kPa')
    co2_cached = list(_native_properties.cached_co2(320.0, 9.0e6))
    co2_pt = [arr.tolist() for arr in _native_properties.co2_pt(
        (0, 1, 2, 3, 4), np.array([320.0, 480.0]), np.array([9.0e6, 12.0e6]))]
    sco2_cached = _native_properties.cached_sco2('D', 350.0, 10.0e6)
    sco2_pt = _native_properties.sco2_pt(
        ('D', 'H'), np.array([350.0, 500.0]), np.array([10.0e6, 12.0e6])).tolist()
    sco2_hp_scalar = _native_properties.sco2_hp(550000.0, 10.0e6, scalar=True)
    sco2_hp = _native_properties.sco2_hp(
        np.array([550000.0, 700000.0]), np.array([10.0e6, 12.0e6])).tolist()

    re_pr = [arr.tolist() for arr in _native_properties.inlet_re_pr(
        np.array([1.2]), np.array([1.8e-5]), np.array([0.026]),
        np.array([1005.0]), np.array([4.0]), np.array([0.003]))]
    nu_re, nu_extrema = _native_properties.nu_inputs(0, np.array([1500.0, 4000.0]))
    nu_air = _native_properties.nusselt(
        0, 1, np.array([1500.0, 4000.0]), np.array([0.71, 0.71]),
        np.array([7.0, 7.0]), np.array([3.0, 3.0]), alpha=1.0).tolist()
    roughness = _native_properties.roughness(0, np.array([0.003, 0.004])).tolist()
    inlet_transfer = [arr.tolist() for arr in _native_properties.inlet_transfer(
        np.array([40.0]), np.array([0.026]), np.array([0.003]),
        np.array([1200.0]), np.array([0.35]))]

    cap2d = _native_flow.capacity_2d(
        np.array([0.35, 0.35]), np.array([1.0, 1.0]), np.array([1.0, 1.0]),
        np.array([0.02, 0.02]), 1.2, 0.04)
    cap3d = _native_flow.capacity_3d(
        np.full((2, 2, 2), 0.35), 0, np.array([0.02, 0.02]),
        np.array([0.02, 0.02]), np.ones((2, 2)), 1.2)
    speeds = list(_native_flow.inlet_speeds((0.01, 0.02), (0.5, 1.0)))
    q_sections = list(_native_flow.quick_design_sections(0.7, 0.08, 0.12, 0.04, 1))
    q_flow = list(_native_flow.quick_design_flow(0.03, 0.002, 1.2, 1))
    rel_p = _native_flow.relative_pressure(500.0, 101325.0)
    vol = _native_flow.volume(0.08, 0.04, 0.12)
    ratio = _native_flow.closure_geometry_ratio(
        np.array([0.003, 0.004]), np.array([7.0, 8.0])).tolist()
    sample = _native_flow.collect_range(np.array([1.0, 2.5, 4.0]), 1.5, 3.5)

    k, f = _native_df.fixed('Gyroid', np.array([5.0, 7.0]), np.array([0.5, 0.6]))
    df_incomp = _native_df.pressure('Gyroid', 6.5, 0.45, 4.5, 1.2, 1.8e-5, 0.182)
    df_grad = _native_df.pressure_gradient(
        np.array([1.2]), np.array([1.8e-5]), np.array([4.5]),
        np.array([4.8e-8]), np.array([240.0])).tolist()
    df_scope = list(_native_df.experiment_scope(
        'Gyroid', ('air', 'water'), 0, 7.0, 0.6, True, (0.182, 0.042)))
    sel = _native_df.selection('Gyroid', 'air', np.array([7.0]), np.array([0.6]), np.array([4.5]))
    df_scales = [arr.tolist() for arr in _native_df.scales(
        'Gyroid', sel, np.array([7.0]), np.array([0.6]))]
    factors = list(_native_df.co2_factors())
    df_proj = [arr.tolist() for arr in _native_df.project_rows(
        np.full((2, 2), 6.0), np.full((2, 2), 0.4), 2, 0)]

    inlet_standalone = dict(tpms_calc._compute_uncached(
        'Gyroid', 7.0, 0.5, 4.0, 350.0, 200000.0, 'air')[0])
    inlet_cold = tpms_calc.compute('Gyroid', 7.0, 0.5, 4.0, 350.0, 200000.0, 16.0)
    inlet_warm = tpms_calc.compute('Gyroid', 7.0, 0.5, 4.0, 350.0, 200000.0, 16.0)

    axes = (np.linspace(4.0, 8.0, 3), np.linspace(0.3, 0.6, 2))
    table = _native_lut.table_value('Gyroid', 16, axes)
    try:
        eps, area = table.query(np.array([5.5, 6.5]), np.array([0.4, 0.5]))
    finally:
        table.close()

    from tm1.applications.design.cases import DesignCase
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.preprocess.api import prepare_case as prepare_full_case, prepare_quick_design
    from tm1.preprocess.quick_design import pressure_fractions

    cfg2d = ComputeConfig()
    cfg2d.geometry.tpms = 'Gyroid'
    cfg2d.solver.Nx, cfg2d.solver.Ny = 4, 4
    cfg2d.flags.port_wall_refine = False
    cfg2d.extrap.allow = True
    cfg2d.bc_B.dir = 3
    for fluid, temperature in ((cfg2d.fluid_A, 360.), (cfg2d.fluid_B, 320.)):
        fluid.type, fluid.T_in_K, fluid.P_in_Pa, fluid.u_mps = 'air', temperature, 2e5, 6.
    case2d = prepare_full_case(cfg2d, case_id='probe-prep-2d')
    prep_2d = dict(
        dx=case2d.grid['dx'].tolist(),
        dy=case2d.grid['dy'].tolist(),
        eps=case2d.design_fields['eps_arr'].tolist(),
        K_ss=case2d.design_fields['K_ss_arr'].tolist(),
        rho_A=float(case2d.parameters['static_properties']['A']['rho']),
        rho_B=float(case2d.parameters['static_properties']['B']['rho']),
    )

    cfg3d = ComputeConfig()
    cfg3d.geometry.tpms = 'Gyroid'
    cfg3d.geometry.Lz_m = .02
    cfg3d.solver.Nx, cfg3d.solver.Ny, cfg3d.solver.Nz = 3, 3, 2
    cfg3d.flags.port_wall_refine = False
    cfg3d.extrap.allow = True
    cfg3d.bc_B.dir = 3
    for fluid, temperature in ((cfg3d.fluid_A, 360.), (cfg3d.fluid_B, 320.)):
        fluid.type, fluid.T_in_K, fluid.P_in_Pa, fluid.u_mps = 'air', temperature, 2e5, 6.
    case3d = prepare_full_case(cfg3d, case_id='probe-prep-3d')
    prep_3d = dict(
        dx=case3d.grid['dx'].tolist(),
        dy=case3d.grid['dy'].tolist(),
        dz=case3d.grid['dz'].tolist(),
        eps=case3d.design_fields['eps_arr'].tolist(),
        eps_A=case3d.design_fields['eps_A'].tolist(),
        K_ss=case3d.design_fields['K_ss'].tolist(),
    )

    point = DesignCase(1, 'air', 380., 2e5, .04, 'water', 300., 2e5, .2, 1000., .075, .05)
    quick_dp = list(pressure_fractions(point, 'Diamond', 7., .5, .084, .025, 'counter', height=.06))
    quick_case_data = prepare_quick_design(point, 'Diamond', 7., .5, .084, .025, 'counter',
                                           case_id='probe-prep-quick', prop_model='const', height=.06)
    prep_quick = dict(
        fractions=quick_dp,
        case_fractions=dict(quick_case_data.parameters['inlet_pressure_fractions']),
        shape=list(quick_case_data.design_fields['eps'].shape),
        eps_0=float(quick_case_data.design_fields['eps'].flat[0]),
        eps_A_0=float(quick_case_data.design_fields['eps_A'].flat[0]),
        K_ss_0=float(quick_case_data.design_fields['K_ss'].flat[0]),
        A_0=float(quick_case_data.parameters['A_0']),
        D_h=float(quick_case_data.parameters['D_h']),
    )

    cache_stats = dict(
        geometry=list(tpms_geometry.compute_geometry.cache_info()),
        co2=list(co2_props._scalar.cache_info()),
        sco2=list(sco2_props._prop.cache_info()),
        inlet=list(tpms_calc._compute_cached.cache_info()),
        lut=list(_native_lut.table_value.cache_info()),
    )

    return portable(dict(
        backend=backend,
        geometry=geom,
        air_density=rho,
        water_valid=list(water_shape),
        water_rejected=water_rejected,
        co2_cached=co2_cached,
        co2_pt=co2_pt,
        sco2_cached=sco2_cached,
        sco2_pt=sco2_pt,
        sco2_hp_scalar=sco2_hp_scalar,
        sco2_hp=sco2_hp,
        re_pr=re_pr,
        nu_inputs=[nu_re.tolist(), nu_extrema.tolist()],
        nu_air=nu_air,
        roughness=roughness,
        inlet_transfer=inlet_transfer,
        capacity_2d=cap2d,
        capacity_3d=cap3d,
        inlet_speeds=speeds,
        quick_sections=q_sections,
        quick_flow=q_flow,
        relative_pressure=rel_p,
        design_volume=vol,
        closure_ratio=ratio,
        range_sample=[sample.have_finite, sample.minimum, sample.maximum, sample.low, sample.high, sample.size],
        df_fixed=[k.tolist(), f.tolist()],
        df_incompressible=df_incomp,
        df_pressure_gradient=df_grad,
        df_experiment_scope=df_scope,
        df_scales=df_scales,
        co2_factors=factors,
        df_project_rows=df_proj,
        inlet_standalone=inlet_standalone,
        inlet_cached_cold=inlet_cold,
        inlet_cached_warm=inlet_warm,
        lut=[eps.tolist(), area.tolist()],
        prep_2d=prep_2d,
        prep_3d=prep_3d,
        prep_quick=prep_quick,
        cache_stats=cache_stats,
    ))


def prepare_case(path):
    from tm1.applications.design.cases import DesignCase
    from tm1.file_io.case_io import save_case
    from tm1.preprocess.api import prepare_quick_design

    point = DesignCase(1, 'air', 380., 2e5, .04, 'water', 300., 2e5, .2, 1000., .075, .05)
    case = prepare_quick_design(point, 'Diamond', 7., .5, .084, .025, 'counter',
                                case_id='frozen-quick', prop_model='const', height=.06)
    save_case(case, path)


def prepare_plane(path):
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.file_io.case_io import save_case
    from tm1.preprocess.api import prepare_case as prepare_full_case

    config = ComputeConfig()
    config.geometry.tpms = 'Gyroid'
    config.solver.Nx, config.solver.Ny = 6, 8
    config.flags.port_wall_refine = False
    config.extrap.allow = True
    config.bc_B.dir = 3
    for fluid, temperature in ((config.fluid_A, 360.), (config.fluid_B, 320.)):
        fluid.type, fluid.T_in_K, fluid.P_in_Pa, fluid.u_mps = 'air', temperature, 2e5, 6.
    config.solver.max_iter_simple, config.solver.max_outer_ltne = 12, 2
    config.solver.model_h_max_iterations = 9
    save_case(prepare_full_case(config, case_id='frozen-plane'), path)


def plane_report():
    from tm1.file_io.case_io import load_case
    from tm1.run_control.module_ports import RunControl
    from tm1.solvers.api import run_case

    case = load_case(Path(__file__).resolve().with_name('plane.h5'))
    result = run_case(case, RunControl(native_library=os.environ.get('TPMSHX_SOLVER_EXTENSION'), cpu_threads=1))
    if result.run_status['execution'] != 'completed':
        raise RuntimeError('The saved plane did not complete')
    return portable(dict(fields={name: value.tolist() for name, value in result.fields.items()},
                         status=result.run_status))


def prepare_volume(path):
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.file_io.case_io import save_case
    from tm1.preprocess.api import prepare_case as prepare_full_case

    config = ComputeConfig()
    config.geometry.tpms = 'Gyroid'
    config.geometry.Lz_m = .02
    config.solver.Nx, config.solver.Ny, config.solver.Nz = 4, 4, 2
    config.flags.port_wall_refine = False
    config.extrap.allow = True
    config.bc_B.dir = 3
    for fluid, temperature in ((config.fluid_A, 360.), (config.fluid_B, 320.)):
        fluid.type, fluid.T_in_K, fluid.P_in_Pa, fluid.u_mps = 'air', temperature, 2e5, 6.
    config.solver.max_iter_simple, config.solver.max_outer_ltne = 8, 2
    config.solver.model_h_max_iterations = 5
    save_case(prepare_full_case(config, case_id='frozen-volume'), path)


def volume_report():
    from tm1.file_io.case_io import load_case
    from tm1.run_control.module_ports import RunControl
    from tm1.solvers.api import run_case

    case = load_case(Path(__file__).resolve().with_name('volume.h5'))
    result = run_case(case, RunControl(native_library=os.environ.get('TPMSHX_SOLVER_EXTENSION'), cpu_threads=1))
    if result.run_status['execution'] != 'completed':
        raise RuntimeError('The saved volume did not complete')
    return portable(dict(fields={name: value.tolist() for name, value in result.fields.items()},
                         status=result.run_status))


def quick_case(worker, directory, fixture):
    from tm1.cpp_interface.extensions import load
    from tm1.file_io.case_io import load_case
    from tm1.run_control.module_ports import RunControl
    from tm1.solvers.api import run_case

    # Wait for the other candidate so one worker cannot take both jobs.
    (directory / str(worker)).touch()
    deadline = time.monotonic() + 90
    while not (directory / str(1 - worker)).exists():
        if time.monotonic() >= deadline:
            raise RuntimeError('The second loky worker did not start')
        time.sleep(.05)
    selected = os.environ.get('TPMSHX_SOLVER_EXTENSION')
    result = run_case(load_case(fixture), RunControl(native_library=selected, cpu_threads=1))
    image = load('solver', selected)
    return (dict(pid=os.getpid(), module=str(image.path), build=image.module.BUILD_ID, sha256=image.sha256),
            portable(dict(fields={name: value.tolist() for name, value in result.fields.items()},
                          pressure=result.pressure_evidence, status=result.run_status)))


def quick_wave(destination):
    from joblib import Parallel, delayed

    directory = destination.with_suffix('.workers')
    directory.mkdir()
    fixture = Path(__file__).resolve().with_name('quick.h5')
    with Parallel(n_jobs=2, backend='loky', batch_size=1) as pool:
        results = pool(delayed(quick_case)(i, directory, fixture) for i in range(2))
    workers, cases = zip(*results)
    if len({item['pid'] for item in workers}) != 2 or any(item['pid'] == os.getpid() for item in workers):
        raise RuntimeError('Quick Design requires two distinct child processes')
    return workers, cases


def report(destination):
    from PySide6.QtWidgets import QApplication, QWidget
    from tm1.cpp_interface.extensions import load
    from tm1.postprocess.api import evaluate

    app = QApplication([])
    widget = QWidget()
    widget.show()
    app.processEvents()
    if not widget.isVisible():
        raise RuntimeError('The offscreen probe widget is not visible')
    records = {}
    for dimension in (2, 3):
        result = evaluate(field_result(dimension))
        records[str(dimension)] = portable(dict(source_result_id=result.source_result_id,
            metrics=result.metrics, qualification=result.qualification))
    records['geometry'] = geometry_report()
    records['preparation'] = preparation_report()
    records['full_2d'] = plane_report()
    records['full_3d'] = volume_report()
    workers, records['quick'] = quick_wave(destination)
    modules = {}
    for stage in ('result', 'geometry', 'preparation', 'solver'):
        loaded = load(stage)
        module = loaded.module
        path = Path(module.__file__).resolve(strict=True)
        if getattr(sys, 'frozen', False):
            native = (Path(sys._MEIPASS) / 'native').resolve(strict=True)
            if path.parent != native:
                raise RuntimeError(f'Expected the {stage} extension in {native}, got {path}')
        modules[stage] = dict(module=str(path), build=module.BUILD_ID, sha256=loaded.sha256)
    for worker in workers:
        if any(worker[key] != value for key, value in modules['solver'].items()):
            raise RuntimeError(f'The Quick Design worker loaded a different solver: {worker}')
    destination.write_text(json.dumps(dict(modules=modules, reports=records, workers=workers), sort_keys=True, indent=2,
                                      allow_nan=False) + '\n', encoding='utf-8')
    widget.close()


def runtime_environment():
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('TPMSHX_', 'DYLD_', 'PYTHON', 'QT_'))}
    env['PATH'] = (os.pathsep.join(str(Path(env['SYSTEMROOT']) / part)
                                  for part in ('System32', '')) if os.name == 'nt' else os.defpath)
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def build(modules, output):
    """Compare the stage reports from source and from the relocated application."""
    root = Path(__file__).resolve().parents[2]
    output.mkdir(parents=True, exist_ok=True)
    source = output / 'source'
    source.mkdir()
    sys.path.insert(0, str(root))
    import_module('engineering.packaging.python_source').build_package(root, source)
    entry = source / 'result_probe.py'
    shutil.copy2(__file__, entry)
    env = runtime_environment()
    selected = {f'TPMSHX_{stage.upper()}_EXTENSION': str(path) for stage, path in modules.items()}
    fixture = source / 'quick.h5'
    subprocess.run([sys.executable, entry, 'prepare', fixture], cwd=source,
                   env={**env, **selected}, check=True)
    subprocess.run([sys.executable, entry, 'report', output / 'source.json'], cwd=source,
                   env={**env, **selected}, check=True)
    name = 'ExtensionProbe'
    dist = output / 'dist'
    build_env = {**os.environ, 'PYINSTALLER_CONFIG_DIR': str(output / 'pyinstaller')}
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--name', name, '--onedir', '--windowed',
        '--paths', source, '--workpath', output / 'work', '--distpath', dist, '--specpath', output,
        '--add-data', f'{fixture}:.', '--add-data', f'{source / "plane.h5"}:.',
        '--add-data', f'{source / "volume.h5"}:.', '--hidden-import', ('joblib.externals.loky.backend.popen_loky_win32'
            if os.name == 'nt' else 'joblib.externals.loky.backend.popen_loky_posix'),
        *(value for path in modules.values() for value in ('--add-binary', f'{path}:native')), '--add-data', f'{source / "tm1/model_configs"}:tm1/model_configs',
        '--exclude-module', 'pytest', '--exclude-module', 'tests', '--exclude-module', 'scipy',
        '--exclude-module', 'matplotlib', '--exclude-module', 'IPython', entry], cwd=source, env=build_env, check=True)
    relocated = output / 'relocated app'
    relocated.mkdir()
    if sys.platform == 'darwin':
        bundle = (dist / (name + '.app')).rename(relocated / (name + '.app'))
        subprocess.run(['codesign', '--verify', '--deep', '--strict', bundle], check=True)
        program = bundle / 'Contents/MacOS' / name
    else:
        folder = (dist / name).rename(relocated / name)
        program = folder / (name + '.exe')
    process = subprocess.run([program, 'report', output / 'frozen.json'], cwd=relocated, env=env)
    if process.returncode:
        for log in sorted(relocated.glob('probe-*.log')):
            print(log.read_text(encoding='utf-8'), file=sys.stderr)
        process.check_returncode()
    reference, frozen = (json.loads((output / filename).read_text(encoding='utf-8'))
                         for filename in ('source.json', 'frozen.json'))
    builds = [{stage: item['build'] for stage, item in report['modules'].items()} for report in (reference, frozen)]
    if frozen['reports'] != reference['reports'] or builds[0] != builds[1]:
        raise RuntimeError('The relocated application produced a different report or build ID')
    for stage, item in frozen['modules'].items():
        bundled = Path(item['module']).resolve(strict=True)
        with bundled.open('rb') as stream:
            actual_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if item['sha256'] != actual_sha:
            raise RuntimeError(f'Frozen {stage} digest mismatch: reported {item["sha256"]} vs file {actual_sha}')
        if os.name == 'nt' and item['sha256'] != reference['modules'][stage]['sha256']:
            raise RuntimeError(f'Frozen Windows {stage} digest differs from source image: '
                               f'{item["sha256"]} vs {reference["modules"][stage]["sha256"]}')
        print(f"Verified {item['module']}, build {item['build']}, sha256 {item['sha256']}")


def frozen_child():
    """Dispatch the helper commands issued by the locked loky process backend."""
    import multiprocessing
    import re

    args = sys.argv[1:]
    if os.name == 'nt' and len(args) == 2 and args[0] == '--multiprocessing-fork' and args[1].isdecimal():
        from joblib.externals.loky.backend.popen_loky_win32 import main
        main(pipe_handle=int(args[1]), parent_pid=os.getppid())
    if args[:2] == ['-m', 'joblib.externals.loky.backend.popen_loky_posix']:
        import runpy
        sys.argv = sys.argv[2:]
        runpy.run_module(args[1], run_name='__main__')
        raise SystemExit()
    if len(args) >= 2 and args[-2] == '-c':
        match = re.fullmatch(
            r'from joblib\.externals\.loky\.backend\.resource_tracker import main; '
            r'main\((\d+), (False|True|\d+)\)', args[-1])
        if match:
            from joblib.externals.loky.backend.resource_tracker import main
            level = match[2]
            main(int(match[1]), int(level) if level.isdecimal() else level == 'True')
            raise SystemExit()
    multiprocessing.freeze_support()


def main():
    if getattr(sys, 'frozen', False):
        frozen_child()
    if len(sys.argv) == 3 and sys.argv[1] == 'prepare':
        fixture = Path(sys.argv[2])
        prepare_case(fixture)
        prepare_plane(fixture.with_name('plane.h5'))
        prepare_volume(fixture.with_name('volume.h5'))
    elif len(sys.argv) == 3 and sys.argv[1] == 'report':
        report(Path(sys.argv[2]))
    elif len(sys.argv) == 6:
        paths = [Path(arg).resolve(strict=True) for arg in sys.argv[1:5]]
        build(dict(zip(('result', 'geometry', 'solver', 'preparation'), paths)), Path(sys.argv[5]).resolve())
    else:
        raise SystemExit('Usage: frozen_extension_probe.py RESULT GEOMETRY SOLVER PREPARATION OUTPUT_DIRECTORY')


if __name__ == '__main__':
    if getattr(sys, 'frozen', False) and sys.stderr is None:
        # A windowed Windows process has no stderr. The loky workers need its file descriptor for faulthandler.
        import traceback

        sys.stderr = Path(f'probe-{os.getpid()}.log').open('w', encoding='utf-8', buffering=1)
        try:
            main()
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)
    else:
        main()
