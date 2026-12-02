"""Build and run the relocated desktop extension probe on its target platform."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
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

    backend = list(_native_properties.property_backend())
    geom = _native_properties.cached_geometry('Gyroid', 7.0, 0.5, 32).tolist()
    rho = _native_properties.empirical(2, 350.0, 200000.0)
    k, f = _native_df.fixed('Gyroid', np.array([5.0, 7.0]), np.array([0.5, 0.6]))
    factors = list(_native_df.co2_factors())
    sample = _native_flow.collect_range(np.array([1.0, 2.5, 4.0]), 1.5, 3.5)
    axes = (np.linspace(4.0, 8.0, 3), np.linspace(0.3, 0.6, 2))
    table = _native_lut.table_value('Gyroid', 16, axes)
    try:
        eps, area = table.query(np.array([5.5, 6.5]), np.array([0.4, 0.5]))
    finally:
        table.close()
    return portable(dict(
        backend=backend,
        geometry=geom,
        air_density=rho,
        df_fixed=[k.tolist(), f.tolist()],
        co2_factors=factors,
        range_sample=[sample.have_finite, sample.minimum, sample.maximum, sample.low, sample.high, sample.size],
        lut=[eps.tolist(), area.tolist()],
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
    for item in frozen['modules'].values():
        print(f"Verified {item['module']}, build {item['build']}")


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
