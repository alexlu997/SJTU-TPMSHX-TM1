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
    modules = {}
    for stage in ('result', 'geometry'):
        module = load(stage).module
        path = Path(module.__file__).resolve(strict=True)
        if getattr(sys, 'frozen', False):
            native = (Path(sys._MEIPASS) / 'native').resolve(strict=True)
            if path.parent != native:
                raise RuntimeError(f'Expected the {stage} extension in {native}, got {path}')
        modules[stage] = dict(module=str(path), build=module.BUILD_ID)
    destination.write_text(json.dumps(dict(modules=modules, reports=records), sort_keys=True, indent=2,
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
    """Compare source and relocated frozen reports for the result and geometry extensions."""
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
    subprocess.run([sys.executable, entry, 'report', output / 'source.json'], cwd=source,
                   env={**env, **selected}, check=True)
    name = 'ExtensionProbe'
    dist = output / 'dist'
    build_env = {**os.environ, 'PYINSTALLER_CONFIG_DIR': str(output / 'pyinstaller')}
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--name', name, '--onedir', '--windowed',
        '--paths', source, '--workpath', output / 'work', '--distpath', dist, '--specpath', output,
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
    subprocess.run([program, 'report', output / 'frozen.json'], cwd=relocated, env=env, check=True)
    reference, frozen = (json.loads((output / filename).read_text(encoding='utf-8'))
                         for filename in ('source.json', 'frozen.json'))
    builds = [{stage: item['build'] for stage, item in report['modules'].items()} for report in (reference, frozen)]
    if frozen['reports'] != reference['reports'] or builds[0] != builds[1]:
        raise RuntimeError('The relocated application produced a different report or build ID')
    for item in frozen['modules'].values():
        print(f"Verified {item['module']}, build {item['build']}")


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'report':
        report(Path(sys.argv[2]))
    elif len(sys.argv) == 4:
        build(dict(result=Path(sys.argv[1]).resolve(strict=True), geometry=Path(sys.argv[2]).resolve(strict=True)),
              Path(sys.argv[3]).resolve())
    else:
        raise SystemExit('Usage: frozen_extension_probe.py RESULT_EXTENSION GEOMETRY_EXTENSION OUTPUT_DIRECTORY')
