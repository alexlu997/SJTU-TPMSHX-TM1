"""Build the locked base desktop application on the target operating system."""
from pathlib import Path
import os
import shutil
import sys
from tempfile import TemporaryDirectory

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).parents[1]
sys.path.insert(0, str(root))
from engineering.packaging.python_source import build_package
from engineering.packaging.windows_crt import (
    collect_windows_crt,
    reconcile_windows_crt_binaries,
    verify_collected_windows_crt,
)
from engineering.scripts.build_native_dependencies import stage_native_notices

with TemporaryDirectory(prefix='tm1-desktop-python-') as package_tree:
    build_package(root, package_tree)
    sys.path.insert(0, package_tree)
    from tm1._version import __version__

    excluded = ('tm1.development', 'tm1.applications.mcp_server')
    hidden = collect_submodules('tm1', filter=lambda name: not name.startswith(excluded))
    # PyVista loads VTK modules through importlib, so Analysis does not find them:
    # the modules in its class-to-module table (pyvista/_vtk.py), and the modules that
    # pyvista/plotting/_rendering_imports.py and pyvista/_vtk.py name directly.
    # The vtkmodules hooks add the VTK modules that each one needs.
    from pyvista import _vtk as pyvista_vtk
    hidden += [f'vtkmodules.{name}' for name in sorted({
        *pyvista_vtk._CORE_MODULES, *pyvista_vtk._PLOTTING_MODULES, *pyvista_vtk._OPENGL_MODULES,
        'vtkRenderingContextOpenGL2', 'vtkRenderingMatplotlib', 'vtkPythonContext2D'})]
    data = collect_data_files('tm1', includes=[
        'model_configs/*.json',
        'applications/protocol/schemas/v1/*/*.json',
        'physical_models/df_surrogate/_prebuilt/*.csv',
        'applications/gui/ui/assets/icons/*.svg',
        'applications/gui/ui/assets/icons/LICENSE',
        'applications/gui/ui/assets/icons/README.md',
    ])
    data += [(str(root / 'examples' / 'three_module' / name), 'examples')
             for name in ('air_2d.json', 'air_3d.json')]
    data += [(str(root / 'LICENSE'), 'licenses')]

    # Packaging requires the prebuilt library for the target platform.
    native_input = os.environ.get('TPMSHX_NATIVE_SOLVER_EXTENSION')
    if not native_input or not native_input.strip():
        raise ValueError('TPMSHX_NATIVE_SOLVER_EXTENSION must name a prebuilt solver extension')
    library = Path(native_input).expanduser().resolve(strict=True)
    expected_name = {
        'darwin': '_tm1_solver.abi3.so',
        'win32': '_tm1_solver.pyd',
    }[sys.platform]
    if not library.is_file() or library.name != expected_name:
        raise ValueError(f'Expected the prebuilt {expected_name} for this desktop target: {library}')
    binaries = [(str(library), 'native')]
    geometry_input = os.environ.get('TPMSHX_NATIVE_GEOMETRY_EXTENSION')
    if not geometry_input or not geometry_input.strip():
        raise ValueError('TPMSHX_NATIVE_GEOMETRY_EXTENSION must name a prebuilt geometry extension')
    geometry_extension = Path(geometry_input).expanduser().resolve(strict=True)
    geometry_name = {
        'darwin': '_tm1_geometry.abi3.so',
        'win32': '_tm1_geometry.pyd',
    }[sys.platform]
    if not geometry_extension.is_file() or geometry_extension.name != geometry_name:
        raise ValueError(f'Expected the prebuilt {geometry_name} for this desktop target: {geometry_extension}')
    binaries.append((str(geometry_extension), 'native'))
    preparation_input = os.environ.get('TPMSHX_NATIVE_PREPARATION_EXTENSION')
    if not preparation_input or not preparation_input.strip():
        raise ValueError('TPMSHX_NATIVE_PREPARATION_EXTENSION must name a prebuilt preparation extension')
    preparation_extension = Path(preparation_input).expanduser().resolve(strict=True)
    preparation_name = {
        'darwin': '_tm1_preparation.abi3.so',
        'win32': '_tm1_preparation.pyd',
    }[sys.platform]
    if not preparation_extension.is_file() or preparation_extension.name != preparation_name:
        raise ValueError(f'Expected the prebuilt {preparation_name} for this desktop target: {preparation_extension}')
    binaries.append((str(preparation_extension), 'native'))
    result_input = os.environ.get('TPMSHX_NATIVE_RESULT_EXTENSION')
    if not result_input or not result_input.strip():
        raise ValueError('TPMSHX_NATIVE_RESULT_EXTENSION must name a prebuilt result extension')
    result_extension = Path(result_input).expanduser().resolve(strict=True)
    result_name = {
        'darwin': '_tm1_result.abi3.so',
        'win32': '_tm1_result.pyd',
    }[sys.platform]
    if not result_extension.is_file() or result_extension.name != result_name:
        raise ValueError(f'Expected the prebuilt {result_name} for this desktop target: {result_extension}')
    binaries.append((str(result_extension), 'native'))
    windows_crt = collect_windows_crt() if sys.platform == 'win32' else []
    binaries.extend(windows_crt)
    notices = root / '.cache/desktop/native-notices'
    for notice in stage_native_notices(root, notices):
        destination = Path('licenses/native') / notice.relative_to(notices).parent
        data.append((str(notice), destination.as_posix()))

    # Analysis puts the entry folder first in its module path. The repository root has the
    # tm1.py source loader, so analyze a copy of main.py next to the built tm1 package.
    entry = Path(package_tree) / 'main.py'
    shutil.copyfile(root / 'main.py', entry)
    a = Analysis(
        [str(entry)],
        pathex=[package_tree], binaries=binaries, datas=data, hiddenimports=hidden,
        # VTK's compatibility aggregator imports every optional VTK module.
        # The app and locked PyVista use vtkmodules directly; PyVista's type hints
        # and old-version fallbacks otherwise pull the aggregator into Analysis.
        excludes=[*excluded, 'mcp', 'vtk', 'torch', 'botorch', 'gpytorch', 'pytest', 'mypy', 'ruff'],
        # savefig selects vector backends dynamically; static discovery misses
        # the SVG/PDF formats exposed by the desktop export dialog.
        hooksconfig={'matplotlib': {'backends': ['Agg', 'QtAgg', 'svg', 'pdf']}},
    )
    if windows_crt:
        a.binaries = reconcile_windows_crt_binaries(a.binaries, windows_crt)
    pyz = PYZ(a.pure)
    exe = EXE(
        pyz, a.scripts, [], exclude_binaries=True, name='SJTU-TPMSHX',
        debug=False, strip=False, upx=False, console=sys.platform != 'darwin',
    )
    collection = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='SJTU-TPMSHX')
    if windows_crt:
        verify_collected_windows_crt(Path(collection.name), windows_crt)
    if sys.platform == 'darwin':
        app = BUNDLE(
            collection, name='SJTU-TPMSHX.app',
            bundle_identifier='org.sjtu.tpmshx', version=__version__,
            info_plist={'NSHighResolutionCapable': True},
        )
