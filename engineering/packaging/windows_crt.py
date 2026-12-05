"""Locate, verify, and reconcile Windows Visual Studio 2026 (v145) CRT DLLs for desktop packaging."""
from __future__ import annotations

from collections.abc import Callable, Iterable
import ctypes
import os
from pathlib import Path, PureWindowsPath
import subprocess

REQUIRED_CRT_DLLS = ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')
MIN_CRT_VERSION = (14, 52)
_VS_FIXEDFILEINFO_SIGNATURE = 0xFEEF04BD


class _VSFixedFileInfo(ctypes.Structure):
    _fields_ = [
        ('dwSignature', ctypes.c_uint32),
        ('dwStrucVersion', ctypes.c_uint32),
        ('dwFileVersionMS', ctypes.c_uint32),
        ('dwFileVersionLS', ctypes.c_uint32),
        ('dwProductVersionMS', ctypes.c_uint32),
        ('dwProductVersionLS', ctypes.c_uint32),
        ('dwFileFlagsMask', ctypes.c_uint32),
        ('dwFileFlags', ctypes.c_uint32),
        ('dwFileOS', ctypes.c_uint32),
        ('dwFileType', ctypes.c_uint32),
        ('dwFileSubtype', ctypes.c_uint32),
        ('dwFileDateMS', ctypes.c_uint32),
        ('dwFileDateLS', ctypes.c_uint32),
    ]


def pe_file_version(path: Path) -> tuple[int, int, int, int]:
    """Read the PE fixed file version tuple (major, minor, build, revision) on Windows."""
    if os.name != 'nt':
        raise RuntimeError('pe_file_version requires Windows')
    dll = Path(path).resolve(strict=True)
    version_api = ctypes.WinDLL('version', use_last_error=True)
    version_api.GetFileVersionInfoSizeW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    version_api.GetFileVersionInfoSizeW.restype = ctypes.c_uint32
    version_api.GetFileVersionInfoW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    version_api.GetFileVersionInfoW.restype = ctypes.c_int
    version_api.VerQueryValueW.argtypes = [
        ctypes.c_void_p, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
    ]
    version_api.VerQueryValueW.restype = ctypes.c_int

    handle = ctypes.c_uint32(0)
    size = version_api.GetFileVersionInfoSizeW(str(dll), ctypes.byref(handle))
    if not size:
        raise ValueError(f'Missing Windows file version metadata: {dll}')
    buffer = ctypes.create_string_buffer(size)
    if not version_api.GetFileVersionInfoW(str(dll), 0, size, buffer):
        raise ValueError(f'Failed to read Windows file version metadata: {dll}')
    value_ptr = ctypes.c_void_p()
    value_len = ctypes.c_uint(0)
    if not version_api.VerQueryValueW(buffer, '\\', ctypes.byref(value_ptr), ctypes.byref(value_len)):
        raise ValueError(f'Missing VS_FIXEDFILEINFO block: {dll}')
    if value_len.value < ctypes.sizeof(_VSFixedFileInfo) or not value_ptr.value:
        raise ValueError(f'Invalid VS_FIXEDFILEINFO block: {dll}')
    info = _VSFixedFileInfo.from_address(value_ptr.value)
    if info.dwSignature != _VS_FIXEDFILEINFO_SIGNATURE:
        raise ValueError(f'Invalid VS_FIXEDFILEINFO signature in {dll}: {info.dwSignature:#x}')
    return (
        info.dwFileVersionMS >> 16,
        info.dwFileVersionMS & 0xFFFF,
        info.dwFileVersionLS >> 16,
        info.dwFileVersionLS & 0xFFFF,
    )


def _version_sort_key(path: Path) -> tuple[int, ...]:
    parts = []
    for item in path.name.split('.'):
        if not item.isdigit():
            return ()
        parts.append(int(item))
    return tuple(parts)


def find_windows_crt_dir() -> Path:
    """Locate the x64 Microsoft.VC145.CRT redistributable directory for Visual Studio 2026."""
    explicit = os.environ.get('TPMSHX_WINDOWS_CRT_DIR')
    if explicit is not None:
        if not explicit.strip():
            raise ValueError('TPMSHX_WINDOWS_CRT_DIR must name an existing Microsoft.VC145.CRT directory')
        directory = Path(explicit).expanduser().resolve(strict=True)
        if not directory.is_dir():
            raise ValueError(f'TPMSHX_WINDOWS_CRT_DIR is not a directory: {directory}')
        return directory

    redist_env = os.environ.get('VCToolsRedistDir')
    if redist_env and redist_env.strip():
        candidate = Path(redist_env).expanduser().resolve() / 'x64' / 'Microsoft.VC145.CRT'
        if candidate.is_dir():
            return candidate

    program_files_x86 = os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')
    vswhere = Path(program_files_x86) / 'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'
    if not vswhere.is_file():
        raise FileNotFoundError(
            f'Visual Studio Installer vswhere.exe is missing ({vswhere}); '
            'set TPMSHX_WINDOWS_CRT_DIR to x64/Microsoft.VC145.CRT'
        )
    result = subprocess.run(
        [
            str(vswhere),
            '-version', '[18.0,19.0)',
            '-latest',
            '-products', '*',
            '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
            '-property', 'installationPath',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    install_text = result.stdout.strip().splitlines()
    if not install_text or not install_text[0].strip():
        raise FileNotFoundError(
            'Visual Studio 2026 (18.x) with VC x64 tools is missing; '
            'set TPMSHX_WINDOWS_CRT_DIR to x64/Microsoft.VC145.CRT'
        )
    redist_root = Path(install_text[0].strip()) / 'VC' / 'Redist' / 'MSVC'
    if not redist_root.is_dir():
        raise FileNotFoundError(f'Visual Studio 2026 VC redistributable directory is missing: {redist_root}')
    version_dirs = sorted(
        (item for item in redist_root.iterdir() if item.is_dir() and _version_sort_key(item)),
        key=_version_sort_key,
        reverse=True,
    )
    for version_dir in version_dirs:
        candidate = version_dir / 'x64' / 'Microsoft.VC145.CRT'
        if candidate.is_dir() and all((candidate / name).is_file() for name in REQUIRED_CRT_DLLS):
            return candidate
    raise FileNotFoundError(f'Missing x64/Microsoft.VC145.CRT under {redist_root}')


def collect_windows_crt(
    crt_dir: Path | None = None,
    *,
    read_version: Callable[[Path], tuple[int, int, int, int]] | None = None,
) -> list[tuple[str, str]]:
    """Verify and return (source, '.') tuples for the required v145 (>= 14.52) CRT DLLs."""
    version_reader = pe_file_version if read_version is None else read_version
    directory = find_windows_crt_dir() if crt_dir is None else Path(crt_dir).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError(f'Windows CRT redistributable path is not a directory: {directory}')
    collected: list[tuple[str, str]] = []
    for name in REQUIRED_CRT_DLLS:
        dll = directory / name
        if not dll.is_file():
            raise FileNotFoundError(f'Missing required Windows v145 CRT DLL: {dll}')
        version = version_reader(dll)
        if version[:2] < MIN_CRT_VERSION:
            formatted = '.'.join(str(part) for part in version)
            minimum = '.'.join(str(part) for part in MIN_CRT_VERSION)
            raise ValueError(f'Windows CRT DLL {dll} has version {formatted}; require >= {minimum}')
        collected.append((str(dll), '.'))
    return collected


def reconcile_windows_crt_binaries(
    toc: Iterable[tuple[str, str, str]],
    crt_binaries: Iterable[tuple[str, str]],
) -> list[tuple[str, str, str]]:
    """Keep only the verified v145 CRT DLLs at the bundle root (_internal\\)."""
    verified = list(crt_binaries)
    managed = {PureWindowsPath(src).name.lower() for src, _ in verified}
    filtered = [
        entry for entry in toc
        if PureWindowsPath(entry[0]).name.lower() not in managed
    ]
    for src, destination in verified:
        name = PureWindowsPath(src).name
        dest = name if destination in ('', '.') else f'{destination}/{name}'
        filtered.append((dest, src, 'BINARY'))
    return filtered
