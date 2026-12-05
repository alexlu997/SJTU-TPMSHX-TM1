"""Locate, verify, and reconcile Windows Visual Studio 2026 (v145) CRT DLLs for desktop packaging."""
from __future__ import annotations

from collections.abc import Callable, Iterable
import ctypes
import hashlib
import os
from pathlib import Path, PureWindowsPath
import struct
import subprocess

REQUIRED_CRT_DLLS = ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')
MIN_CRT_VERSION = (14, 52)
IMAGE_FILE_MACHINE_AMD64 = 0x8664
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


def pe_machine(path: Path) -> int:
    """Read the PE COFF Machine header field from a Windows executable or DLL."""
    binary = Path(path).resolve(strict=True)
    with binary.open('rb') as stream:
        dos_header = stream.read(64)
        if len(dos_header) < 64 or dos_header[:2] != b'MZ':
            raise ValueError(f'Missing DOS MZ header in PE binary: {binary}')
        pe_offset = struct.unpack_from('<I', dos_header, 0x3C)[0]
        stream.seek(pe_offset)
        pe_header = stream.read(6)
    if len(pe_header) < 6 or pe_header[:4] != b'PE\x00\x00':
        raise ValueError(f'Missing PE signature in binary: {binary}')
    return int(struct.unpack_from('<H', pe_header, 4)[0])


def _file_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _verify_crt_binary(
    dll: Path,
    *,
    read_version: Callable[[Path], tuple[int, int, int, int]],
    read_machine: Callable[[Path], int],
) -> tuple[tuple[int, int, int, int], int]:
    machine = read_machine(dll)
    if machine != IMAGE_FILE_MACHINE_AMD64:
        raise ValueError(
            f'Windows CRT DLL {dll} has PE machine {machine:#06x}; '
            f'require x64 ({IMAGE_FILE_MACHINE_AMD64:#06x})'
        )
    version = read_version(dll)
    if version[:2] < MIN_CRT_VERSION:
        formatted = '.'.join(str(part) for part in version)
        minimum = '.'.join(str(part) for part in MIN_CRT_VERSION)
        raise ValueError(f'Windows CRT DLL {dll} has version {formatted}; require >= {minimum}')
    return version, machine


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
    read_machine: Callable[[Path], int] | None = None,
) -> list[tuple[str, str]]:
    """Verify and return (source, '.') tuples for the required x64 v145 (>= 14.52) CRT DLLs."""
    version_reader = pe_file_version if read_version is None else read_version
    machine_reader = pe_machine if read_machine is None else read_machine
    directory = find_windows_crt_dir() if crt_dir is None else Path(crt_dir).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError(f'Windows CRT redistributable path is not a directory: {directory}')
    collected: list[tuple[str, str]] = []
    for name in REQUIRED_CRT_DLLS:
        dll = directory / name
        if not dll.is_file():
            raise FileNotFoundError(f'Missing required Windows v145 CRT DLL: {dll}')
        _verify_crt_binary(dll, read_version=version_reader, read_machine=machine_reader)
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


def verify_collected_windows_crt(
    bundle_root: Path,
    crt_binaries: Iterable[tuple[str, str]],
    *,
    contents_directory: str = '_internal',
    read_version: Callable[[Path], tuple[int, int, int, int]] | None = None,
    read_machine: Callable[[Path], int] | None = None,
) -> list[dict[str, object]]:
    """Verify collected CRT DLLs at _internal root against their verified x64 sources."""
    version_reader = pe_file_version if read_version is None else read_version
    machine_reader = pe_machine if read_machine is None else read_machine
    root = Path(bundle_root).resolve(strict=True)
    internal = root / contents_directory
    if not internal.is_dir():
        raise FileNotFoundError(f'Missing collected desktop contents directory: {internal}')

    sources: dict[str, Path] = {}
    for src, _ in crt_binaries:
        source_path = Path(src).expanduser().resolve(strict=True)
        sources[source_path.name.lower()] = source_path
    if set(sources) != set(REQUIRED_CRT_DLLS):
        missing = sorted(set(REQUIRED_CRT_DLLS) - set(sources))
        extra = sorted(set(sources) - set(REQUIRED_CRT_DLLS))
        raise ValueError(f'Unexpected collected CRT source set: missing={missing}, extra={extra}')

    def _raise_walk_error(error: OSError) -> None:
        failed_path = getattr(error, 'filename', None)
        if failed_path:
            try:
                location = Path(failed_path).resolve(strict=False).relative_to(root).as_posix()
            except ValueError:
                location = str(failed_path)
        else:
            location = '.'
        raise OSError(f'Cannot enumerate collected desktop directory {location}: {error}') from error

    matches: dict[str, list[Path]] = {name: [] for name in REQUIRED_CRT_DLLS}
    for directory, _, filenames in root.walk(on_error=_raise_walk_error):
        for filename in filenames:
            key = filename.lower()
            if key in matches:
                matches[key].append(directory / filename)

    records: list[dict[str, object]] = []
    for name in REQUIRED_CRT_DLLS:
        found = sorted(matches[name], key=lambda item: item.relative_to(root).as_posix().lower())
        if not found:
            raise FileNotFoundError(f'Missing collected Windows CRT DLL under {root}: {name}')
        if len(found) > 1:
            rels = [item.relative_to(root).as_posix() for item in found]
            raise ValueError(f'Duplicate Windows CRT base name {name} under {root}: {rels}')
        product = found[0]
        rel = product.relative_to(root).as_posix()
        if product.parent != internal:
            raise ValueError(
                f'Collected Windows CRT DLL {name} must reside at {contents_directory} root, found {rel}'
            )
        source = sources[name]
        source_version, _ = _verify_crt_binary(source, read_version=version_reader, read_machine=machine_reader)
        product_version, machine = _verify_crt_binary(product, read_version=version_reader, read_machine=machine_reader)
        if product_version != source_version:
            raise ValueError(
                f'Collected Windows CRT DLL {rel} version {product_version} differs from source {source_version}'
            )
        source_sha = _file_sha256(source)
        product_sha = _file_sha256(product)
        if product_sha != source_sha:
            raise ValueError(
                f'Collected Windows CRT DLL {rel} SHA-256 {product_sha} differs from source {source_sha}'
            )
        records.append({
            'name': product.name,
            'rel_path': rel,
            'source': str(source),
            'version': '.'.join(str(part) for part in product_version),
            'machine': f'{machine:#06x}',
            'sha256': product_sha,
            'size': product.stat().st_size,
        })
    return records
