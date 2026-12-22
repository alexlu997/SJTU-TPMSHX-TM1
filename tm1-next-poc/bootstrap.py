"""Extract the official MSVC tools without modifying Windows or the user profile."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tomllib

TOOLS = Path('tools')
PKG = tomllib.loads((TOOLS / 'stable.toml').read_text())['pkg']


def extract(name):
    record = PKG[name]['target']['x86_64-pc-windows-msvc']
    archive = TOOLS / record['xz_url'].split('/')[-1]
    if not archive.exists():
        subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '180',
                        record['xz_url'], '-o', str(archive)], check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != record['xz_hash']:
        raise ValueError(f'Invalid archive: {archive}')
    with tarfile.open(archive) as source:
        for member in source:
            parts = member.name.split('/', 2)
            if len(parts) == 3 and parts[2].startswith(('bin/', 'lib/')) and member.isfile():
                member.name = parts[2]
                source.extract(member, TOOLS / 'rust', filter='data')
    print('Verified and extracted', archive, flush=True)


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(extract, ('rustc', 'rust-std', 'cargo', 'rustfmt-preview')))
