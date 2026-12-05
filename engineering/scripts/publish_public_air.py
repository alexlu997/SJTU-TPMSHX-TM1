"""Publish four saved files from the tracked public 2D air input."""
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

from tm1.applications.result_adapter import validate_result_metrics
from tm1.file_io.case_io import load_case_header
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.public_records import FORMAT
from tm1.file_io.result_io import load_result_header
from tm1.file_io.text_file import write_json


AIR_INPUT = 'examples/three_module/air_2d.json'
AIR_FILES = {'file': 'results.h5', 'case_manifest': 'case.yaml',
             'case_payload': 'case.h5', 'metrics_file': 'metrics.json'}


def publish(checkout: Path, destination: Path):
    """Publish a new immutable snapshot after the CLI run and identity checks succeed."""
    if destination.exists():
        raise FileExistsError('The public record publication already exists.')
    source = checkout / AIR_INPUT
    if (source.is_symlink() or (checkout / 'data/raw_data').exists() or (checkout / '.env').exists()):
        raise ValueError('Use a dedicated public checkout.')
    tracked = subprocess.check_output(['git', 'rev-parse', 'HEAD:' + AIR_INPUT], cwd=checkout)
    current = subprocess.check_output(['git', 'hash-object', '--path=' + AIR_INPUT, AIR_INPUT], cwd=checkout)
    if current != tracked:
        raise ValueError('The public air input differs from the tracked source.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='tm1-public-', dir=destination.parent) as temporary:
        staging = Path(temporary)
        output = staging / 'run'
        subprocess.run([sys.executable, '-X', 'utf8', str(checkout / 'main.py'), 'run', AIR_INPUT, str(output),
                        '--case-id', 'air-2d'], cwd=checkout, check=True)
        case = load_case_header(output / AIR_FILES['case_manifest'], output / AIR_FILES['case_payload'])
        field = load_result_header(output / AIR_FILES['file'])
        if case.case_id != 'air-2d' or field.case_id != case.case_id or case.dimension != field.grid['dimension']:
            raise ValueError('The saved public case and result do not match.')
        validate_result_metrics(field, load_metrics(output / AIR_FILES['metrics_file']))

        publication = staging / 'publication'
        air = publication / 'air-2d'
        air.mkdir(parents=True)
        for name in AIR_FILES.values():
            path = air / name
            shutil.copyfile(output / name, path)
            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        entry = {role: 'air-2d/' + name for role, name in AIR_FILES.items()}
        manifest = publication / 'manifest.json'
        write_json(manifest, dict(format=FORMAT, entries=[dict(kind='field_result', origin='air_2d', **entry)]))
        manifest.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        publication.rename(destination)


if __name__ == '__main__':
    root = Path.cwd()
    publish(root, root / '.cache/agent-public')
