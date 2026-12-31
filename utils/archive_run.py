#%% Imports
"""Run in the simulation environment: python wake2027/archive_run.py --raw raw/<case> --purpose 'Figure 1'.
Moves a completed run into archieve/. Use --copy to retain working raw output;
use --verify archieve/<case>/<run_id> to check an existing archive.
"""

import argparse
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import shutil
import stat
import sys

project = Path(__file__).resolve().parent
sys.path[:0] = [str(project.parent), str(project.parent / 'reference_repos/eddyson/src'),
                str(project.parent / 'reference_repos/wifi-flex/src')]
from eddyson.io.files import write_text
from wake2027.utils.helpers import archive_checksums, archive_run

#%% Select a completed working run or verify an existing archive
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw', type=Path, help='Case directory relative to wake2027, or an absolute path')
parser.add_argument('--purpose', help='Publication purpose or figure/table description')
parser.add_argument('--figure', action='append', default=[], help='Figure/table reference; repeat as needed')
parser.add_argument('--copy', action='store_true', help='Copy instead of moving the working raw output')
parser.add_argument('--verify', type=Path, help='Archive directory relative to wake2027, or an absolute path')
args = parser.parse_args()
if args.verify:
    directory = (project / args.verify).resolve()
    expected = json.loads((directory / 'checksums.json').read_text())
    if archive_checksums(directory) != expected:
        raise RuntimeError(f'Archive verification failed: {directory}')
    print('Verified:', directory)
else:
    if args.raw is None or not args.purpose:
        parser.error('--raw and --purpose are required when archiving')
    raw_path = (project / args.raw).absolute()
    raw_path.relative_to(project / 'raw')
    info_path = raw_path / 'raw_info.json'
    if info_path.is_file():
        run_info = json.loads(info_path.read_text())
        if run_info.get('legacy_layout'):
            raw_path = raw_path / run_info['run_id']
        elif run_info['status'] != 'completed':
            raise ValueError('Only completed runs can be archived')
    elif re.fullmatch(r'\d{8}[tT]\d{6}_\d{6}[zZ]', raw_path.name):
        run_info = dict(run_id=raw_path.name)
    else:
        parser.error('Select a managed case or an explicitly validated historical run')
    # Freeze scripts and figure data once for this archive operation.
    snapshot = project / 'archieve/analysis' / datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%S_%fz')
    snapshot.mkdir(parents=True)
    for source in (*project.glob('*.py'), *project.glob('*.yaml'), *project.joinpath('post').glob('*.ipynb'),
                   *project.joinpath('post').glob('*.py'), *project.joinpath('post').glob('*.yaml')):
        destination = snapshot / source.relative_to(project)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    shutil.copytree(project / 'post/plots', snapshot / 'post/plots')
    for source in (project / 'post/data').glob('*' + run_info['run_id'] + '*.json'):
        destination = snapshot / 'post/data' / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    destination = archive_run(project, raw_path, purpose=args.purpose, figures=args.figure,
                              move=not args.copy, snapshot=str(snapshot.relative_to(project)))
    write_text(snapshot / 'checksums.json', json.dumps(archive_checksums(snapshot), indent=2) + '\n')
    for path in snapshot.rglob('*'):
        if not path.is_symlink():
            path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)
    snapshot.chmod(0o555)
    index_path = project / 'archieve/publication.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {'run_paths': {}}
    manifest = json.loads((destination / 'manifest.json').read_text())
    index['run_paths'][manifest['case']] = str(destination / 'raw')
    index.setdefault('archives', {})[manifest['case'] + '/' + manifest['run_id']] = str(destination / 'raw')
    if manifest['case'] == 'precursor':
        precursor = next((destination / 'raw').rglob('precursor.yaml'))
        index['precursor_manifest'] = str(precursor)
    if manifest['case'].startswith('sheared_turbulent/'):
        index.setdefault('analysis_inputs', {})['sheared_turbulent'] = str(snapshot / 'inputs_sheared_turbulent.yaml')
    index['analysis_snapshot'] = str(snapshot.relative_to(project))
    write_text(index_path, json.dumps(index, indent=2) + '\n')
    print('Archived and verified:', destination)
