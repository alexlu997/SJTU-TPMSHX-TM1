"""Render and validate structured PR CI evidence without local paths or prose scraping.

Usage (from the repository root):

    python -m engineering.scripts.pr_evidence render --head <sha> [--pr <n>] [--run-id <id>] [--mode draft|final|main]
    python -m engineering.scripts.pr_evidence validate <pr_body.md> --head <sha> [--pr <n>] [--run-id <id> | --run-json <file>] [--mode draft|final|main]
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from engineering.scripts.check_docs import find_local_paths

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / '.cache/pre-push'
DEFAULT_REPO = 'alexlu997/SJTU-TPMSHX-TM1'
WORKFLOW_PATH = '.github/workflows/ci.yml'
REQUIRED_SUMMARY_JOBS = (
    'tests (macos-14, 3.13)',
    'tests (windows-2022, 3.12)',
    'tests (windows-2022, 3.13)',
    'minimal-postprocess',
)
SECTION_START = '<!-- tm1-pr-evidence:start -->'
SECTION_END = '<!-- tm1-pr-evidence:end -->'
META_START = '<!-- tm1-pr-evidence:meta'
META_END = '-->'
CHANNEL_STATES = frozenset({'not_run', 'not_applicable', 'passed', 'failed'})
_HEX_40 = re.compile(r'^[0-9a-f]{40}$', re.IGNORECASE)
_RUN_ID_FROM_URL = re.compile(r'/actions/runs/(\d+)(?:/|$)')
_REPO_FROM_URL = re.compile(r'github\.com/([^/]+/[^/]+)/actions/')


def _norm_sha(value):
    return str(value or '').strip().lower()


def _default_repo():
    try:
        url = subprocess.check_output(
            ['git', 'remote', 'get-url', 'origin'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return DEFAULT_REPO
    match = re.search(r'github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$', url)
    return match.group(1) if match else DEFAULT_REPO


def read_pre_push_record(record_path, expected_head):
    """Read and validate .cache/pre-push/<head>.txt for head match and pass verdict."""
    path = Path(record_path)
    if not path.is_file():
        raise ValueError(f'missing pre-push record: {path.name}')
    lines = path.read_text(encoding='utf-8').splitlines()
    if lines[-1:] != ['end of record'] or '' not in lines:
        raise ValueError(f'incomplete pre-push record: {path.name}')
    fields = dict(line.split(': ', 1) for line in lines[1:lines.index('')] if ': ' in line)
    if _norm_sha(fields.get('head', '')) != _norm_sha(expected_head):
        raise ValueError(f'pre-push record head mismatch: expected {expected_head}, got {fields.get("head")!r}')
    if fields.get('tree') != 'clean':
        raise ValueError(f'pre-push record tree is not clean: {fields.get("tree")!r}')
    if fields.get('verdict') != 'pass':
        raise ValueError(f'pre-push record verdict is not pass: {fields.get("verdict")!r}')
    return fields


def fetch_github_run(run_id, repo, *, pr_number=None):
    """Fetch workflow run metadata, all paginated job pages, and PR head/merge metadata."""
    run_raw = subprocess.check_output(
        ['gh', 'api', f'repos/{repo}/actions/runs/{run_id}'],
        cwd=ROOT, text=True, encoding='utf-8',
    )
    run_data = json.loads(run_raw)
    jobs_raw = subprocess.check_output(
        ['gh', 'api', '--paginate', '--slurp', f'repos/{repo}/actions/runs/{run_id}/jobs?filter=latest&per_page=100'],
        cwd=ROOT, text=True, encoding='utf-8',
    )
    pages = json.loads(jobs_raw)
    jobs = []
    total_count = None
    for page in pages:
        if isinstance(page, dict):
            if total_count is None and 'total_count' in page:
                total_count = int(page['total_count'])
            jobs.extend(page.get('jobs', []))
    bundle = dict(run_data)
    bundle['jobs'] = jobs
    if total_count is not None:
        bundle['total_count'] = total_count
    if pr_number is not None:
        pr_raw = subprocess.check_output(
            ['gh', 'api', f'repos/{repo}/pulls/{pr_number}'],
            cwd=ROOT, text=True, encoding='utf-8',
        )
        pr_info = json.loads(pr_raw)
        head_info = pr_info.get('head') or {}
        bundle['pull_request'] = {
            'number': pr_info.get('number'),
            'state': pr_info.get('state', ''),
            'head_sha': head_info.get('sha', ''),
            'head_ref': head_info.get('ref', ''),
            'merge_commit_sha': pr_info.get('merge_commit_sha') or '',
        }
    return bundle


def load_run_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _extract_pr_numbers(run_data):
    numbers = []
    for item in run_data.get('pull_requests') or ():
        if isinstance(item, int):
            numbers.append(item)
        elif isinstance(item, dict) and isinstance(item.get('number'), int):
            numbers.append(item['number'])
    return sorted(set(numbers))


def _extract_repo(run_data):
    repo_obj = run_data.get('repository')
    if isinstance(repo_obj, dict) and repo_obj.get('full_name'):
        return repo_obj['full_name']
    if isinstance(repo_obj, str) and repo_obj:
        return repo_obj
    url = run_data.get('html_url') or run_data.get('url') or ''
    match = _REPO_FROM_URL.search(url)
    return match.group(1) if match else None


def _job_run_id(job):
    raw = job.get('run_id')
    if isinstance(raw, int) and raw > 0:
        return raw
    url = job.get('html_url') or job.get('url') or ''
    match = _RUN_ID_FROM_URL.search(url)
    return int(match.group(1)) if match else None


def summarize_run(run_data, *, expected_head, mode, expected_pr=None, expected_repo=None, require_complete=True):
    """Verify run identity, pagination completeness, per-job ownership, PR/main binding, and summary jobs."""
    errors = []
    run_id = run_data.get('id') if run_data.get('id') is not None else run_data.get('databaseId')
    if not isinstance(run_id, int) or run_id <= 0:
        errors.append(f'missing or invalid run ID: {run_id!r}')
        run_id = None

    attempt = run_data.get('run_attempt') if run_data.get('run_attempt') is not None else run_data.get('attempt')
    if not isinstance(attempt, int) or attempt < 1:
        errors.append(f'missing or invalid run attempt: {attempt!r}')
        attempt = 1

    head_sha = _norm_sha(run_data.get('head_sha') or run_data.get('headSha') or '')
    event = run_data.get('event') or ''
    workflow_path = run_data.get('path') or run_data.get('workflow_path') or ''
    head_branch = run_data.get('head_branch') or run_data.get('headBranch') or ''
    status = run_data.get('status') or ''
    conclusion = run_data.get('conclusion')
    repo = _extract_repo(run_data)
    html_url = run_data.get('html_url') or run_data.get('url') or ''
    pr_numbers = _extract_pr_numbers(run_data)
    pr_info = run_data.get('pull_request')
    raw_jobs = run_data.get('jobs')

    if not repo:
        errors.append('missing repository identity in run payload')
    elif expected_repo and repo.lower() != expected_repo.lower():
        errors.append(f'repository mismatch: expected {expected_repo}, got {repo}')

    expected_url = f'https://github.com/{repo}/actions/runs/{run_id}' if (repo and run_id) else ''
    if not html_url:
        errors.append('missing run html_url in run payload')
    elif expected_url and html_url.rstrip('/') != expected_url:
        errors.append(f'run URL mismatch: expected {expected_url}, got {html_url}')

    if workflow_path != WORKFLOW_PATH:
        errors.append(f'workflow mismatch: expected {WORKFLOW_PATH!r}, got {workflow_path!r}')
    if not _HEX_40.fullmatch(head_sha) or head_sha != _norm_sha(expected_head):
        errors.append(f'run head_sha mismatch: expected {expected_head}, got {head_sha!r}')

    # Event and PR / merge-commit binding.
    if mode in ('draft', 'final'):
        if event != 'pull_request':
            errors.append(f'event mismatch for {mode} mode: expected pull_request, got {event!r}')
        if expected_pr is not None:
            if pr_numbers and expected_pr not in pr_numbers:
                errors.append(f'PR number conflicts with run pull_requests={pr_numbers} (expected #{expected_pr})')
            if mode == 'final' or not pr_numbers:
                if not isinstance(pr_info, dict):
                    errors.append(f'missing pull_request metadata to verify PR #{expected_pr} current head')
                else:
                    if pr_info.get('number') != expected_pr:
                        errors.append(f'pull_request number mismatch: expected #{expected_pr}, got {pr_info.get("number")!r}')
                    pr_head = _norm_sha(pr_info.get('head_sha', ''))
                    if pr_head != _norm_sha(expected_head):
                        errors.append(f'PR #{expected_pr} current head is {pr_head!r}, not {expected_head}')
                    if not pr_numbers and pr_info.get('head_ref') != head_branch:
                        errors.append(
                            f'PR #{expected_pr} head_ref {pr_info.get("head_ref")!r} does not match run branch {head_branch!r}'
                        )
    elif mode == 'main':
        if event != 'push':
            errors.append(f'event mismatch for main mode: expected push, got {event!r}')
        if head_branch != 'main':
            errors.append(f'head_branch mismatch for main mode: expected main, got {head_branch!r}')
        if expected_pr is not None:
            if not isinstance(pr_info, dict):
                errors.append(f'missing pull_request metadata to verify PR #{expected_pr} merge commit')
            else:
                if pr_info.get('number') != expected_pr:
                    errors.append(f'pull_request number mismatch: expected #{expected_pr}, got {pr_info.get("number")!r}')
                merge_sha = _norm_sha(pr_info.get('merge_commit_sha', ''))
                if not merge_sha or merge_sha != _norm_sha(expected_head):
                    errors.append(f'PR #{expected_pr} merge_commit_sha is {merge_sha!r}, not {expected_head}')

    # Pagination completeness and per-job ownership checks.
    if not isinstance(raw_jobs, list):
        raise ValueError('run payload is missing jobs list')
    total_count = run_data.get('total_count')
    if total_count is None:
        total_count = run_data.get('total_jobs_count')
    if not isinstance(total_count, int) or total_count < 0:
        errors.append('missing total_count in run jobs payload')
    elif len(raw_jobs) != total_count:
        errors.append(f'incomplete or corrupted jobs pagination: got {len(raw_jobs)} of {total_count} jobs')

    seen_job_ids = set()
    effective = {}
    for idx, job in enumerate(raw_jobs):
        if not isinstance(job, dict):
            errors.append(f'job entry #{idx} is not an object')
            continue
        name = job.get('name')
        job_id = job.get('id') if job.get('id') is not None else job.get('databaseId')
        if not name or not isinstance(job_id, int) or job_id <= 0:
            errors.append(f'job entry #{idx} missing name or valid id')
            continue
        if job_id in seen_job_ids:
            errors.append(f'duplicate job id {job_id} ({name})')
            continue
        seen_job_ids.add(job_id)

        j_run_id = _job_run_id(job)
        if run_id is not None and j_run_id != run_id:
            errors.append(f'job {name!r} (id {job_id}) belongs to run {j_run_id!r}, expected {run_id}')

        j_attempt = job.get('run_attempt') if job.get('run_attempt') is not None else job.get('attempt')
        if j_attempt is None:
            j_attempt = 1
        elif not isinstance(j_attempt, int) or j_attempt < 1 or j_attempt > attempt:
            errors.append(f'job {name!r} has out-of-range attempt {j_attempt!r} (run attempt is {attempt})')
            continue

        started = str(job.get('started_at') or job.get('startedAt') or '')
        completed = str(job.get('completed_at') or job.get('completedAt') or '')
        key = (j_attempt, job_id, started, completed)
        prev = effective.get(name)
        if prev is None or key >= prev[0]:
            effective[name] = (key, job)

    # Drop earlier-attempt skipped matrix placeholders when a later attempt expanded them (e.g. minimal-postprocess-run -> ubuntu-24.04 / 26.04).
    superseded = {
        name for name, (key, job) in effective.items()
        if key[0] < attempt and job.get('conclusion') == 'skipped'
        and any(other_name.startswith(name + ' (') and other_key[0] > key[0]
                for other_name, (other_key, _) in effective.items())
    }
    for name in superseded:
        del effective[name]

    counts = {'passed': 0, 'skipped': 0, 'failed': 0, 'cancelled': 0, 'timed_out': 0, 'in_progress': 0}
    for _, job in effective.values():
        j_status = job.get('status') or ''
        j_conc = job.get('conclusion')
        if j_status != 'completed':
            counts['in_progress'] += 1
        elif j_conc == 'success':
            counts['passed'] += 1
        elif j_conc == 'skipped':
            counts['skipped'] += 1
        elif j_conc == 'cancelled':
            counts['cancelled'] += 1
        elif j_conc == 'timed_out':
            counts['timed_out'] += 1
        else:
            counts['failed'] += 1

    required_summaries = {}
    for job_name in REQUIRED_SUMMARY_JOBS:
        entry = effective.get(job_name)
        if entry is None:
            required_summaries[job_name] = 'missing'
        else:
            job = entry[1]
            if job.get('status') != 'completed':
                required_summaries[job_name] = job.get('status') or 'in_progress'
            else:
                required_summaries[job_name] = str(job.get('conclusion') or 'unknown')

    if require_complete:
        if status != 'completed':
            errors.append(f'run is not completed: status={status!r}')
        if conclusion != 'success':
            errors.append(f'run conclusion is not success: conclusion={conclusion!r}')
        for bucket in ('failed', 'cancelled', 'timed_out', 'in_progress'):
            if counts[bucket] > 0:
                errors.append(f'effective jobs have {counts[bucket]} {bucket}')
        for job_name, state in required_summaries.items():
            if state != 'success':
                errors.append(f'required summary job {job_name!r} is {state!r} (expected success)')

    if errors:
        raise ValueError('; '.join(errors))

    return {
        'run_id': run_id,
        'attempt': attempt,
        'event': event,
        'head_sha': head_sha,
        'head_branch': head_branch,
        'repo': repo,
        'url': expected_url,
        'status': status,
        'conclusion': conclusion,
        'counts': counts,
        'required_summaries': required_summaries,
    }


def _validate_channel_field(channel_name, state, note):
    if state not in CHANNEL_STATES:
        raise ValueError(f'{channel_name} state must be one of {sorted(CHANNEL_STATES)}, got {state!r}')
    note_text = str(note or '').strip()
    if state == 'not_applicable' and not note_text:
        raise ValueError(f'{channel_name} with state not_applicable requires a non-empty note')
    if find_local_paths(note_text):
        raise ValueError(f'local absolute path in {channel_name} note')
    return {'state': state, 'note': note_text}


def _format_counts(counts):
    parts = [f'{counts["passed"]} passed', f'{counts["skipped"]} skipped', f'{counts["failed"]} failed']
    for extra in ('cancelled', 'timed_out', 'in_progress'):
        if counts[extra]:
            parts.append(f'{counts[extra]} {extra}')
    return ', '.join(parts)


def _format_ci_line(ci_meta):
    status = ci_meta['status']
    if status in ('pending CI', 'fill after merge', 'see PR body'):
        return status
    counts_text = _format_counts(ci_meta['counts'])
    run_link = f'[`{ci_meta["run_id"]}`]({ci_meta["url"]})'
    summaries = ', '.join(
        f'`{name}`={ci_meta["required_summaries"][name]}' for name in REQUIRED_SUMMARY_JOBS
    )
    prefix = 'Pass' if status == 'passed' else f'Status `{status}`'
    return f'{prefix} ({counts_text}; run {run_link}, attempt {ci_meta["attempt"]}; required summaries: {summaries})'


def _format_channel_line(channel_meta):
    state = channel_meta['state']
    note = channel_meta.get('note') or ''
    label = state.replace('_', ' ')
    return f'{label}: {note}' if note else label


def _render_section(meta):
    """Deterministically render the delimited evidence section from canonical metadata."""
    lines = [
        SECTION_START,
        '### Delivery evidence',
        '',
        f'- **PR CI**: {_format_ci_line(meta["pr_ci"])}',
        f'- **Merged-main CI**: {_format_ci_line(meta["merged_main_ci"])}',
        f'- **Desktop acceptance**: {_format_channel_line(meta["desktop_acceptance"])}',
        f'- **Experimental validation**: {_format_channel_line(meta["experimental_validation"])}',
    ]
    if meta.get('pre_push_summary'):
        lines.extend(['', '#### Pre-push check', f'- `{meta["pre_push_summary"]}`'])
    lines.extend([
        '',
        META_START,
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False),
        META_END,
        SECTION_END,
    ])
    return '\n'.join(lines) + '\n'


def render(
    *,
    head,
    mode='draft',
    pr=None,
    run_data=None,
    pre_push_record_path=None,
    expected_repo=None,
    desktop_state='not_run',
    desktop_note='',
    expval_state='not_run',
    expval_note='',
):
    """Render deterministic Markdown delivery evidence with UTF-8 canonical JSON metadata."""
    head_norm = _norm_sha(head)
    if not _HEX_40.fullmatch(head_norm):
        raise ValueError(f'head must be a 40-char hex commit SHA, got {head!r}')

    pre_push_summary = None
    if pre_push_record_path:
        pre_push_summary = read_pre_push_record(pre_push_record_path, head_norm).get('summary', '').strip()
        if not pre_push_summary:
            raise ValueError(f'pre-push record missing summary: {Path(pre_push_record_path).name}')
    elif mode in ('draft', 'final'):
        rec_path = RECORDS / f'{head_norm}.txt'
        pre_push_summary = read_pre_push_record(rec_path, head_norm).get('summary', '').strip()
        if not pre_push_summary:
            raise ValueError(f'pre-push record missing summary: {rec_path.name}')

    if mode == 'final' and (pr is None or run_data is None):
        raise ValueError('render --mode final requires --pr and --run-id/--run-json')
    if mode == 'main' and (pr is None or run_data is None):
        raise ValueError('render --mode main requires --pr and --run-id/--run-json')

    pr_ci = {'status': 'pending CI'}
    merged_main_ci = {'status': 'fill after merge'}
    if run_data is not None:
        summary = summarize_run(
            run_data,
            expected_head=head_norm,
            mode=mode,
            expected_pr=pr,
            expected_repo=expected_repo,
            require_complete=mode in ('final', 'main'),
        )
        ci_block = {
            'status': 'passed' if summary['status'] == 'completed' and summary['conclusion'] == 'success'
            else (summary['conclusion'] or summary['status'] or 'pending CI'),
            'run_id': summary['run_id'],
            'attempt': summary['attempt'],
            'event': summary['event'],
            'head_sha': summary['head_sha'],
            'repo': summary['repo'],
            'url': summary['url'],
            'counts': summary['counts'],
            'required_summaries': summary['required_summaries'],
        }
        if mode == 'main':
            merged_main_ci = ci_block
            pr_ci = {'status': 'see PR body'}
        else:
            pr_ci = ci_block

    meta = {
        'schema_version': 2,
        'mode': mode,
        'head': head_norm,
        'pr': pr,
        'pre_push_summary': pre_push_summary,
        'pr_ci': pr_ci,
        'merged_main_ci': merged_main_ci,
        'desktop_acceptance': _validate_channel_field('desktop_acceptance', desktop_state, desktop_note),
        'experimental_validation': _validate_channel_field('experimental_validation', expval_state, expval_note),
    }
    rendered = _render_section(meta)
    local_hits = find_local_paths(rendered)
    if local_hits:
        raise ValueError(f'rendered output contains local absolute path: {local_hits[0]}')
    return rendered


def _extract_section_and_meta(pr_body_text):
    sec_pattern = re.compile(re.escape(SECTION_START) + r'.*?' + re.escape(SECTION_END), re.DOTALL)
    sections = sec_pattern.findall(pr_body_text)
    if len(sections) != 1:
        raise ValueError(f'expected exactly 1 {SECTION_START} ... {SECTION_END} section, found {len(sections)}')
    section = sections[0]
    meta_pattern = re.compile(re.escape(META_START) + r'\s*(\{.*?\})\s*' + re.escape(META_END), re.DOTALL)
    metas = meta_pattern.findall(section)
    if len(metas) != 1:
        raise ValueError(f'expected exactly 1 {META_START} metadata block inside section, found {len(metas)}')
    try:
        meta = json.loads(metas[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f'invalid JSON in {META_START} metadata block: {exc}') from exc
    if not isinstance(meta, dict):
        raise ValueError('evidence metadata block must be a JSON object')
    return section, meta


def _check_decoded_local_paths(obj, errors, path='meta'):
    if isinstance(obj, str):
        for _, hit in find_local_paths(obj):
            errors.append(f'{path}: local absolute path or file URI not allowed ({hit})')
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _check_decoded_local_paths(value, errors, f'{path}.{key}')
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            _check_decoded_local_paths(value, errors, f'{path}[{idx}]')


def validate(
    pr_body_text,
    *,
    head,
    mode='final',
    pr=None,
    run_data=None,
    expected_repo=None,
):
    """Validate a PR body or post-merge comment against external CI identity and deterministic rendering."""
    errors = []
    head_norm = _norm_sha(head)
    if not _HEX_40.fullmatch(head_norm):
        return [f'head must be a 40-char hex commit SHA, got {head!r}']

    for lineno, hit in find_local_paths(pr_body_text):
        errors.append(f'line {lineno}: local absolute path or file URI not allowed ({hit})')

    try:
        section, meta = _extract_section_and_meta(pr_body_text)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    _check_decoded_local_paths(meta, errors)

    if meta.get('schema_version') != 2:
        errors.append(f'unsupported schema_version: {meta.get("schema_version")!r}')
    if meta.get('mode') != mode:
        errors.append(f'metadata mode mismatch: expected {mode!r}, got {meta.get("mode")!r}')
    if _norm_sha(meta.get('head', '')) != head_norm:
        errors.append(f'metadata head mismatch: expected {head_norm}, got {meta.get("head")!r}')

    for ch_key in ('desktop_acceptance', 'experimental_validation'):
        ch = meta.get(ch_key)
        if not isinstance(ch, dict):
            errors.append(f'missing structured {ch_key} object')
        else:
            try:
                _validate_channel_field(ch_key, ch.get('state'), ch.get('note'))
            except ValueError as exc:
                errors.append(str(exc))

    # Mode-specific CI identity verification against external run_data.
    if mode == 'final':
        if pr is None:
            errors.append('validate --mode final requires --pr <number>')
        elif meta.get('pr') != pr:
            errors.append(f'metadata PR number mismatch: expected {pr}, got {meta.get("pr")!r}')
        pre_push_summary = str(meta.get('pre_push_summary') or '').strip()
        expected_prefix = f'Pre-push light check: pass at {head_norm[:12]}'
        if not pre_push_summary.startswith(expected_prefix):
            errors.append(
                f'final mode requires a passing pre_push_summary starting with {expected_prefix!r}'
            )
        if run_data is None:
            errors.append('validate --mode final requires --run-id or --run-json')
        else:
            try:
                summary = summarize_run(
                    run_data,
                    expected_head=head_norm,
                    mode='final',
                    expected_pr=pr,
                    expected_repo=expected_repo,
                    require_complete=True,
                )
            except ValueError as exc:
                errors.append(f'PR CI verification failed: {exc}')
            else:
                expected_pr_ci = {
                    'status': 'passed',
                    'run_id': summary['run_id'],
                    'attempt': summary['attempt'],
                    'event': summary['event'],
                    'head_sha': summary['head_sha'],
                    'repo': summary['repo'],
                    'url': summary['url'],
                    'counts': summary['counts'],
                    'required_summaries': summary['required_summaries'],
                }
                if meta.get('pr_ci') != expected_pr_ci:
                    errors.append('metadata pr_ci does not match verified GitHub Actions run')
        if meta.get('merged_main_ci') != {'status': 'fill after merge'}:
            errors.append('final mode requires merged_main_ci status to be "fill after merge"')
    elif mode == 'main':
        if pr is None:
            errors.append('validate --mode main requires --pr <number>')
        elif meta.get('pr') != pr:
            errors.append(f'metadata PR number mismatch: expected {pr}, got {meta.get("pr")!r}')
        if meta.get('pr_ci') != {'status': 'see PR body'}:
            errors.append('main mode requires pr_ci status to be "see PR body"')
        if run_data is None:
            errors.append('validate --mode main requires --run-id or --run-json')
        else:
            try:
                summary = summarize_run(
                    run_data,
                    expected_head=head_norm,
                    mode='main',
                    expected_pr=pr,
                    expected_repo=expected_repo,
                    require_complete=True,
                )
            except ValueError as exc:
                errors.append(f'Merged-main CI verification failed: {exc}')
            else:
                expected_main_ci = {
                    'status': 'passed',
                    'run_id': summary['run_id'],
                    'attempt': summary['attempt'],
                    'event': summary['event'],
                    'head_sha': summary['head_sha'],
                    'repo': summary['repo'],
                    'url': summary['url'],
                    'counts': summary['counts'],
                    'required_summaries': summary['required_summaries'],
                }
                if meta.get('merged_main_ci') != expected_main_ci:
                    errors.append('metadata merged_main_ci does not match verified GitHub Actions run')
    elif mode == 'draft':
        if meta.get('merged_main_ci') != {'status': 'fill after merge'}:
            errors.append('draft mode requires merged_main_ci status to be "fill after merge"')
        if run_data is None:
            if meta.get('pr_ci') != {'status': 'pending CI'}:
                errors.append('draft mode without --run-id/--run-json requires pr_ci status to be "pending CI"')
        else:
            try:
                summary = summarize_run(
                    run_data,
                    expected_head=head_norm,
                    mode='draft',
                    expected_pr=pr,
                    expected_repo=expected_repo,
                    require_complete=False,
                )
            except ValueError as exc:
                errors.append(f'PR CI verification failed: {exc}')
            else:
                pr_ci = meta.get('pr_ci') or {}
                if pr_ci.get('status') != 'pending CI':
                    expected_pr_ci = {
                        'status': 'passed' if summary['status'] == 'completed' and summary['conclusion'] == 'success'
                        else (summary['conclusion'] or summary['status'] or 'pending CI'),
                        'run_id': summary['run_id'],
                        'attempt': summary['attempt'],
                        'event': summary['event'],
                        'head_sha': summary['head_sha'],
                        'repo': summary['repo'],
                        'url': summary['url'],
                        'counts': summary['counts'],
                        'required_summaries': summary['required_summaries'],
                    }
                    if pr_ci != expected_pr_ci:
                        errors.append('metadata pr_ci does not match verified GitHub Actions run')

    # Deterministic section check: visible text inside delimiters must match canonical rendering of metadata.
    if not errors:
        try:
            expected_section = _render_section(meta).strip()
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f'unable to render metadata deterministically: {exc}')
        else:
            if section.replace('\r\n', '\n').strip() != expected_section:
                errors.append('visible evidence section does not match deterministic rendering of verified metadata')

    return errors


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p_render = sub.add_parser('render', help='Render deterministic Markdown PR evidence section')
    p_render.add_argument('--head', required=True, help='40-char commit SHA being reported')
    p_render.add_argument('--pr', type=int, help='pull request number')
    run_src_r = p_render.add_mutually_exclusive_group()
    run_src_r.add_argument('--run-id', type=int, help='GitHub Actions run ID to fetch via gh api')
    run_src_r.add_argument('--run-json', type=Path, help='saved GitHub Actions run+jobs JSON file')
    p_render.add_argument('--mode', choices=('draft', 'final', 'main'), default='draft')
    p_render.add_argument('--pre-push-record', type=Path, help='path to .cache/pre-push/<head>.txt')
    p_render.add_argument('--repo', help='GitHub owner/repo (defaults to origin remote)')
    p_render.add_argument('--desktop-state', choices=sorted(CHANNEL_STATES), default='not_run')
    p_render.add_argument('--desktop-note', default='', help='short public note for Desktop acceptance')
    p_render.add_argument('--expval-state', choices=sorted(CHANNEL_STATES), default='not_run')
    p_render.add_argument('--expval-note', default='', help='short public note for Experimental validation')

    p_val = sub.add_parser('validate', help='Validate a PR body or post-merge comment')
    p_val.add_argument('pr_body', help='path to PR body Markdown file, or "-" for stdin')
    p_val.add_argument('--head', required=True, help='expected 40-char commit SHA')
    p_val.add_argument('--pr', type=int, help='expected pull request number (required in final and main modes)')
    run_src_v = p_val.add_mutually_exclusive_group()
    run_src_v.add_argument('--run-id', type=int, help='GitHub Actions run ID to fetch via gh api')
    run_src_v.add_argument('--run-json', type=Path, help='saved GitHub Actions run+jobs JSON file')
    p_val.add_argument('--mode', choices=('draft', 'final', 'main'), default='final')
    p_val.add_argument('--repo', help='GitHub owner/repo (defaults to origin remote)')
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    repo = args.repo or _default_repo()
    try:
        run_data = None
        if args.run_id is not None:
            run_data = fetch_github_run(args.run_id, repo, pr_number=args.pr)
        elif args.run_json is not None:
            run_data = load_run_json(args.run_json)

        if args.command == 'render':
            output = render(
                head=args.head,
                mode=args.mode,
                pr=args.pr,
                run_data=run_data,
                pre_push_record_path=args.pre_push_record,
                expected_repo=repo,
                desktop_state=args.desktop_state,
                desktop_note=args.desktop_note,
                expval_state=args.expval_state,
                expval_note=args.expval_note,
            )
            print(output, end='')
            return 0

        body_text = sys.stdin.read() if args.pr_body == '-' else Path(args.pr_body).read_text(encoding='utf-8')
    except (OSError, ValueError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        print(f'pr_evidence {args.command} error: {exc}', file=sys.stderr)
        return 1

    errors = validate(
        body_text,
        head=args.head,
        mode=args.mode,
        pr=args.pr,
        run_data=run_data,
        expected_repo=repo,
    )
    if errors:
        for err in errors:
            print(f'pr_evidence validate error: {err}', file=sys.stderr)
        return 1
    print(f'PR evidence valid ({args.mode} mode, head {args.head[:12]})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
