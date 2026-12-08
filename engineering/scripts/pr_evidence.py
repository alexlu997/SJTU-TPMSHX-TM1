"""Render and validate structured PR delivery evidence without local paths or prose scraping.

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
CHANNEL_LABELS = (
    ('pr_ci', 'PR CI'),
    ('merged_main_ci', 'Merged-main CI'),
    ('desktop_acceptance', 'Desktop acceptance'),
    ('experimental_validation', 'Experimental validation'),
)
BLOCK_START = '<!-- tm1-pr-evidence:start'
BLOCK_END = 'tm1-pr-evidence:end -->'
_CHANNEL_ALIASES = {
    'desktop': 'desktop_acceptance',
    'desktop_acceptance': 'desktop_acceptance',
    'experimental': 'experimental_validation',
    'experimental_validation': 'experimental_validation',
}
_VALID_VERDICTS = frozenset({'passed', 'failed', 'not_applicable', 'not_run'})
_HEX_RE = re.compile(r'^[0-9a-f]{7,40}$', re.IGNORECASE)
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$', re.IGNORECASE)


def _normalize_sha(value):
    return str(value or '').strip().lower()


def _sha_matches(left, right):
    a, b = _normalize_sha(left), _normalize_sha(right)
    if not a or not b:
        return False
    if len(a) == len(b):
        return a == b
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    return len(shorter) >= 7 and longer.startswith(shorter)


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
    if not _sha_matches(fields.get('head', ''), expected_head):
        raise ValueError(
            f'pre-push record head mismatch: expected {expected_head}, got {fields.get("head")!r}'
        )
    if fields.get('tree') != 'clean':
        raise ValueError(f'pre-push record tree is not clean: {fields.get("tree")!r}')
    if fields.get('verdict') != 'pass':
        raise ValueError(f'pre-push record verdict is not pass: {fields.get("verdict")!r}')
    return fields


def fetch_github_run(run_id, repo, pr_number=None):
    """Fetch workflow run metadata, all paginated job pages, and PR head metadata if needed."""
    run_raw = subprocess.check_output(
        ['gh', 'api', f'repos/{repo}/actions/runs/{run_id}'],
        cwd=ROOT, text=True, encoding='utf-8',
    )
    run_data = json.loads(run_raw)
    jobs_raw = subprocess.check_output(
        ['gh', 'api', '--paginate', '--slurp', f'repos/{repo}/actions/runs/{run_id}/jobs?filter=all&per_page=100'],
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
    # GitHub clears run.pull_requests after a PR is merged or its branch is deleted; resolve via /pulls/<n>.
    if pr_number is not None and pr_number not in _extract_pr_numbers(bundle):
        pr_raw = subprocess.check_output(
            ['gh', 'api', f'repos/{repo}/pulls/{pr_number}'],
            cwd=ROOT, text=True, encoding='utf-8',
        )
        pr_info = json.loads(pr_raw)
        head_info = pr_info.get('head') or {}
        bundle['resolved_pr'] = {
            'number': pr_info.get('number'),
            'head_sha': head_info.get('sha', ''),
            'head_ref': head_info.get('ref', ''),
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
    match = re.search(r'github\.com/([^/]+/[^/]+)/actions/', url)
    return match.group(1) if match else None


def _merge_effective_jobs(raw_jobs):
    """Select the latest attempt per job name across partial reruns."""
    effective = {}
    for job in raw_jobs:
        name = job.get('name')
        if not name:
            continue
        attempt = int(job.get('run_attempt') or job.get('attempt') or 1)
        job_id = int(job.get('id') or job.get('databaseId') or 0)
        started = str(job.get('started_at') or job.get('startedAt') or '')
        completed = str(job.get('completed_at') or job.get('completedAt') or '')
        key = (attempt, job_id, started, completed)
        prev = effective.get(name)
        if prev is None or key >= prev[0]:
            effective[name] = (key, job)
    return {name: job for name, (_, job) in effective.items()}


def summarize_run(run_data, *, expected_head, mode, expected_pr=None, expected_repo=None, require_complete=True):
    """Verify run metadata, pagination completeness, event binding, and required summary jobs."""
    errors = []
    run_id = run_data.get('id') or run_data.get('databaseId')
    attempt = int(run_data.get('run_attempt') or run_data.get('attempt') or 1)
    head_sha = _normalize_sha(run_data.get('head_sha') or run_data.get('headSha') or '')
    event = run_data.get('event') or ''
    workflow_path = run_data.get('path') or run_data.get('workflow_path') or ''
    head_branch = run_data.get('head_branch') or run_data.get('headBranch') or ''
    status = run_data.get('status') or ''
    conclusion = run_data.get('conclusion')
    repo = _extract_repo(run_data)
    pr_numbers = _extract_pr_numbers(run_data)
    raw_jobs = run_data.get('jobs')

    if not isinstance(raw_jobs, list):
        raise ValueError('run payload is missing jobs list')

    total_count = run_data.get('total_count')
    if total_count is None:
        total_count = run_data.get('total_jobs_count')
    if total_count is not None and len(raw_jobs) < int(total_count):
        errors.append(f'truncated jobs list: got {len(raw_jobs)} of {total_count} jobs')

    if expected_repo and repo and repo.lower() != expected_repo.lower():
        errors.append(f'repository mismatch: expected {expected_repo}, got {repo}')
    if workflow_path != WORKFLOW_PATH:
        errors.append(f'workflow mismatch: expected {WORKFLOW_PATH!r}, got {workflow_path!r}')
    if not _sha_matches(head_sha, expected_head):
        errors.append(f'run head_sha mismatch: expected {expected_head}, got {head_sha!r}')

    if mode in ('draft', 'final'):
        if event != 'pull_request':
            errors.append(f'event mismatch for {mode} mode: expected pull_request, got {event!r}')
        if expected_pr is not None and expected_pr not in pr_numbers:
            resolved_pr = run_data.get('resolved_pr')
            resolved_ok = (
                isinstance(resolved_pr, dict)
                and resolved_pr.get('number') == expected_pr
                and _sha_matches(resolved_pr.get('head_sha', ''), head_sha)
                and resolved_pr.get('head_ref') == head_branch
            )
            if not resolved_ok:
                errors.append(f'PR number mismatch: expected #{expected_pr}, run pull_requests={pr_numbers}')
    elif mode == 'main':
        if event != 'push':
            errors.append(f'event mismatch for main mode: expected push, got {event!r}')
        if head_branch != 'main':
            errors.append(f'head_branch mismatch for main mode: expected main, got {head_branch!r}')

    effective = _merge_effective_jobs(raw_jobs)
    counts = {
        'passed': 0,
        'skipped': 0,
        'failed': 0,
        'cancelled': 0,
        'timed_out': 0,
        'in_progress': 0,
    }
    for job in effective.values():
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
        job = effective.get(job_name)
        if job is None:
            required_summaries[job_name] = 'missing'
        elif job.get('status') != 'completed':
            required_summaries[job_name] = job.get('status') or 'in_progress'
        else:
            required_summaries[job_name] = str(job.get('conclusion') or 'unknown')

    if require_complete:
        if status != 'completed':
            errors.append(f'run is not completed: status={status!r}')
        if conclusion != 'success':
            errors.append(f'run conclusion is not success: conclusion={conclusion!r}')
        for bad_bucket in ('failed', 'cancelled', 'timed_out', 'in_progress'):
            if counts[bad_bucket] > 0:
                errors.append(f'effective jobs have {counts[bad_bucket]} {bad_bucket}')
        for job_name, state in required_summaries.items():
            if state != 'success':
                errors.append(f'required summary job {job_name!r} is {state!r} (expected success)')

    if errors:
        raise ValueError('; '.join(errors))

    url = run_data.get('html_url') or (
        f'https://github.com/{repo or expected_repo or DEFAULT_REPO}/actions/runs/{run_id}' if run_id else ''
    )
    return {
        'run_id': int(run_id) if run_id is not None else None,
        'attempt': attempt,
        'event': event,
        'head_sha': head_sha,
        'head_branch': head_branch,
        'workflow_path': workflow_path,
        'pr_numbers': pr_numbers,
        'status': status,
        'conclusion': conclusion,
        'url': url,
        'counts': counts,
        'required_summaries': required_summaries,
    }


def load_evidence_manifests(paths):
    """Load and validate desktop/experimental evidence manifest JSON files."""
    entries = []
    seen = set()
    for raw_path in paths:
        data = json.loads(Path(raw_path).read_text(encoding='utf-8'))
        if isinstance(data, dict) and 'entries' in data and isinstance(data['entries'], list):
            items = data['entries']
        elif isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = [data]
        else:
            raise ValueError(f'invalid evidence manifest structure in {Path(raw_path).name}')
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f'evidence entry must be an object in {Path(raw_path).name}')
            raw_channel = str(item.get('channel') or '').strip().lower()
            channel = _CHANNEL_ALIASES.get(raw_channel)
            if not channel:
                raise ValueError(f'unknown evidence channel {raw_channel!r} in {Path(raw_path).name}')
            label = str(item.get('label') or '').strip()
            if not label:
                raise ValueError(f'missing evidence label in {Path(raw_path).name}')
            verdict = str(item.get('verdict') or '').strip().lower()
            if verdict not in _VALID_VERDICTS:
                raise ValueError(f'invalid evidence verdict {verdict!r} for {label}')
            tested_commit = _normalize_sha(item.get('tested_source_commit', ''))
            build_commit = _normalize_sha(item.get('binary_build_commit', ''))
            measured_sha256 = _normalize_sha(item.get('measured_file_sha256', ''))
            reuse_reason = str(item.get('reuse_reason') or '').strip()
            if verdict in ('passed', 'failed'):
                if not _HEX_RE.fullmatch(tested_commit):
                    raise ValueError(f'invalid tested_source_commit for {label}: {tested_commit!r}')
                if not _HEX_RE.fullmatch(build_commit):
                    raise ValueError(f'invalid binary_build_commit for {label}: {build_commit!r}')
                if not _SHA256_RE.fullmatch(measured_sha256):
                    raise ValueError(f'invalid measured_file_sha256 for {label}: {measured_sha256!r}')
            for field_name, text in (('label', label), ('reuse_reason', reuse_reason)):
                if find_local_paths(text):
                    raise ValueError(f'local absolute path in evidence {field_name} for {label}')
            key = (channel, label)
            if key in seen:
                raise ValueError(f'duplicate evidence entry {key}')
            seen.add(key)
            entries.append({
                'channel': channel,
                'label': label,
                'verdict': verdict,
                'tested_source_commit': tested_commit,
                'binary_build_commit': build_commit,
                'measured_file_sha256': measured_sha256,
                'reuse_reason': reuse_reason,
            })
    return entries


def _format_counts(counts):
    parts = [
        f'{counts["passed"]} passed',
        f'{counts["skipped"]} skipped',
        f'{counts["failed"]} failed',
    ]
    for extra in ('cancelled', 'timed_out', 'in_progress'):
        if counts[extra]:
            parts.append(f'{counts[extra]} {extra}')
    return ', '.join(parts)


def _format_ci_channel(channel_meta):
    status = channel_meta['status']
    if status in ('pending CI', 'fill after merge'):
        return status
    counts_text = _format_counts(channel_meta['counts'])
    run_id = channel_meta['run_id']
    url = channel_meta.get('url') or ''
    run_link = f'[`{run_id}`]({url})' if url else f'`{run_id}`'
    summaries = ', '.join(f'`{name}`={state}' for name, state in channel_meta['required_summaries'].items())
    prefix = 'Pass' if status == 'passed' else f'Status `{status}`'
    return f'{prefix} ({counts_text}; run {run_link}, attempt {channel_meta["attempt"]}; required summaries: {summaries})'


def _resolve_channel_status(channel, entries, explicit_status, default_status):
    ch_entries = [e for e in entries if e['channel'] == channel]
    if ch_entries:
        if any(e['verdict'] == 'failed' for e in ch_entries):
            return 'failed'
        if all(e['verdict'] == 'passed' for e in ch_entries):
            return 'passed'
        return explicit_status or default_status
    if explicit_status and explicit_status.strip().lower().startswith('pass'):
        raise ValueError(f'{channel} cannot be set to {explicit_status!r} without a passing --evidence manifest')
    return explicit_status or default_status


def render(
    *,
    head,
    mode='draft',
    pr=None,
    run_data=None,
    evidence_paths=(),
    pre_push_record_path=None,
    expected_repo=None,
    desktop_status=None,
    expval_status=None,
):
    """Render Markdown delivery evidence and its canonical JSON metadata block."""
    head_norm = _normalize_sha(head)
    if not _HEX_RE.fullmatch(head_norm):
        raise ValueError(f'invalid head commit SHA: {head!r}')

    pre_push_fields = None
    if mode in ('draft', 'final'):
        rec_path = Path(pre_push_record_path) if pre_push_record_path else RECORDS / f'{head_norm}.txt'
        pre_push_fields = read_pre_push_record(rec_path, head_norm)
    elif pre_push_record_path:
        pre_push_fields = read_pre_push_record(pre_push_record_path, head_norm)

    entries = load_evidence_manifests(evidence_paths)
    for entry in entries:
        if entry['verdict'] in ('passed', 'failed') and not _sha_matches(entry['tested_source_commit'], head_norm):
            if not entry['reuse_reason']:
                raise ValueError(
                    f'reused evidence {entry["label"]!r} (tested at {entry["tested_source_commit"]}) '
                    'must provide a non-empty reuse_reason'
                )

    if mode == 'final' and (pr is None or run_data is None):
        raise ValueError('render --mode final requires --pr and --run-id/--run-json')
    if mode == 'main' and run_data is None:
        raise ValueError('render --mode main requires --run-id/--run-json')

    pr_ci = {'status': 'pending CI'}
    merged_main_ci = {'status': 'fill after merge'}
    if run_data is not None:
        require_complete = mode in ('final', 'main')
        summary = summarize_run(
            run_data,
            expected_head=head_norm,
            mode=mode,
            expected_pr=pr,
            expected_repo=expected_repo,
            require_complete=require_complete,
        )
        ci_block = {
            'status': 'passed' if summary['status'] == 'completed' and summary['conclusion'] == 'success'
            else (summary['conclusion'] or summary['status'] or 'pending CI'),
            'run_id': summary['run_id'],
            'attempt': summary['attempt'],
            'event': summary['event'],
            'head_sha': summary['head_sha'],
            'url': summary['url'],
            'counts': summary['counts'],
            'required_summaries': summary['required_summaries'],
        }
        if mode == 'main':
            merged_main_ci = ci_block
            pr_ci = {'status': 'see PR body'}
        else:
            pr_ci = ci_block

    has_expval_pending = bool(
        pre_push_fields and pre_push_fields.get('expval_hint', '').startswith('EXPVAL pending')
    )
    default_expval = 'EXPVAL pending' if has_expval_pending else 'not run'
    desktop_final = _resolve_channel_status('desktop_acceptance', entries, desktop_status, 'not run')
    expval_final = _resolve_channel_status('experimental_validation', entries, expval_status, default_expval)

    meta = {
        'schema_version': 1,
        'mode': mode,
        'head': head_norm,
        'pr': pr,
        'pre_push_summary': pre_push_fields.get('summary') if pre_push_fields else None,
        'pr_ci': pr_ci,
        'merged_main_ci': merged_main_ci,
        'desktop_acceptance': {'status': desktop_final},
        'experimental_validation': {'status': expval_final},
        'provenance': entries,
    }

    lines = [
        '### Delivery evidence',
        '',
        f'- **PR CI**: {_format_ci_channel(pr_ci) if pr_ci["status"] != "see PR body" else "see PR body"}',
        f'- **Merged-main CI**: {_format_ci_channel(merged_main_ci)}',
        f'- **Desktop acceptance**: {desktop_final}',
        f'- **Experimental validation**: {expval_final}',
    ]
    if pre_push_fields:
        lines.extend(['', '#### Pre-push check', f'- `{pre_push_fields["summary"]}`'])
    if entries:
        lines.extend([
            '',
            '#### Provenance table',
            '| Channel | Label | Verdict | `tested_source_commit` | `binary_build_commit` | `measured_file_sha256` | Reuse reason |',
            '| --- | --- | --- | --- | --- | --- | --- |',
        ])
        for entry in entries:
            reason = entry['reuse_reason'] or ('current head' if _sha_matches(entry['tested_source_commit'], head_norm) else '')
            lines.append(
                f'| {entry["channel"]} | {entry["label"]} | {entry["verdict"]} | '
                f'`{entry["tested_source_commit"]}` | `{entry["binary_build_commit"]}` | '
                f'`{entry["measured_file_sha256"]}` | {reason} |'
            )
    lines.extend([
        '',
        BLOCK_START,
        json.dumps(meta, indent=2, sort_keys=True),
        BLOCK_END,
    ])
    rendered = '\n'.join(lines) + '\n'
    local_hits = find_local_paths(rendered)
    if local_hits:
        raise ValueError(f'rendered output contains local absolute path: {local_hits[0]}')
    return rendered


def _extract_metadata_block(pr_body_text):
    pattern = re.compile(re.escape(BLOCK_START) + r'\s*(\{.*?\})\s*' + re.escape(BLOCK_END), re.DOTALL)
    matches = pattern.findall(pr_body_text)
    if len(matches) != 1:
        raise ValueError(f'expected exactly 1 {BLOCK_START} metadata block, found {len(matches)}')
    try:
        data = json.loads(matches[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f'invalid JSON in {BLOCK_START} metadata block: {exc}') from exc
    if not isinstance(data, dict):
        raise ValueError('evidence metadata block must be a JSON object')
    return data


def _extract_channel_lines(pr_body_text):
    found = {}
    for key, label in CHANNEL_LABELS:
        pattern = re.compile(rf'^\s*[-*]\s*\*\*{re.escape(label)}\*\*\s*:\s*(.+?)\s*$', re.MULTILINE)
        match = pattern.search(pr_body_text)
        if match:
            found[key] = match.group(1).strip()
    return found


def validate(
    pr_body_text,
    *,
    head,
    mode='final',
    pr=None,
    run_data=None,
    evidence_paths=(),
    pre_push_record_path=None,
    expected_repo=None,
):
    """Validate a PR body or post-merge comment against its structured evidence block and external sources."""
    errors = []
    head_norm = _normalize_sha(head)
    if not _HEX_RE.fullmatch(head_norm):
        return [f'invalid head commit SHA: {head!r}']

    for lineno, hit in find_local_paths(pr_body_text):
        errors.append(f'line {lineno}: local absolute path or file URI not allowed ({hit})')

    channel_lines = _extract_channel_lines(pr_body_text)
    for key, label in CHANNEL_LABELS:
        if key not in channel_lines:
            errors.append(f'missing delivery channel line for {label!r}')

    try:
        meta = _extract_metadata_block(pr_body_text)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    if not _sha_matches(meta.get('head', ''), head_norm):
        errors.append(f'metadata head mismatch: expected {head_norm}, got {meta.get("head")!r}')

    try:
        manifests = load_evidence_manifests(evidence_paths)
    except ValueError as exc:
        errors.append(str(exc))
        manifests = []
    manifests_by_key = {(m['channel'], m['label']): m for m in manifests}

    pre_push_fields = None
    if pre_push_record_path:
        try:
            pre_push_fields = read_pre_push_record(pre_push_record_path, head_norm)
        except ValueError as exc:
            errors.append(str(exc))
    elif mode == 'final':
        default_rec = RECORDS / f'{head_norm}.txt'
        if default_rec.is_file():
            try:
                pre_push_fields = read_pre_push_record(default_rec, head_norm)
            except ValueError as exc:
                errors.append(str(exc))

    # Mode-specific CI verification.
    if mode == 'final':
        if pr is None:
            errors.append('validate --mode final requires --pr <number>')
        elif meta.get('pr') != pr:
            errors.append(f'metadata PR number mismatch: expected {pr}, got {meta.get("pr")!r}')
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
                pr_ci = meta.get('pr_ci') or {}
                if pr_ci.get('status') != 'passed':
                    errors.append(f'PR CI status must be passed in final mode, got {pr_ci.get("status")!r}')
                if pr_ci.get('run_id') != summary['run_id']:
                    errors.append(f'PR CI run_id mismatch: body={pr_ci.get("run_id")!r}, verified={summary["run_id"]!r}')
                if pr_ci.get('attempt') != summary['attempt']:
                    errors.append(f'PR CI attempt mismatch: body={pr_ci.get("attempt")!r}, verified={summary["attempt"]!r}')
                if pr_ci.get('counts') != summary['counts']:
                    errors.append(f'PR CI job counts mismatch: body={pr_ci.get("counts")!r}, verified={summary["counts"]!r}')
                if pr_ci.get('required_summaries') != summary['required_summaries']:
                    errors.append('PR CI required summary jobs mismatch')
                if 'pr_ci' in channel_lines:
                    vis = channel_lines['pr_ci']
                    expected_counts = _format_counts(summary['counts'])
                    if (not vis.startswith('Pass') or expected_counts not in vis
                            or str(summary['run_id']) not in vis):
                        errors.append('PR CI visible line does not match verified run ID and exact job counts')
        if 'pr_ci' in channel_lines and 'pending' in channel_lines['pr_ci'].lower():
            errors.append('PR CI line still says pending in final mode')
    elif mode == 'main':
        if run_data is None:
            errors.append('validate --mode main requires --run-id or --run-json')
        else:
            try:
                summary = summarize_run(
                    run_data,
                    expected_head=head_norm,
                    mode='main',
                    expected_repo=expected_repo,
                    require_complete=True,
                )
            except ValueError as exc:
                errors.append(f'Merged-main CI verification failed: {exc}')
            else:
                main_ci = meta.get('merged_main_ci') or {}
                if main_ci.get('status') != 'passed':
                    errors.append(f'Merged-main CI status must be passed in main mode, got {main_ci.get("status")!r}')
                if main_ci.get('run_id') != summary['run_id']:
                    errors.append(f'Merged-main CI run_id mismatch: body={main_ci.get("run_id")!r}, verified={summary["run_id"]!r}')
                if main_ci.get('attempt') != summary['attempt']:
                    errors.append(f'Merged-main CI attempt mismatch: body={main_ci.get("attempt")!r}, verified={summary["attempt"]!r}')
                if main_ci.get('counts') != summary['counts']:
                    errors.append(f'Merged-main CI job counts mismatch: body={main_ci.get("counts")!r}, verified={summary["counts"]!r}')
                if main_ci.get('required_summaries') != summary['required_summaries']:
                    errors.append('Merged-main CI required summary jobs mismatch')
                if 'merged_main_ci' in channel_lines:
                    vis = channel_lines['merged_main_ci']
                    expected_counts = _format_counts(summary['counts'])
                    if (not vis.startswith('Pass') or expected_counts not in vis
                            or str(summary['run_id']) not in vis):
                        errors.append('Merged-main CI visible line does not match verified run ID and exact job counts')
    elif mode == 'draft' and run_data is not None:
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
            if pr_ci.get('status') != 'pending CI' and pr_ci.get('counts') != summary['counts']:
                errors.append(f'PR CI job counts mismatch: body={pr_ci.get("counts")!r}, verified={summary["counts"]!r}')

    # Provenance verification against supplied manifests.
    provenance = meta.get('provenance')
    if not isinstance(provenance, list):
        errors.append('metadata provenance must be a list')
        provenance = []

    verified_by_channel = {'desktop_acceptance': [], 'experimental_validation': []}
    for row in provenance:
        if not isinstance(row, dict):
            errors.append('provenance row must be an object')
            continue
        ch = _CHANNEL_ALIASES.get(str(row.get('channel') or '').lower())
        label = str(row.get('label') or '').strip()
        if not ch or not label:
            errors.append(f'provenance row missing channel or label: {row!r}')
            continue
        manifest = manifests_by_key.get((ch, label))
        if manifest is None:
            errors.append(f'unverified provenance row ({ch}, {label}): no matching --evidence manifest supplied')
            continue
        for field in ('tested_source_commit', 'binary_build_commit', 'measured_file_sha256', 'verdict'):
            row_val = _normalize_sha(row.get(field, '')) if 'commit' in field or 'sha256' in field else str(row.get(field, '')).lower()
            man_val = manifest[field]
            matches_val = _sha_matches(row_val, man_val) if 'commit' in field else (row_val == man_val)
            if not matches_val:
                errors.append(
                    f'provenance mismatch for ({ch}, {label}) field {field}: body={row.get(field)!r}, manifest={man_val!r}'
                )
        if not _sha_matches(row.get('tested_source_commit', ''), head_norm) and not str(row.get('reuse_reason') or '').strip():
            errors.append(f'reused provenance row ({ch}, {label}) missing non-empty reuse_reason')
        verified_by_channel[ch].append(manifest)

    # Desktop acceptance and Experimental validation channel checks.
    for ch_key, ch_label in (('desktop_acceptance', 'Desktop acceptance'), ('experimental_validation', 'Experimental validation')):
        ch_meta = meta.get(ch_key) or {}
        ch_status = str(ch_meta.get('status') or '').strip()
        visible = channel_lines.get(ch_key, '')
        claims_pass = ch_status.lower().startswith('pass') or visible.lower().startswith('pass')
        if claims_pass:
            verified = verified_by_channel[ch_key]
            supplied_for_ch = [m for m in manifests if m['channel'] == ch_key]
            if not any(m['verdict'] == 'passed' for m in verified):
                errors.append(f'{ch_label} claims passed without a verifiable passing manifest')
            if any(m['verdict'] == 'failed' for m in verified) or any(m['verdict'] == 'failed' for m in supplied_for_ch):
                errors.append(f'{ch_label} claims passed while a supplied manifest has verdict failed')
        if ch_status.lower().startswith('not applicable'):
            reason = ch_status.partition(':')[2].strip()
            if not reason:
                errors.append(f'{ch_label} not applicable status requires a reason after ":"')

    if mode == 'final':
        exp_status = str((meta.get('experimental_validation') or {}).get('status') or '').strip()
        exp_visible = channel_lines.get('experimental_validation', '')
        if 'pending' in exp_status.lower() or 'expval pending' in exp_visible.lower():
            errors.append('Experimental validation still has unaddressed EXPVAL pending in final mode')
        if (pre_push_fields and pre_push_fields.get('expval_hint', '').startswith('EXPVAL pending')
                and not (exp_status.lower().startswith('pass') or exp_status.lower().startswith('not applicable:'))):
            errors.append(
                'pre-push record flagged EXPVAL pending; final mode requires verified passing evidence '
                'or "not applicable: <reason>"'
            )

    return errors


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p_render = sub.add_parser('render', help='Render Markdown PR evidence block')
    p_render.add_argument('--head', required=True, help='commit SHA being reported')
    p_render.add_argument('--pr', type=int, help='pull request number')
    run_src_r = p_render.add_mutually_exclusive_group()
    run_src_r.add_argument('--run-id', type=int, help='GitHub Actions run ID to fetch via gh api')
    run_src_r.add_argument('--run-json', type=Path, help='saved GitHub Actions run+jobs JSON file')
    p_render.add_argument('--evidence', action='append', default=[], type=Path, help='manifest JSON file (repeatable)')
    p_render.add_argument('--mode', choices=('draft', 'final', 'main'), default='draft')
    p_render.add_argument('--pre-push-record', type=Path, help='path to .cache/pre-push/<head>.txt')
    p_render.add_argument('--repo', help='GitHub owner/repo (defaults to origin remote)')
    p_render.add_argument('--desktop-status', help='explicit Desktop acceptance status (e.g. "not applicable: ...")')
    p_render.add_argument('--expval-status', help='explicit Experimental validation status (e.g. "not applicable: ...")')

    p_val = sub.add_parser('validate', help='Validate a PR body or post-merge comment')
    p_val.add_argument('pr_body', help='path to PR body Markdown file, or "-" for stdin')
    p_val.add_argument('--head', required=True, help='expected commit SHA')
    p_val.add_argument('--pr', type=int, help='expected pull request number (required in final mode)')
    run_src_v = p_val.add_mutually_exclusive_group()
    run_src_v.add_argument('--run-id', type=int, help='GitHub Actions run ID to fetch via gh api')
    run_src_v.add_argument('--run-json', type=Path, help='saved GitHub Actions run+jobs JSON file')
    p_val.add_argument('--evidence', action='append', default=[], type=Path, help='manifest JSON file (repeatable)')
    p_val.add_argument('--mode', choices=('draft', 'final', 'main'), default='final')
    p_val.add_argument('--pre-push-record', type=Path, help='path to .cache/pre-push/<head>.txt')
    p_val.add_argument('--repo', help='GitHub owner/repo (defaults to origin remote)')
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    repo = args.repo or _default_repo()
    run_data = None
    if args.run_id is not None:
        run_data = fetch_github_run(args.run_id, repo, pr_number=args.pr)
    elif args.run_json is not None:
        run_data = load_run_json(args.run_json)

    if args.command == 'render':
        try:
            output = render(
                head=args.head,
                mode=args.mode,
                pr=args.pr,
                run_data=run_data,
                evidence_paths=args.evidence,
                pre_push_record_path=args.pre_push_record,
                expected_repo=repo,
                desktop_status=args.desktop_status,
                expval_status=args.expval_status,
            )
        except ValueError as exc:
            print(f'pr_evidence render error: {exc}', file=sys.stderr)
            return 1
        print(output, end='')
        return 0

    body_text = sys.stdin.read() if args.pr_body == '-' else Path(args.pr_body).read_text(encoding='utf-8')
    errors = validate(
        body_text,
        head=args.head,
        mode=args.mode,
        pr=args.pr,
        run_data=run_data,
        evidence_paths=args.evidence,
        pre_push_record_path=args.pre_push_record,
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
