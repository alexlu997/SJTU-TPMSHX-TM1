"""Tests for PR evidence rendering, provenance validation, CI binding, and local-path checks (T1-5)."""
import json

import pytest

from engineering.scripts import pr_evidence
from engineering.scripts.check_docs import find_local_paths


HEAD_SHA = 'd668da7711111111111111111111111111111111'
REUSED_SHA = 'f3b11a1622222222222222222222222222222222'
BUILD_SHA_A = '3604c6e533333333333333333333333333333333'
BUILD_SHA_B = 'a310c28944444444444444444444444444444444'
DIGEST_A = 'a' * 64
DIGEST_B = 'b' * 64


def _write_pre_push_record(path, head=HEAD_SHA, *, verdict='pass', expval_hint='none'):
    lines = [
        'TM1 pre-push light check (engineering/scripts/pre_push_check.py)',
        'base ref: origin/main',
        'selection base: ' + '0' * 40,
        f'head: {head}',
        'tree: clean',
        'platform: win32 AMD64',
        'python: 3.13.9',
        'lock: engineering/requirements/base.txt',
        'native extension variables: none (package library directory)',
        'test bridge library variables: none (default build directory)',
        'tier: full',
        'review_tier_hint: suggested cross-model',
        f'expval_hint: {expval_hint}',
        f'verdict: {verdict}',
        f'summary: Pre-push light check: pass at {head[:12]} (selection base 000000000000, tier full); 10 passed; 5 s',
        '',
        'commands:',
        '  passed\t0.5 s\tpython engineering/scripts/check_docs.py',
        '',
        'nodes:',
        '  passed\ttests/python/engineering_tm1/test_pr_evidence.py::test_ok',
        '',
        'changed modules without a mapped consumer (trace their importers):',
        '',
        'direct-importer tests (run all affected files):',
        '',
        'end of record',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _make_jobs(*, extra_passed=33, skipped=6, summary_overrides=None):
    overrides = summary_overrides or {}
    jobs = []
    job_id = 100
    for idx in range(extra_passed):
        job_id += 1
        jobs.append({
            'id': job_id, 'name': f'job-pass-{idx}', 'status': 'completed',
            'conclusion': 'success', 'run_attempt': 1,
            'started_at': '2026-12-08T10:00:00Z', 'completed_at': '2026-12-08T10:01:00Z',
        })
    for idx in range(skipped):
        job_id += 1
        jobs.append({
            'id': job_id, 'name': f'job-skip-{idx}', 'status': 'completed',
            'conclusion': 'skipped', 'run_attempt': 1,
            'started_at': '2026-12-08T10:00:00Z', 'completed_at': '2026-12-08T10:00:01Z',
        })
    for name in pr_evidence.REQUIRED_SUMMARY_JOBS:
        if name in overrides and overrides[name] is None:
            continue
        job_id += 1
        jobs.append({
            'id': job_id, 'name': name, 'status': 'completed',
            'conclusion': overrides.get(name, 'success'), 'run_attempt': 1,
            'started_at': '2026-12-08T10:02:00Z', 'completed_at': '2026-12-08T10:02:10Z',
        })
    return jobs


def _make_run(
    *,
    run_id=48053944620,
    head_sha=HEAD_SHA,
    event='pull_request',
    pr_numbers=(512,),
    head_branch='alexlu997/feat',
    workflow_path=pr_evidence.WORKFLOW_PATH,
    status='completed',
    conclusion='success',
    attempt=1,
    jobs=None,
    total_count=None,
):
    job_list = _make_jobs() if jobs is None else jobs
    data = {
        'id': run_id,
        'run_attempt': attempt,
        'event': event,
        'path': workflow_path,
        'head_sha': head_sha,
        'head_branch': head_branch,
        'status': status,
        'conclusion': conclusion,
        'pull_requests': [{'number': n} for n in pr_numbers],
        'repository': {'full_name': pr_evidence.DEFAULT_REPO},
        'html_url': f'https://github.com/{pr_evidence.DEFAULT_REPO}/actions/runs/{run_id}',
        'jobs': job_list,
    }
    if total_count is not None:
        data['total_count'] = total_count
    return data


def test_find_local_paths_hardened_rules():
    """Root-drive paths and file:// URIs fail; http(s) URL query params and repo paths pass."""
    for bad in (
        r'Read C:\case.json now',
        r'Output at E:\file.txt',
        'Link [report](file:///C:/work/secret)',
        'Home ~/secret.txt',
        'Unix /Users/alice/work',
        r'Share \\fileserver\share\out.csv',
    ):
        assert find_local_paths(bad), bad

    for good in (
        'Link https://example.com/?path=/users/lin/tmp',
        'CI https://github.com/alexlu997/SJTU-TPMSHX-TM1/actions/runs/48053944620',
        'Source python/solvers/full_2d.py and .cache/pre-push/abc1234.txt',
        'Counts: 37 passed / 6 skipped / 0 failed',
    ):
        assert find_local_paths(good) == [], good


def test_docs_only_pr_final_render_and_validate_passes(tmp_path):
    """Docs-only PR with 'not applicable: docs-only change' passes render and validate --mode final."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    run = _make_run()
    body = pr_evidence.render(
        head=HEAD_SHA,
        mode='final',
        pr=512,
        run_data=run,
        pre_push_record_path=rec,
        expected_repo=pr_evidence.DEFAULT_REPO,
        desktop_status='not applicable: docs-only change',
        expval_status='not applicable: docs-only change',
    )
    assert '37 passed, 6 skipped, 0 failed' in body
    assert pr_evidence.validate(
        body,
        head=HEAD_SHA,
        mode='final',
        pr=512,
        run_data=run,
        pre_push_record_path=rec,
        expected_repo=pr_evidence.DEFAULT_REPO,
    ) == []


def test_same_sha_push_run_fails_final_event_binding(tmp_path):
    """Astra A5: a push run on the same SHA must be rejected in --mode final."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    good_pr_run = _make_run(event='pull_request', pr_numbers=(512,))
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=good_pr_run,
        pre_push_record_path=rec, desktop_status='not applicable: test', expval_status='not applicable: test',
    )
    push_run = _make_run(event='push', pr_numbers=(), head_branch='main')
    errors = pr_evidence.validate(
        body, head=HEAD_SHA, mode='final', pr=512, run_data=push_run, pre_push_record_path=rec,
    )
    assert any('event mismatch' in err for err in errors), errors


def test_skipped_or_missing_required_summary_job_fails_final(tmp_path):
    """Astra A5: 37 passed / 6 skipped / 0 failed with minimal-postprocess skipped or missing fails final."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    good_run = _make_run()
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=good_run,
        pre_push_record_path=rec, desktop_status='not applicable: test', expval_status='not applicable: test',
    )
    for override in ({'minimal-postprocess': 'skipped'}, {'minimal-postprocess': None}):
        bad_run = _make_run(jobs=_make_jobs(extra_passed=34, skipped=5, summary_overrides=override))
        errors = pr_evidence.validate(
            body, head=HEAD_SHA, mode='final', pr=512, run_data=bad_run, pre_push_record_path=rec,
        )
        assert any('minimal-postprocess' in err for err in errors), errors


def test_partial_rerun_merges_effective_jobs_and_passes_main_mode():
    """Astra A5: B4c-style partial rerun merges attempt 1 + attempt 2 jobs and passes --mode main."""
    jobs = _make_jobs(extra_passed=32, skipped=5)
    # Attempt 1 cancelled a job, attempt 2 reran that job to success.
    jobs.append({
        'id': 501, 'name': 'native (macos-15) / test-part (macos-15, 3.13, fast-0)',
        'status': 'completed', 'conclusion': 'cancelled', 'run_attempt': 1,
        'started_at': '2026-12-08T10:00:00Z', 'completed_at': '2026-12-08T10:15:00Z',
    })
    jobs.append({
        'id': 601, 'name': 'native (macos-15) / test-part (macos-15, 3.13, fast-0)',
        'status': 'completed', 'conclusion': 'success', 'run_attempt': 2,
        'started_at': '2026-12-08T10:20:00Z', 'completed_at': '2026-12-08T10:25:00Z',
    })
    main_run = _make_run(
        run_id=46983235201, event='push', pr_numbers=(), head_branch='main', attempt=2, jobs=jobs,
    )
    body = pr_evidence.render(
        head=HEAD_SHA, mode='main', run_data=main_run,
        desktop_status='not applicable: post-merge comment',
        expval_status='not applicable: post-merge comment',
    )
    assert '37 passed, 5 skipped, 0 failed' in body
    assert pr_evidence.validate(body, head=HEAD_SHA, mode='main', run_data=main_run) == []


def test_wrong_run_head_workflow_and_truncated_page_fail_final(tmp_path):
    """Wrong head_sha, wrong workflow path, or truncated page 1 jobs must fail --mode final."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    good_run = _make_run()
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=good_run,
        pre_push_record_path=rec, desktop_status='not applicable: test', expval_status='not applicable: test',
    )
    bad_head = _make_run(head_sha='9' * 40)
    assert any('head_sha mismatch' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=bad_head))

    bad_wf = _make_run(workflow_path='.github/workflows/other.yml')
    assert any('workflow mismatch' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=bad_wf))

    truncated = _make_run(jobs=_make_jobs(extra_passed=20, skipped=0), total_count=44)
    assert any('truncated jobs list' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=truncated))

    # Merged/closed PR run with empty pull_requests[] passes only when resolved_pr matches PR, head_sha, and branch.
    closed_pr_run = _make_run(pr_numbers=())
    assert any('PR number mismatch' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=closed_pr_run))
    closed_pr_run['resolved_pr'] = {'number': 512, 'head_sha': HEAD_SHA, 'head_ref': 'alexlu997/feat'}
    assert pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=closed_pr_run, pre_push_record_path=rec) == []
    closed_pr_run['resolved_pr'] = {'number': 512, 'head_sha': '9' * 40, 'head_ref': 'alexlu997/feat'}
    assert any('PR number mismatch' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=closed_pr_run))


def test_desktop_or_expval_passed_without_manifest_fails_render_and_validate(tmp_path):
    """Astra A5: claiming passed for Desktop or Experimental without a manifest fails."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    run = _make_run()

    with pytest.raises(ValueError, match='without a passing --evidence manifest'):
        pr_evidence.render(
            head=HEAD_SHA, mode='final', pr=512, run_data=run,
            pre_push_record_path=rec, desktop_status='passed', expval_status='not applicable: test',
        )

    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run,
        pre_push_record_path=rec, desktop_status='not applicable: test', expval_status='not applicable: test',
    )
    tampered = body.replace('- **Desktop acceptance**: not applicable: test', '- **Desktop acceptance**: passed')
    errors = pr_evidence.validate(tampered, head=HEAD_SHA, mode='final', pr=512, run_data=run)
    assert any('Desktop acceptance claims passed without a verifiable passing manifest' in e for e in errors), errors


def test_reused_earlier_round_evidence_passes_and_misattributed_sha_fails(tmp_path):
    """PR 511 R2 pattern: labeled reused evidence passes; misattributed SHA or empty reuse_reason fails."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt', expval_hint='EXPVAL pending (if behavior changes): Shanghai 2D 16/16, Shanghai 3D 16/16, water Nu')
    run = _make_run()

    ev_path = tmp_path / 'expval.json'
    ev_path.write_text(json.dumps({
        'entries': [
            {
                'channel': 'experimental_validation',
                'label': 'shanghai-2d-r1',
                'verdict': 'passed',
                'tested_source_commit': REUSED_SHA,
                'binary_build_commit': BUILD_SHA_A,
                'measured_file_sha256': DIGEST_A,
                'reuse_reason': 'Round 2 changed docs and tests only; solver binary and numerical inputs unchanged from f3b11a16.',
            },
            {
                'channel': 'experimental_validation',
                'label': 'water-nu-r2',
                'verdict': 'passed',
                'tested_source_commit': HEAD_SHA,
                'binary_build_commit': BUILD_SHA_B,
                'measured_file_sha256': DIGEST_B,
                'reuse_reason': '',
            },
        ]
    }), encoding='utf-8')

    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run,
        evidence_paths=[ev_path], pre_push_record_path=rec,
        desktop_status='not applicable: solver-only change',
    )
    assert '`tested_source_commit` | `binary_build_commit` | `measured_file_sha256`' in body
    assert pr_evidence.validate(
        body, head=HEAD_SHA, mode='final', pr=512, run_data=run,
        evidence_paths=[ev_path], pre_push_record_path=rec,
    ) == []

    # Misattributed SHA: claim the reused f3b11a16 artifact was tested at HEAD_SHA in the PR body.
    misattributed = body.replace(REUSED_SHA, HEAD_SHA)
    errors = pr_evidence.validate(
        misattributed, head=HEAD_SHA, mode='final', pr=512, run_data=run,
        evidence_paths=[ev_path], pre_push_record_path=rec,
    )
    assert any('provenance mismatch' in e and 'tested_source_commit' in e for e in errors), errors

    # Reused evidence with empty reuse_reason fails render.
    bad_reuse = tmp_path / 'bad_reuse.json'
    bad_reuse.write_text(json.dumps({
        'channel': 'experimental_validation',
        'label': 'shanghai-2d-r1',
        'verdict': 'passed',
        'tested_source_commit': REUSED_SHA,
        'binary_build_commit': BUILD_SHA_A,
        'measured_file_sha256': DIGEST_A,
        'reuse_reason': '',
    }), encoding='utf-8')
    with pytest.raises(ValueError, match='reuse_reason'):
        pr_evidence.render(
            head=HEAD_SHA, mode='final', pr=512, run_data=run,
            evidence_paths=[bad_reuse], pre_push_record_path=rec,
        )


def test_unaddressed_expval_pending_and_visual_ci_tampering_fail_final(tmp_path):
    """Unaddressed EXPVAL pending and tampered visible CI counts both fail --mode final."""
    rec = _write_pre_push_record(
        tmp_path / f'{HEAD_SHA}.txt',
        expval_hint='EXPVAL pending (if behavior changes): Shanghai 2D 16/16, Shanghai 3D 16/16, water Nu',
    )
    run = _make_run()

    # Draft body leaves EXPVAL pending -> rejected in final mode.
    draft_body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run,
        pre_push_record_path=rec, desktop_status='not applicable: test',
    )
    errors = pr_evidence.validate(
        draft_body, head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=rec,
    )
    assert any('EXPVAL pending' in e for e in errors), errors

    # Visual tampering of PR CI counts ('43/43' instead of '37 passed, 6 skipped, 0 failed').
    clean_body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run,
        pre_push_record_path=rec, desktop_status='not applicable: test',
        expval_status='not applicable: comment-only edit',
    )
    lied = clean_body.replace('37 passed, 6 skipped, 0 failed', '43/43 passed')
    errors = pr_evidence.validate(
        lied, head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=rec,
    )
    assert any('visible line does not match verified run ID and exact job counts' in e for e in errors), errors


def test_cli_render_and_validate_end_to_end(tmp_path, capsys):
    """CLI subcommands render and validate work end-to-end with --run-json and exit codes 0 / 1."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    run_file = tmp_path / 'run.json'
    run_file.write_text(json.dumps(_make_run()), encoding='utf-8')

    rc = pr_evidence.main([
        'render', '--head', HEAD_SHA, '--pr', '512', '--run-json', str(run_file),
        '--pre-push-record', str(rec), '--mode', 'final',
        '--desktop-status', 'not applicable: test', '--expval-status', 'not applicable: test',
    ])
    assert rc == 0
    rendered = capsys.readouterr().out
    body_file = tmp_path / 'pr_body.md'
    body_file.write_text(rendered, encoding='utf-8')

    rc = pr_evidence.main([
        'validate', str(body_file), '--head', HEAD_SHA, '--pr', '512',
        '--run-json', str(run_file), '--pre-push-record', str(rec), '--mode', 'final',
    ])
    assert rc == 0
    assert 'PR evidence valid' in capsys.readouterr().out

    # Inject a local path into the body -> CLI must exit 1.
    body_file.write_text(rendered + '\nLeak: C:\\case.json\n', encoding='utf-8')
    rc = pr_evidence.main([
        'validate', str(body_file), '--head', HEAD_SHA, '--pr', '512',
        '--run-json', str(run_file), '--pre-push-record', str(rec), '--mode', 'final',
    ])
    assert rc == 1
    assert 'local absolute path' in capsys.readouterr().err
