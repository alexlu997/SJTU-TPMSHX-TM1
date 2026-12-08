"""Tests for PR CI evidence rendering, identity validation, deterministic sections, and local paths (T1-5)."""
import json

import pytest

from engineering.scripts import pr_evidence
from engineering.scripts.check_docs import find_local_paths


HEAD_SHA = 'd668da7711111111111111111111111111111111'
NEWER_SHA = 'e779eb8822222222222222222222222222222222'
MERGE_SHA = '7d647e52008021c5d100311d6df6693d3ca9c1b7'
OTHER_MERGE_SHA = '1dd2e40c12267d0dee3a9fdf1ad84488969cbc99'
RUN_ID = 48053944620


def _write_pre_push_record(path, head=HEAD_SHA, *, verdict='pass'):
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
        'review_tier_hint: suggested dual-cross-model',
        'expval_hint: none',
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


def _make_jobs(*, run_id=RUN_ID, extra_passed=33, skipped=6, summary_overrides=None, attempt=1):
    overrides = summary_overrides or {}
    jobs = []
    job_id = 1000
    for idx in range(extra_passed):
        job_id += 1
        jobs.append({
            'id': job_id, 'run_id': run_id, 'name': f'job-pass-{idx}', 'status': 'completed',
            'conclusion': 'success', 'run_attempt': attempt,
            'started_at': '2026-12-08T10:00:00Z', 'completed_at': '2026-12-08T10:01:00Z',
        })
    for idx in range(skipped):
        job_id += 1
        jobs.append({
            'id': job_id, 'run_id': run_id, 'name': f'job-skip-{idx}', 'status': 'completed',
            'conclusion': 'skipped', 'run_attempt': attempt,
            'started_at': '2026-12-08T10:00:00Z', 'completed_at': '2026-12-08T10:00:01Z',
        })
    for name in pr_evidence.REQUIRED_SUMMARY_JOBS:
        if name in overrides and overrides[name] is None:
            continue
        job_id += 1
        jobs.append({
            'id': job_id, 'run_id': run_id, 'name': name, 'status': 'completed',
            'conclusion': overrides.get(name, 'success'), 'run_attempt': attempt,
            'started_at': '2026-12-08T10:02:00Z', 'completed_at': '2026-12-08T10:02:10Z',
        })
    return jobs


def _make_run(
    *,
    run_id=RUN_ID,
    head_sha=HEAD_SHA,
    event='pull_request',
    pr_numbers=(512,),
    pull_request=...,
    head_branch='alexlu997/feat',
    workflow_path=pr_evidence.WORKFLOW_PATH,
    status='completed',
    conclusion='success',
    attempt=1,
    jobs=None,
    total_count=...,
    repo=pr_evidence.DEFAULT_REPO,
    html_url=...,
):
    job_list = _make_jobs(run_id=run_id) if jobs is None else jobs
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
        'jobs': job_list,
    }
    if repo is not None:
        data['repository'] = {'full_name': repo}
    if html_url is ...:
        if repo and run_id:
            data['html_url'] = f'https://github.com/{repo}/actions/runs/{run_id}'
    elif html_url is not None:
        data['html_url'] = html_url
    if total_count is ...:
        data['total_count'] = len(job_list)
    elif total_count is not None:
        data['total_count'] = total_count
    if pull_request is ...:
        if event == 'pull_request':
            pr_num = pr_numbers[0] if pr_numbers else 512
            data['pull_request'] = {
                'number': pr_num, 'state': 'open', 'head_sha': head_sha,
                'head_ref': head_branch, 'merge_commit_sha': '',
            }
    elif pull_request is not None:
        data['pull_request'] = pull_request
    return data


def test_find_local_paths_hardened_and_table_safe():
    """R1-6 & R1-7: root-drive, UNC, file://, compact table cells, and CJK absolute paths fail; HTTP(S) query URLs pass."""
    for bad in (
        r'Read C:\case.json now',
        r'Output at E:\file.txt',
        'Link [report](file:///C:/work/secret)',
        'Home ~/secret.txt',
        'Unix /Users/alice/work',
        r'Share \\fileserver\share\out.csv',
        r'|https://example.org/build|C:\work\secret.json|',
        '|https://example.org/build|/Users/lin/case.json|',
        '中文目录 C:\\用户\\机密.txt',
        '中文路径 /用户/机密/报告.md',
    ):
        assert find_local_paths(bad), bad

    for good in (
        'Link https://example.com/?path=/users/lin/tmp',
        'Query https://example.com/?url=file:///tmp/demo',
        'CI https://github.com/alexlu997/SJTU-TPMSHX-TM1/actions/runs/48053944620',
        'Source python/solvers/full_2d.py and .cache/pre-push/abc1234.txt',
        'Counts: 37 passed / 6 skipped / 0 failed',
    ):
        assert find_local_paths(good) == [], good


def test_final_mode_render_and_validate_including_chinese_notes_and_merged_pr_empty_list(tmp_path):
    """R1-7 & R1-1 positive: UTF-8 Chinese notes pass without Unicode-escape false positives; merged PR with empty pull_requests[] passes when pull_request matches."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    run = _make_run(
        pr_numbers=(),
        pull_request={
            'number': 512, 'state': 'closed', 'head_sha': HEAD_SHA,
            'head_ref': 'alexlu997/feat', 'merge_commit_sha': MERGE_SHA,
        },
    )
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=rec,
        desktop_state='not_applicable', desktop_note='仅改文档与 CI 脚本',
        expval_state='not_applicable', expval_note='无求解器或物性模型变更',
    )
    assert '37 passed, 6 skipped, 0 failed' in body
    assert '仅改文档与 CI 脚本' in body
    assert '\\u' not in body
    assert pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=run) == []


def test_pr_identity_binding_rejects_stale_pr_head_conflicting_pr_and_wrong_merge_commit(tmp_path):
    """Opus F1, F4 & Astra R1-1: stale PR head, conflicting pull_requests list, push-on-same-SHA, and wrong merge commit fail."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    good_run = _make_run(pr_numbers=(512,))
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=good_run, pre_push_record_path=rec,
        desktop_state='not_applicable', desktop_note='docs only',
        expval_state='not_applicable', expval_note='docs only',
    )

    # 1. Opus F1 / Astra R1-1: PR #512 moved to a newer commit after HEAD_SHA passed CI.
    stale_run = _make_run(
        pr_numbers=(512,),
        pull_request={
            'number': 512, 'state': 'open', 'head_sha': NEWER_SHA,
            'head_ref': 'alexlu997/feat', 'merge_commit_sha': '',
        },
    )
    errors = pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=stale_run)
    assert any('current head' in e for e in errors), errors

    # 2. Astra R1-1: run.pull_requests explicitly lists #511 while pull_request claims #512 -> conflict fails.
    conflict_run = _make_run(
        pr_numbers=(511,),
        pull_request={
            'number': 512, 'state': 'open', 'head_sha': HEAD_SHA,
            'head_ref': 'alexlu997/feat', 'merge_commit_sha': '',
        },
    )
    errors = pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=conflict_run)
    assert any('conflicts with run pull_requests' in e for e in errors), errors

    # 3. Missing pull_request metadata in final mode fails.
    no_pr_meta = _make_run(pr_numbers=(512,), pull_request=None)
    errors = pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=no_pr_meta)
    assert any('missing pull_request metadata' in e for e in errors), errors

    # 4. Push run on the same SHA fails final event binding.
    push_run = _make_run(event='push', pr_numbers=(), head_branch='main', pull_request=None)
    errors = pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=push_run)
    assert any('event mismatch' in e for e in errors), errors

    # 5. Opus F4 / Astra R1-1: main mode with --pr 513 and #512's merge commit fails merge_commit_sha check.
    main_run_512 = _make_run(
        run_id=48058933793, head_sha=MERGE_SHA, event='push', pr_numbers=(), head_branch='main',
        pull_request={
            'number': 513, 'state': 'closed', 'head_sha': HEAD_SHA,
            'head_ref': 'alexlu997/other', 'merge_commit_sha': OTHER_MERGE_SHA,
        },
    )
    with pytest.raises(ValueError, match='merge_commit_sha'):
        pr_evidence.render(head=MERGE_SHA, mode='main', pr=513, run_data=main_run_512)


def test_offline_job_ownership_pagination_and_required_summaries(tmp_path):
    """Astra R1-2: missing total_count, truncated jobs, foreign run_id, out-of-range attempt, missing repo/url/id, and skipped summary fail."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    good_run = _make_run()
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=good_run, pre_push_record_path=rec,
        desktop_state='not_applicable', desktop_note='test', expval_state='not_applicable', expval_note='test',
    )

    # Only 4 summary jobs without total_count -> must fail.
    four_only = _make_run(jobs=_make_jobs(extra_passed=0, skipped=0), total_count=None)
    assert any('missing total_count' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=four_only))

    # Truncated page 1 -> must fail.
    truncated = _make_run(jobs=_make_jobs(extra_passed=10, skipped=0), total_count=44)
    assert any('incomplete or corrupted jobs pagination' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=truncated))

    # Jobs belonging to another run_id -> must fail.
    foreign_jobs = _make_jobs(run_id=99999999)
    foreign_run = _make_run(jobs=foreign_jobs)
    assert any('belongs to run 99999999' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=foreign_run))

    # Jobs with attempt 2 when run metadata says attempt 1 -> must fail.
    bad_attempt_jobs = _make_jobs(attempt=2)
    bad_attempt_run = _make_run(attempt=1, jobs=bad_attempt_jobs)
    assert any('out-of-range attempt 2' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=bad_attempt_run))

    # Duplicate job id -> must fail.
    dup_jobs = _make_jobs()
    dup_jobs[1]['id'] = dup_jobs[0]['id']
    dup_run = _make_run(jobs=dup_jobs)
    assert any('duplicate job id' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=dup_run))

    # Missing repo, html_url, or run id -> must fail.
    assert any('missing repository' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=_make_run(repo=None, html_url=None)))
    assert any('missing run html_url' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=_make_run(html_url=None)))

    # Skipped or missing required summary job -> must fail.
    for override in ({'minimal-postprocess': 'skipped'}, {'minimal-postprocess': None}):
        bad_sum = _make_run(jobs=_make_jobs(extra_passed=34, skipped=5, summary_overrides=override))
        assert any('minimal-postprocess' in e for e in pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=512, run_data=bad_sum))


def test_partial_rerun_merges_effective_jobs_and_passes_main_mode():
    """Positive: B4c-style partial rerun with attempt 1 cancelled + attempt 2 succeeded merges cleanly and passes --mode main."""
    run_id = 46983235201
    jobs = _make_jobs(run_id=run_id, extra_passed=32, skipped=5, attempt=1)
    jobs.append({
        'id': 5001, 'run_id': run_id, 'name': 'native (macos-15) / test-part (macos-15, 3.13, fast-0)',
        'status': 'completed', 'conclusion': 'cancelled', 'run_attempt': 1,
        'started_at': '2026-12-08T10:00:00Z', 'completed_at': '2026-12-08T10:15:00Z',
    })
    jobs.append({
        'id': 6001, 'run_id': run_id, 'name': 'native (macos-15) / test-part (macos-15, 3.13, fast-0)',
        'status': 'completed', 'conclusion': 'success', 'run_attempt': 2,
        'started_at': '2026-12-08T10:20:00Z', 'completed_at': '2026-12-08T10:25:00Z',
    })
    main_run = _make_run(
        run_id=run_id, head_sha=MERGE_SHA, event='push', pr_numbers=(), head_branch='main',
        attempt=2, jobs=jobs,
        pull_request={
            'number': 512, 'state': 'closed', 'head_sha': HEAD_SHA,
            'head_ref': 'alexlu997/feat', 'merge_commit_sha': MERGE_SHA,
        },
    )
    body = pr_evidence.render(
        head=MERGE_SHA, mode='main', pr=512, run_data=main_run,
        desktop_state='not_applicable', desktop_note='post-merge main CI record',
        expval_state='not_applicable', expval_note='post-merge main CI record',
    )
    assert '37 passed, 5 skipped, 0 failed' in body
    assert pr_evidence.validate(body, head=MERGE_SHA, mode='main', pr=512, run_data=main_run) == []


def test_deterministic_section_catches_visible_and_metadata_only_tampering(tmp_path):
    """Opus F3 & Astra R1-3: tampering only visible lines OR only hidden JSON fails; free prose outside delimiters passes."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    run = _make_run()
    section = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=rec,
        desktop_state='not_run', expval_state='failed', expval_note='Shanghai 3D exit 1; awaiting decision',
    )
    full_body = '# Summary\n\nFree prose outside delimiters.\n\n' + section + '\nMore free prose.\n'
    assert pr_evidence.validate(full_body, head=HEAD_SHA, mode='final', pr=512, run_data=run) == []

    # 1. Tamper ONLY visible Merged-main CI line.
    bad_vis_main = full_body.replace('- **Merged-main CI**: fill after merge', '- **Merged-main CI**: Pass')
    assert any('deterministic rendering' in e for e in pr_evidence.validate(bad_vis_main, head=HEAD_SHA, mode='final', pr=512, run_data=run))

    # 2. Tamper ONLY visible Desktop acceptance line (Opus F3).
    bad_vis_desk = full_body.replace('- **Desktop acceptance**: not run', '- **Desktop acceptance**: 16/16 OK')
    assert any('deterministic rendering' in e for e in pr_evidence.validate(bad_vis_desk, head=HEAD_SHA, mode='final', pr=512, run_data=run))

    # 3. Tamper ONLY visible PR CI counts line.
    bad_vis_ci = full_body.replace('37 passed, 6 skipped, 0 failed', '43/43 passed')
    assert any('deterministic rendering' in e for e in pr_evidence.validate(bad_vis_ci, head=HEAD_SHA, mode='final', pr=512, run_data=run))

    # 4. Tamper ONLY JSON metadata URL.
    bad_meta_url = full_body.replace(
        f'"url": "https://github.com/{pr_evidence.DEFAULT_REPO}/actions/runs/{RUN_ID}"',
        f'"url": "https://github.com/other/repo/actions/runs/{RUN_ID}"',
    )
    assert any('metadata pr_ci does not match' in e for e in pr_evidence.validate(bad_meta_url, head=HEAD_SHA, mode='final', pr=512, run_data=run))


def test_cli_end_to_end_and_clean_error_exit_on_missing_file(tmp_path, capsys):
    """CLI renders, validates, rejects local paths, and reports missing/bad files cleanly with exit code 1."""
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    run_file = tmp_path / 'run.json'
    run_file.write_text(json.dumps(_make_run()), encoding='utf-8')

    rc = pr_evidence.main([
        'render', '--head', HEAD_SHA, '--pr', '512', '--run-json', str(run_file),
        '--pre-push-record', str(rec), '--mode', 'final',
        '--desktop-state', 'not_applicable', '--desktop-note', '仅改工具脚本',
        '--expval-state', 'not_applicable', '--expval-note', '无物理模型改动',
    ])
    assert rc == 0
    rendered = capsys.readouterr().out
    body_file = tmp_path / 'pr_body.md'
    body_file.write_text(rendered, encoding='utf-8')

    rc = pr_evidence.main([
        'validate', str(body_file), '--head', HEAD_SHA, '--pr', '512',
        '--run-json', str(run_file), '--mode', 'final',
    ])
    assert rc == 0
    assert 'PR evidence valid' in capsys.readouterr().out

    # Missing run JSON produces a clean error message and exit code 1 (no traceback).
    rc = pr_evidence.main([
        'validate', str(body_file), '--head', HEAD_SHA, '--pr', '512',
        '--run-json', str(tmp_path / 'missing.json'), '--mode', 'final',
    ])
    assert rc == 1
    assert 'pr_evidence validate error:' in capsys.readouterr().err


def test_main_mode_requires_pr_and_rejects_pr_ci_overwrite_or_wrong_pr_in_body():
    """Astra R2-1 & Opus N1: main mode requires --pr, fixes pr_ci to 'see PR body', and rejects wrong PR in body."""
    main_run = _make_run(
        run_id=48058933793, head_sha=MERGE_SHA, event='push', pr_numbers=(), head_branch='main',
        pull_request={
            'number': 512, 'state': 'closed', 'head_sha': HEAD_SHA,
            'head_ref': 'alexlu997/feat', 'merge_commit_sha': MERGE_SHA,
        },
    )
    # 1. render --mode main without --pr fails.
    with pytest.raises(ValueError, match='requires --pr'):
        pr_evidence.render(head=MERGE_SHA, mode='main', run_data=main_run)

    # 2. Valid #512 main record passes.
    good_body = pr_evidence.render(
        head=MERGE_SHA, mode='main', pr=512, run_data=main_run,
        desktop_state='not_applicable', desktop_note='post-merge',
        expval_state='not_applicable', expval_note='post-merge',
    )
    assert pr_evidence.validate(good_body, head=MERGE_SHA, mode='main', pr=512, run_data=main_run) == []

    # 3. Copying main CI into pr_ci and re-rendering visible lines fails validate --mode main.
    _, meta = pr_evidence._extract_section_and_meta(good_body)
    copied_meta = dict(meta, pr_ci=dict(meta['merged_main_ci']))
    copied_body = pr_evidence._render_section(copied_meta)
    errors = pr_evidence.validate(copied_body, head=MERGE_SHA, mode='main', pr=512, run_data=main_run)
    assert any('pr_ci status to be "see PR body"' in e for e in errors), errors

    # 4. Omitting --pr in validate --mode main fails even when body claims another PR (#513).
    wrong_pr_meta = dict(meta, pr=513)
    wrong_pr_body = pr_evidence._render_section(wrong_pr_meta)
    errors_no_pr = pr_evidence.validate(wrong_pr_body, head=MERGE_SHA, mode='main', run_data=main_run)
    assert any('requires --pr' in e for e in errors_no_pr), errors_no_pr
    errors_mismatch = pr_evidence.validate(wrong_pr_body, head=MERGE_SHA, mode='main', pr=512, run_data=main_run)
    assert any('PR number mismatch' in e for e in errors_mismatch), errors_mismatch


def test_final_mode_requires_pre_push_record_and_summary_and_rejects_invalid_channel_inputs(tmp_path, monkeypatch):
    """Astra R2-2 & R1-4: final mode requires a passing pre-push record/summary; invalid channel states fail."""
    run = _make_run()
    # Point default RECORDS to an empty temp dir so default pre-push record is missing.
    monkeypatch.setattr(pr_evidence, 'RECORDS', tmp_path / 'empty-pre-push')

    # 1. R2-2 negative: render --mode final without pre-push record fails.
    with pytest.raises(ValueError, match='missing pre-push record'):
        pr_evidence.render(
            head=HEAD_SHA, mode='final', pr=512, run_data=run,
            desktop_state='not_applicable', desktop_note='test',
            expval_state='not_applicable', expval_note='test',
        )

    # 2. R2-2 positive: explicit archived --pre-push-record works across worktrees.
    archived = _write_pre_push_record(tmp_path / 'pre-push-archived.txt')
    good_body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=archived,
        desktop_state='not_run', expval_state='failed', expval_note='上海 3D 退出 1',
    )
    assert '#### Pre-push check' in good_body
    assert pr_evidence.validate(good_body, head=HEAD_SHA, mode='final', pr=512, run_data=run) == []

    # 3. R2-2 negative: validate --mode final rejects a body with missing pre_push_summary.
    _, meta = pr_evidence._extract_section_and_meta(good_body)
    no_summary_body = pr_evidence._render_section(dict(meta, pre_push_summary=None))
    errors = pr_evidence.validate(no_summary_body, head=HEAD_SHA, mode='final', pr=512, run_data=run)
    assert any('passing pre_push_summary' in e for e in errors), errors

    # 4. R1-4 negatives: free-text state and empty not_applicable note fail.
    with pytest.raises(ValueError, match='state must be one of'):
        pr_evidence.render(
            head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=archived,
            desktop_state='all checks passed',
        )
    with pytest.raises(ValueError, match='non-empty note'):
        pr_evidence.render(
            head=HEAD_SHA, mode='final', pr=512, run_data=run, pre_push_record_path=archived,
            desktop_state='not_applicable', desktop_note='',
        )


def test_rerun_drops_superseded_attempt1_matrix_placeholder_and_rejects_inflated_skip_count(tmp_path):
    """Astra R3-1: attempt-1 skipped matrix placeholder superseded by attempt-2 matrix instances must not add a skipped job."""
    run_id = 48089152944
    rec = _write_pre_push_record(tmp_path / f'{HEAD_SHA}.txt')
    # Reproduce run 48089152944: 34 passed + 4 skipped carried-over jobs, plus attempt-1 skipped placeholder
    # 'minimal-postprocess-run' that expanded in attempt 2 into ubuntu-24.04 and ubuntu-26.04 (total: 40 passed, 4 skipped).
    jobs = _make_jobs(run_id=run_id, extra_passed=34, skipped=4, attempt=1)
    jobs.append({
        'id': 147583672841, 'run_id': run_id, 'name': 'minimal-postprocess-run',
        'status': 'completed', 'conclusion': 'skipped', 'run_attempt': 1,
        'started_at': '2026-12-08T15:39:00Z', 'completed_at': '2026-12-08T15:39:00Z',
    })
    jobs.append({
        'id': 147596056840, 'run_id': run_id, 'name': 'minimal-postprocess-run (ubuntu-24.04)',
        'status': 'completed', 'conclusion': 'success', 'run_attempt': 2,
        'started_at': '2026-12-08T15:57:00Z', 'completed_at': '2026-12-08T15:57:35Z',
    })
    jobs.append({
        'id': 147596056969, 'run_id': run_id, 'name': 'minimal-postprocess-run (ubuntu-26.04)',
        'status': 'completed', 'conclusion': 'success', 'run_attempt': 2,
        'started_at': '2026-12-08T15:57:00Z', 'completed_at': '2026-12-08T15:57:48Z',
    })
    rerun = _make_run(run_id=run_id, pr_numbers=(514,), attempt=2, jobs=jobs)

    # Render and validate produce 40 passed, 4 skipped, 0 failed (not 5 skipped).
    body = pr_evidence.render(
        head=HEAD_SHA, mode='final', pr=514, run_data=rerun, pre_push_record_path=rec,
        desktop_state='not_applicable', desktop_note='Python tooling only',
        expval_state='not_applicable', expval_note='no solver change',
    )
    assert '40 passed, 4 skipped, 0 failed' in body
    assert pr_evidence.validate(body, head=HEAD_SHA, mode='final', pr=514, run_data=rerun) == []

    # Inflating skipped from 4 to 5 (keeping the superseded placeholder) must be rejected.
    _, meta = pr_evidence._extract_section_and_meta(body)
    inflated_pr_ci = dict(meta['pr_ci'], counts=dict(meta['pr_ci']['counts'], skipped=5))
    inflated_body = pr_evidence._render_section(dict(meta, pr_ci=inflated_pr_ci))
    errors = pr_evidence.validate(inflated_body, head=HEAD_SHA, mode='final', pr=514, run_data=rerun)
    assert any('metadata pr_ci does not match' in e for e in errors), errors
