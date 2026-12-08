"""Check real document targets, anchors, CLAUDE.md, hazard IDs, and bilingual sync."""
import subprocess

import pytest

from engineering.scripts.check_docs import check, check_diff


def test_local_links_anchors_and_module_commands(tmp_path):
    (tmp_path / 'target.md').write_text(
        '# Duplicate\n# Duplicate\n<a id="中文入口"></a>\n# A named heading\n', encoding='utf-8')
    (tmp_path / 'python').mkdir()
    (tmp_path / 'python' / 'cli.py').write_text('pass\n')
    (tmp_path / 'README.md').write_text(
        '[file](target.md)\n[duplicate](target.md#duplicate-1)\n'
        '[unicode](target.md#%E4%B8%AD%E6%96%87%E5%85%A5%E5%8F%A3)\n'
        '[heading](target.md#a-named-heading)\n'
        '[external](https://example.org/not-a-local-file)\n'
        '~~~md\n[example](not-a-real-file.md)\n~~~\n'
        'python -m tm1.cli\npython -m tm1.development.runs.<tool>\n', encoding='utf-8')
    assert check(tmp_path, ['README.md']) == (4, 1)


@pytest.mark.parametrize('body', [
    '[bad](missing.md)',
    '[bad](target.md#missing-anchor)',
    'python -m tm1.missing_command',
])
def test_invalid_document_reference_fails(tmp_path, body):
    (tmp_path / 'README.md').write_text(body)
    (tmp_path / 'target.md').write_text('# Present\n')
    with pytest.raises(ValueError):
        check(tmp_path, ['README.md'])


def test_inline_code_is_not_a_document_link(tmp_path):
    (tmp_path / 'README.md').write_text('`[sample](missing.md)`')
    assert check(tmp_path, ['README.md']) == (0, 0)


def test_line_number_links_pass_in_range_and_fail_out_of_range(tmp_path):
    (tmp_path / 'code.py').write_text('a = 1\nb = 2\n', encoding='utf-8')
    (tmp_path / 'empty.py').write_text('', encoding='utf-8')
    (tmp_path / 'doc.md').write_text('<a id="L999"></a>\n# Short\n', encoding='utf-8')
    (tmp_path / 'README.md').write_text(
        '[ok](code.py#L1-L2)\n[single](code.py#L2)\n[md-anchor](doc.md#L999)\n', encoding='utf-8')
    assert check(tmp_path, ['README.md']) == (3, 0)

    for bad in ('[over](code.py#L3)', '[reversed](code.py#L2-L1)', '[zero](code.py#L0)', '[empty](empty.py#L1)'):
        (tmp_path / 'README.md').write_text(bad, encoding='utf-8')
        with pytest.raises(ValueError, match='out of range'):
            check(tmp_path, ['README.md'])


def _git_init_and_commit(root, files, message='init'):
    if not (root / '.git').exists():
        subprocess.run(['git', '-c', 'init.templateDir=', 'init', '-q'], cwd=root, check=True)
        subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=root, check=True)
        subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=root, check=True)
    for rel, content in files.items():
        path = root / rel
        if content is None:
            if path.exists():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
    subprocess.run(['git', 'add', '-A'], cwd=root, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', message], cwd=root, check=True)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()


def test_claude_md_single_source_invariant(tmp_path):
    (tmp_path / 'CLAUDE.md').write_text('@AGENTS.md\n', encoding='utf-8')
    assert check(tmp_path, ['CLAUDE.md']) == (0, 0)
    (tmp_path / 'CLAUDE.md').write_text('@AGENTS.md\nExtra rule\n', encoding='utf-8')
    with pytest.raises(ValueError, match='CLAUDE.md'):
        check(tmp_path, ['CLAUDE.md'])


def test_hazard_ids_uniqueness_and_cross_version_stability(tmp_path):
    base_hazards = (
        '# Hazards\n\n<!-- retired-ids: H2, H3 -->\n\n'
        '| ID | Paths |\n| --- | --- |\n| H1 | `a` |\n| H4 | `b` |\n'
    )
    base = _git_init_and_commit(tmp_path, {'docs/agent-hazards.md': base_hazards})
    assert check(tmp_path, ['docs/agent-hazards.md']) == (0, 0)

    # Full-tree negative: missing retired-ids comment.
    (tmp_path / 'docs/agent-hazards.md').write_text('| H1 | `a` |\n', encoding='utf-8')
    with pytest.raises(ValueError, match='missing <!-- retired-ids'):
        check(tmp_path, ['docs/agent-hazards.md'])

    # Full-tree negative: duplicate active ID and reused retired ID.
    (tmp_path / 'docs/agent-hazards.md').write_text(
        '<!-- retired-ids: H2 -->\n| H1 | `a` |\n| H1 | `b` |\n| H2 | `c` |\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate row ID H1'):
        check(tmp_path, ['docs/agent-hazards.md'])

    # Cross-version negative: deleting H4 without recording H4 in retired-ids.
    bad_remove = _git_init_and_commit(tmp_path, {
        'docs/agent-hazards.md': '# Hazards\n\n<!-- retired-ids: H2, H3 -->\n\n| H1 | `a` |\n',
    }, 'drop h4 without retiring')
    with pytest.raises(ValueError, match='removed row IDs must be added to retired-ids: H4'):
        check_diff(tmp_path, base, bad_remove)

    # Cross-version negative: dropping H2 from retired-ids and reusing H2.
    bad_reuse = _git_init_and_commit(tmp_path, {
        'docs/agent-hazards.md': '# Hazards\n\n<!-- retired-ids: H3, H4 -->\n\n| H1 | `a` |\n| H2 | `new` |\n',
    }, 'reuse h2')
    with pytest.raises(ValueError, match='retired IDs dropped since base: H2'):
        check_diff(tmp_path, base, bad_reuse)

    # Cross-version positive: removing H4 and adding H4 to retired-ids.
    good_retire = _git_init_and_commit(tmp_path, {
        'docs/agent-hazards.md': '# Hazards\n\n<!-- retired-ids: H2, H3, H4 -->\n\n| H1 | `a` |\n',
    }, 'retire h4 properly')
    assert check_diff(tmp_path, base, good_retire) == []


def test_bilingual_companion_sync_diff(tmp_path):
    base = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n按[环境恢复流程](collaboration.zh-CN.md#环境恢复)执行，上限 400。\n',
        'docs/desktop.en.md': '# Desktop\n\nFollow [environment recovery](collaboration.md#environment-recovery), cap 400.\n',
        'docs/collaboration.md': '# Collaboration\n\n## Environment recovery\n',
        'docs/collaboration.zh-CN.md': '# 协作\n\n## 环境恢复\n',
    })

    # Positive: PR B approved retirement link-target rewrite + deleting collaboration.zh-CN.md.
    good_prb = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n按[环境恢复流程](collaboration.md#environment-recovery)执行，上限 400。\n',
        'docs/collaboration.zh-CN.md': None,
    }, 'retire collaboration zh-CN')
    assert check_diff(tmp_path, base, good_prb) == []

    # Negative: arbitrary one-sided link-target swap.
    bad_link = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\nFollow [environment recovery](other.md), cap 400.\n',
    }, 'swap link target')
    with pytest.raises(ValueError, match='one-sided structural'):
        check_diff(tmp_path, good_prb, bad_link)

    # Negative (Opus N-1): one-sided link-text change.
    bad_text = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\nFollow [changed label](collaboration.md#environment-recovery), cap 400.\n',
    }, 'change link text')
    with pytest.raises(ValueError, match='one-sided structural'):
        check_diff(tmp_path, good_prb, bad_text)

    # Negative: one-sided numeric/unit change.
    bad_num = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\nFollow [environment recovery](collaboration.md#environment-recovery), cap 1200.\n',
    }, 'change cap one side')
    with pytest.raises(ValueError, match='one-sided structural'):
        check_diff(tmp_path, good_prb, bad_num)

    # Negative: one-sided fenced code block command change.
    bad_code = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\nFollow [environment recovery](collaboration.md#environment-recovery), cap 400.\n\n```sh\npython foo.py\n```\n',
    }, 'add fenced command one side')
    with pytest.raises(ValueError, match='one-sided structural'):
        check_diff(tmp_path, good_prb, bad_code)

    # Positive (Astra A8): monolingual plain-prose typo fix emits advisory warning and exits cleanly.
    typo = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\nFollow [environment recovery](collaboration.md#environment-recovery), limit 400.\n',
    }, 'prose typo fix')
    warnings = check_diff(tmp_path, good_prb, typo)
    assert len(warnings) == 1 and 'Advisory:' in warnings[0]

    # Positive (R1-07): monolingual prose fix in a file that still keeps an unchanged retired link.
    typo_with_old_link = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n按[环境恢复流程](collaboration.zh-CN.md#环境恢复)执行，上限 400（修字）。\n',
        'docs/desktop.en.md': '# Desktop\n\nFollow [environment recovery](collaboration.md#environment-recovery), cap 400.\n',
        'docs/collaboration.md': '# Collaboration\n\n## Environment recovery\n',
        'docs/collaboration.zh-CN.md': '# 协作\n\n## 环境恢复\n',
    }, 'reset for prose fix with retained old link')
    prose_fix = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n按[环境恢复流程](collaboration.zh-CN.md#环境恢复)运行，上限 400（修字）。\n',
    }, 'prose typo keeping old link')
    warnings = check_diff(tmp_path, typo_with_old_link, prose_fix)
    assert len(warnings) == 1 and 'Advisory:' in warnings[0]

    # Positive (R1-07 round 3): partial approved retired-link rewrite (1 of 3 links on one line) emits 0 warnings.
    partial_base = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': (
            '# 桌面\n\n'
            '## [恢复](collaboration.zh-CN.md#环境恢复)\n\n'
            '见[环境](collaboration.zh-CN.md#环境恢复)、'
            '[测试](collaboration.zh-CN.md#测试范围)和'
            '[协作](collaboration.zh-CN.md)。\n'
        ),
        'docs/desktop.en.md': '# Desktop\n\n## [Recovery](collaboration.md#environment-recovery)\n\nSee [env](collaboration.md#environment-recovery).\n',
        'docs/collaboration.md': '# Collaboration\n\n## Environment recovery\n',
        'docs/collaboration.zh-CN.md': '# 协作\n\n## 环境恢复\n\n## 测试范围\n',
    }, 'partial link rewrite base')
    partial_rewrite = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': (
            '# 桌面\n\n'
            '## [恢复](collaboration.zh-CN.md#环境恢复)\n\n'
            '见[环境](collaboration.md#environment-recovery)、'
            '[测试](collaboration.zh-CN.md#测试范围)和'
            '[协作](collaboration.zh-CN.md)。\n'
        ),
    }, 'partial retired link rewrite 1 of 3')
    assert check_diff(tmp_path, partial_base, partial_rewrite) == []

    # Positive (R3-03): approved retired-link rewrite inside a heading emits 0 errors and 0 warnings.
    heading_rewrite = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': (
            '# 桌面\n\n'
            '## [恢复](collaboration.md#environment-recovery)\n\n'
            '见[环境](collaboration.zh-CN.md#环境恢复)、'
            '[测试](collaboration.zh-CN.md#测试范围)和'
            '[协作](collaboration.zh-CN.md)。\n'
        ),
    }, 'approved retired link rewrite inside heading')
    assert check_diff(tmp_path, partial_base, heading_rewrite) == []

    # Negative (R3-03): changing a link title or image marker '!' must NOT silently pass with 0 warnings.
    meta_base = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n见 [手册](collaboration.md "旧标题") 与 [图](image.png)。\n',
        'docs/desktop.en.md': '# Desktop\n\nSee [manual](collaboration.md "old") and [img](image.png).\n',
    }, 'link metadata base')
    for label, text in (
        ('link title edit', '# 桌面\n\n见 [手册](collaboration.md "新标题") 与 [图](image.png)。\n'),
        ('image marker edit', '# 桌面\n\n见 [手册](collaboration.md "旧标题") 与 ![图](image.png)。\n'),
    ):
        meta_edit = _git_init_and_commit(tmp_path, {'docs/desktop.md': text}, label)
        meta_warnings = check_diff(tmp_path, meta_base, meta_edit)
        assert len(meta_warnings) == 1 and 'Advisory:' in meta_warnings[0], (label, meta_warnings)

    # Negative (R1-07): retired link rewrite inside a fenced code block must hard-fail as code edit.
    fence_base = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n```sh\nprintf "[manual](collaboration.zh-CN.md)"\n```\n',
        'docs/desktop.en.md': '# Desktop\n\n```sh\nprintf "[manual](collaboration.md)"\n```\n',
    }, 'fence base')
    fence_bad = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n```sh\nprintf "[manual](collaboration.md)"\n```\n',
    }, 'change link inside shell fence')
    with pytest.raises(ValueError, match='one-sided structural'):
        check_diff(tmp_path, fence_base, fence_bad)

    # Negative (R1-07 round 3): unclosed fenced code block extending to EOF must still hard-fail on command edit.
    unclosed_base = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n```sh\nsleep 5\n',
        'docs/desktop.en.md': '# Desktop\n\n```sh\nsleep 5\n',
    }, 'unclosed fence base')
    unclosed_bad = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\n```sh\nsleep 50\n',
    }, 'edit inside unclosed fence')
    with pytest.raises(ValueError, match='one-sided structural'):
        check_diff(tmp_path, unclosed_base, unclosed_bad)

    # Negative (R1-08): one-sided sign flip (ASCII and Unicode minus U+2212), scientific exponent flip, and unit swap.
    qty_base = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n阈值 0.15，容差 1e-5，温区 280–700 K。\n',
        'docs/desktop.en.md': '# Desktop\n\nLimit 0.15, tol 1e-5, range 280–700 K.\n',
    }, 'quantity base')
    for label, text in (
        ('sign flip', '# Desktop\n\nLimit -0.15, tol 1e-5, range 280–700 K.\n'),
        ('unicode minus sign flip', '# Desktop\n\nLimit \u22120.15, tol 1e-5, range 280–700 K.\n'),
        ('sci sign flip', '# Desktop\n\nLimit 0.15, tol 1e+5, range 280–700 K.\n'),
        ('unit swap', '# Desktop\n\nLimit 0.15, tol 1e-5, range 280–700 °C.\n'),
    ):
        bad_qty = _git_init_and_commit(tmp_path, {'docs/desktop.en.md': text}, label)
        with pytest.raises(ValueError, match='one-sided structural'):
            check_diff(tmp_path, qty_base, bad_qty)

    # Positive (R1-08 round 3): spacing-only typography change 700 K -> 700K stays an advisory prose warning.
    spacing_only = _git_init_and_commit(tmp_path, {
        'docs/desktop.en.md': '# Desktop\n\nLimit 0.15, tol 1e-5, range 280–700K.\n',
    }, 'spacing typography change 700 K to 700K')
    spacing_warnings = check_diff(tmp_path, qty_base, spacing_only)
    assert len(spacing_warnings) == 1 and 'Advisory:' in spacing_warnings[0]

    # Negative: accidental deletion of a non-exempt bilingual companion.
    bad_del = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': None,
    }, 'delete desktop zh')
    with pytest.raises(ValueError, match='deleted bilingual companion'):
        check_diff(tmp_path, good_prb, bad_del)

    # Negative: adding an unpaired new current doc under docs/.
    bad_new = _git_init_and_commit(tmp_path, {
        'docs/desktop.md': '# 桌面\n\n按[环境恢复流程](collaboration.md#environment-recovery)执行，上限 400。\n',
        'docs/new_guide.md': '# Guide\n',
    }, 'add unpaired doc')
    with pytest.raises(ValueError, match='new current doc has no bilingual companion'):
        check_diff(tmp_path, good_prb, bad_new)


def test_check_docs_cli_rejects_deleted_required_files(tmp_path):
    """R1-09 / Opus L-2 / N-1: real CLI --base/--head fails if CLAUDE.md or agent-hazards.md is deleted."""
    import sys

    base = _git_init_and_commit(tmp_path, {
        'AGENTS.md': '# Agents\n',
        'CLAUDE.md': '@AGENTS.md\n',
        'docs/agent-hazards.md': '# Hazards\n\n<!-- retired-ids: H2, H3 -->\n\n| H1 | `a` |\n',
    }, 'base required files')

    # Deleting CLAUDE.md must fail both full-tree and diff checks via the real CLI entry point.
    del_claude = _git_init_and_commit(tmp_path, {'CLAUDE.md': None}, 'delete CLAUDE.md')
    proc = subprocess.run(
        [sys.executable, '-m', 'engineering.scripts.check_docs',
         '--root', str(tmp_path), '--base', base, '--head', del_claude],
        capture_output=True, text=True, encoding='utf-8',
    )
    assert proc.returncode != 0
    assert 'CLAUDE.md' in (proc.stdout + proc.stderr)

    # Restoring CLAUDE.md and deleting docs/agent-hazards.md must also fail via the real CLI.
    del_hazards = _git_init_and_commit(tmp_path, {
        'CLAUDE.md': '@AGENTS.md\n',
        'docs/agent-hazards.md': None,
    }, 'delete hazards')
    proc = subprocess.run(
        [sys.executable, '-m', 'engineering.scripts.check_docs',
         '--root', str(tmp_path), '--base', base, '--head', del_hazards],
        capture_output=True, text=True, encoding='utf-8',
    )
    assert proc.returncode != 0
    assert 'docs/agent-hazards.md' in (proc.stdout + proc.stderr)


def test_find_local_paths_catches_drive_roots_and_file_uris_while_ignoring_http_urls(tmp_path):
    """T1-5 / R1-6 / R1-7: root drive paths, file://, compact tables, and CJK paths fail; HTTP(S) query URLs pass."""
    from engineering.scripts.check_docs import check, find_local_paths

    assert find_local_paths('See https://example.com/?path=/users/lin/tmp and python/solvers/full_2d.py\n') == []
    # R1-6 positive: HTTPS query parameter containing file:// must pass.
    assert find_local_paths('See https://example.com/?url=file:///tmp/demo\n') == []
    # R1-6 negatives: compact Markdown table cell with adjacent HTTP URL must NOT swallow local paths.
    assert find_local_paths('|https://example.org/build|C:\\work\\secret.json|\n')
    assert find_local_paths('|https://example.org/build|/Users/lin/case.json|\n')
    assert find_local_paths('Bad: C:\\case.json\n')
    assert find_local_paths('Bad: E:\\file.txt\n')
    assert find_local_paths('Bad: file:///C:/work/secret\n')
    # R1-7 negative: real absolute path under a Chinese directory still fails.
    assert find_local_paths('Bad: C:\\用户\\机密.txt\n')
    assert find_local_paths('Bad: /用户/机密/报告.md\n')

    (tmp_path / 'CLAUDE.md').write_text('@AGENTS.md\n', encoding='utf-8')
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs/agent-hazards.md').write_text(
        '# Hazards\n\n<!-- retired-ids: H2 -->\n\n'
        '| H1 | `a` | See https://example.com/?path=/users/lin/tmp |\n',
        encoding='utf-8',
    )
    check(tmp_path, ['CLAUDE.md', 'docs/agent-hazards.md'], require_repo_files=True)

    (tmp_path / 'docs/agent-hazards.md').write_text(
        '# Hazards\n\n<!-- retired-ids: H2 -->\n\n'
        '| H1 | `a` | |https://example.org/build|C:\\work\\secret.json| |\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='local absolute path'):
        check(tmp_path, ['CLAUDE.md', 'docs/agent-hazards.md'], require_repo_files=True)
