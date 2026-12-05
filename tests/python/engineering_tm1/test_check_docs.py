"""Check real document targets, anchors and command examples."""
import pytest

from engineering.scripts.check_docs import check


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
