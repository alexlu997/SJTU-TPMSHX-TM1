"""Check repository document links, commands, CLAUDE.md, hazard IDs, and bilingual sync."""
import argparse
import difflib
import re
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlsplit

_LINK = re.compile(r'!?\[([^\]\n]*)\]\((<[^>\n]+>|[^\s)]+)(?:\s+"[^"]*")?\)')
_FENCE = re.compile(r'^\s*(`{3,}|~{3,})')
_INLINE_CODE = re.compile(r'(?P<ticks>`+).*?(?P=ticks)')
_LINE_FRAGMENT = re.compile(r'^L(\d+)(?:-L(\d+))?$')
_HEADING = re.compile(r'^(#{1,6})\s+(.+?)\s*#*\s*$')
_NUMBER = re.compile(r'\d+(?:[.,_eE+-]\d+)*')
# The public hazard index: at most 15 rows, unique stable IDs, and no local absolute paths.
HAZARDS, HAZARD_ROWS = 'docs/agent-hazards.md', 15
_HAZARD_ROW_ID = re.compile(r'^\s*\|\s*(H\d+)\s*\|', re.MULTILINE)
_RETIRED_IDS_COMMENT = re.compile(r'<!--\s*retired-ids:\s*([^>]+?)\s*-->')
_HAZARD_TOKEN = re.compile(r'^H\d+$')
CLAUDE_MD, CLAUDE_MD_EXPECTED = 'CLAUDE.md', '@AGENTS.md'
# English-only agent instructions exempt from bilingual companion pairing.
ENGLISH_ONLY_AGENT_DOCS = frozenset({
    'AGENTS.md',
    'CLAUDE.md',
    'docs/agent-hazards.md',
    'docs/collaboration.md',
})
# Approved retirement link-target map (user decision 2026-12-08: retire docs/collaboration.zh-CN.md).
RETIRED_LINK_EQUIVALENCES = (
    ('docs/collaboration.zh-CN.md', 'docs/collaboration.md'),
    ('collaboration.zh-CN.md#环境恢复', 'collaboration.md#environment-recovery'),
    ('collaboration.zh-CN.md#测试范围', 'collaboration.md#test-scope'),
    ('collaboration.zh-CN.md#storage-retention', 'collaboration.md#storage-retention'),
    ('collaboration.zh-CN.md#同步与审查', 'collaboration.md#synchronize-and-review'),
    ('collaboration.zh-CN.md', 'collaboration.md'),
)
# An absolute path: '~/', a drive letter, or a '/' that does not follow a word, a dot, ':' or '/' (URL).
_LOCAL_PATH = re.compile(r'(?<![\w.:/~])(?:~|[A-Za-z]:)?[/\\][\w.-]+[/\\]')


def prose(text):
    lines, fence = [], ''
    for line in text.splitlines():
        match = _FENCE.match(line)
        if match:
            marker = match[1]
            if not fence:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = ''
        elif not fence:
            lines.append(line)
    return '\n'.join(lines)


def anchors(text):
    text = prose(text)
    found = set(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', text))
    counts = {}
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*\s*$', text, re.MULTILINE):
        heading = _LINK.sub(lambda match: match[1], heading)
        heading = re.sub(r'<[^>]+>', '', heading)
        slug = re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        found.add(slug + (f'-{count}' if count else ''))
    return found


def parse_hazard_ids(text):
    """Return (active_ids_list, retired_ids_set_or_None, parse_errors)."""
    active = _HAZARD_ROW_ID.findall(text)
    errors = []
    match = _RETIRED_IDS_COMMENT.search(text)
    if not match:
        return active, None, errors
    tokens = [token.strip() for token in match.group(1).split(',') if token.strip()]
    invalid = [token for token in tokens if not _HAZARD_TOKEN.fullmatch(token)]
    if not tokens or invalid:
        errors.append(f'{HAZARDS}: invalid retired-ids comment ({match.group(1)!r})')
        return active, set(), errors
    return active, set(tokens), errors


def companion_path(path, tree_files):
    """Return the paired bilingual companion path if present in tree_files, else None."""
    if path.endswith('.zh-CN.md'):
        candidate = path[:-len('.zh-CN.md')] + '.md'
        return candidate if candidate in tree_files else None
    if path.endswith('.en.md'):
        candidate = path[:-len('.en.md')] + '.md'
        return candidate if candidate in tree_files else None
    if path.endswith('.md'):
        for suffix in ('.zh-CN.md', '.en.md'):
            candidate = path[:-len('.md')] + suffix
            if candidate in tree_files:
                return candidate
    return None


def normalize_retired_links(text):
    """Rewrite only approved retired link targets inside Markdown links."""
    def replace_link(match):
        full, target = match.group(0), match.group(2)
        stripped = target.strip('<>')
        for old, new in RETIRED_LINK_EQUIVALENCES:
            if stripped == old:
                replaced = f'<{new}>' if target.startswith('<') else new
                return full.replace(f']({target}', f']({replaced}', 1)
        return full

    return _LINK.sub(replace_link, text)


def _fenced_blocks(text):
    """Return fenced code block bodies in order so one-sided code/command edits hard-fail."""
    blocks, current, fence = [], [], ''
    for line in text.splitlines():
        match = _FENCE.match(line)
        if match:
            marker = match[1]
            if not fence:
                fence = marker
                current = []
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                blocks.append('\n'.join(current))
                fence = ''
                current = []
            else:
                current.append(line)
        elif fence:
            current.append(line)
    return blocks


def _structural_tokens(lines):
    """Extract contract-bearing tokens: headings, numbers, inline code, and Markdown links."""
    headings, numbers, codes, links = [], [], [], []
    for line in lines:
        heading = _HEADING.match(line)
        if heading:
            headings.append((len(heading.group(1)), heading.group(2).strip()))
        codes.extend(match.group(0) for match in _INLINE_CODE.finditer(line))
        links.extend((match.group(1).strip(), match.group(2).strip('<>')) for match in _LINK.finditer(line))
        numbers.extend(_NUMBER.findall(line))
    return headings, numbers, codes, links


def check(root, paths):
    root = Path(root)
    failures, links, commands = [], 0, 0
    for name in paths:
        path = root / name
        text = path.read_text(encoding='utf-8')
        for match in _LINK.finditer(_INLINE_CODE.sub('', prose(text))):
            target = urlsplit(match[2].strip('<>'))
            if target.scheme or target.netloc:
                continue
            links += 1
            destination = path.parent / unquote(target.path) if target.path else path
            if not destination.exists():
                failures.append(f'{name}: missing link target {match[2]}')
            elif target.fragment:
                fragment = unquote(target.fragment)
                if destination.suffix == '.md':
                    if fragment not in anchors(destination.read_text(encoding='utf-8')):
                        failures.append(f'{name}: missing anchor {match[2]}')
                else:
                    line_match = _LINE_FRAGMENT.match(fragment)
                    if line_match and destination.is_file():
                        line_count = len(destination.read_text(encoding='utf-8', errors='replace').splitlines())
                        start = int(line_match[1])
                        end = int(line_match[2]) if line_match[2] else start
                        if not (1 <= start <= line_count and start <= end <= line_count):
                            failures.append(
                                f'{name}: line anchor {match[2]} out of range (file has {line_count} lines)'
                            )
        for module in re.findall(r'(?:^|\s)-m\s+(tm1[\w.<>\-…]*)', text):
            if any(marker in module for marker in ('<', '>', '...', '…')):
                continue
            module = module.rstrip('.')
            location = (root / 'python').joinpath(*module.split('.')[1:])
            if not (location.with_suffix('.py').is_file() or (location / '__main__.py').is_file()):
                failures.append(f'{name}: missing module command {module}')
            commands += 1
    if CLAUDE_MD in paths or (root / CLAUDE_MD).is_file():
        claude_text = (root / CLAUDE_MD).read_text(encoding='utf-8').strip()
        if claude_text != CLAUDE_MD_EXPECTED:
            failures.append(f'{CLAUDE_MD}: must contain only {CLAUDE_MD_EXPECTED!r} (got {claude_text!r})')
    if HAZARDS in paths:
        text = (root / HAZARDS).read_text(encoding='utf-8')
        active_ids, retired_ids, parse_errors = parse_hazard_ids(text)
        failures.extend(parse_errors)
        if len(active_ids) > HAZARD_ROWS:
            failures.append(f'{HAZARDS}: {len(active_ids)} rows; the limit is {HAZARD_ROWS}')
        seen = set()
        for row_id in active_ids:
            if row_id in seen:
                failures.append(f'{HAZARDS}: duplicate row ID {row_id}')
            seen.add(row_id)
        if retired_ids is None:
            failures.append(f'{HAZARDS}: missing <!-- retired-ids: ... --> comment')
        else:
            reused = sorted(seen & retired_ids)
            if reused:
                failures.append(f'{HAZARDS}: retired row ID reused: {", ".join(reused)}')
        failures.extend(f'{HAZARDS}:{number}: local absolute path'
                        for number, line in enumerate(text.splitlines(), 1) if _LOCAL_PATH.search(line))
    if failures:
        raise ValueError('\n'.join(failures))
    return links, commands


def _git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True, encoding='utf-8')


def _git_show(root, rev, path):
    return subprocess.check_output(['git', 'show', f'{rev}:{path}'], cwd=root, text=True, encoding='utf-8')


def check_diff(root, base, head='HEAD'):
    """Check cross-version hazard ID stability and bilingual companion sync between base and head."""
    root = Path(root)
    try:
        merge_base = _git(root, 'merge-base', base, head).strip()
    except subprocess.CalledProcessError:
        merge_base = base
    base_files = {
        p for p in _git(root, 'ls-tree', '-r', '--name-only', '-z', merge_base).split('\0')
        if p.endswith('.md')
    }
    head_files = {
        p for p in _git(root, 'ls-tree', '-r', '--name-only', '-z', head).split('\0')
        if p.endswith('.md')
    }
    raw = _git(root, 'diff', '--name-status', '--no-renames', '-z', merge_base, head).split('\0')
    changes = {}
    idx = 0
    while idx + 1 < len(raw):
        status = raw[idx]
        if not status:
            break
        path = raw[idx + 1]
        if path.endswith('.md'):
            changes[path] = status[0]
        idx += 2

    failures, warnings = [], []

    # 1. Cross-version hazard ID stability.
    if HAZARDS in base_files and HAZARDS in head_files and HAZARDS in changes:
        base_active, base_retired, _ = parse_hazard_ids(_git_show(root, merge_base, HAZARDS))
        head_active, head_retired, parse_errors = parse_hazard_ids(_git_show(root, head, HAZARDS))
        failures.extend(parse_errors)
        if head_retired is None:
            failures.append(f'{HAZARDS}: missing <!-- retired-ids: ... --> comment at {head[:12]}')
        else:
            if base_retired:
                dropped = sorted(base_retired - head_retired)
                if dropped:
                    failures.append(f'{HAZARDS}: retired IDs dropped since base: {", ".join(dropped)}')
            removed = sorted(set(base_active) - set(head_active))
            unrecorded = [row_id for row_id in removed if row_id not in head_retired]
            if unrecorded:
                failures.append(f'{HAZARDS}: removed row IDs must be added to retired-ids: {", ".join(unrecorded)}')
            all_retired = (base_retired or set()) | head_retired
            reused = sorted(set(head_active) & all_retired)
            if reused:
                failures.append(f'{HAZARDS}: retired row ID reused: {", ".join(reused)}')

    # 2. Accidental deletion of one companion of an existing pair.
    for path, status in sorted(changes.items()):
        if status != 'D':
            continue
        partner = companion_path(path, base_files)
        if partner and partner in head_files and partner not in ENGLISH_ONLY_AGENT_DOCS:
            failures.append(f'{path}: deleted bilingual companion while {partner} remains')

    # 3. Unpaired new current doc under docs/ (outside docs/history/).
    for path, status in sorted(changes.items()):
        if status != 'A':
            continue
        if (path.startswith('docs/') and not path.startswith('docs/history/')
                and path not in ENGLISH_ONLY_AGENT_DOCS):
            if not companion_path(path, head_files):
                failures.append(f'{path}: new current doc has no bilingual companion')

    # 4. One-sided edit of an existing bilingual pair.
    for path, status in sorted(changes.items()):
        if status != 'M':
            continue
        partner = companion_path(path, head_files)
        if not partner or partner in changes:
            continue
        old_norm_text = normalize_retired_links(_git_show(root, merge_base, path))
        new_text = _git_show(root, head, path)
        old_norm = old_norm_text.splitlines()
        new_lines = new_text.splitlines()
        if old_norm == new_lines:
            continue
        matcher = difflib.SequenceMatcher(None, old_norm, new_lines)
        old_changed, new_changed = [], []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != 'equal':
                old_changed.extend(old_norm[i1:i2])
                new_changed.extend(new_lines[j1:j2])
        if (_fenced_blocks(old_norm_text) != _fenced_blocks(new_text)
                or _structural_tokens(old_changed) != _structural_tokens(new_changed)):
            failures.append(
                f'{path}: one-sided structural, numeric, code, or link edit without companion {partner}'
            )
        else:
            warnings.append(
                f'Advisory: {path}: one-sided prose edit without companion {partner} '
                '(permitted for monolingual spelling or formatting fixes only)'
            )

    if failures:
        raise ValueError('\n'.join(failures))
    return warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', help='base ref for cross-version hazard and bilingual sync checks')
    parser.add_argument('--head', default='HEAD', help='head ref for diff checks (default: HEAD)')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', '*.md'], cwd=root, text=True, encoding='utf-8').split('\0')
    links, commands = check(root, [path for path in paths if path])
    warnings = check_diff(root, args.base, args.head) if args.base else []
    for warning in warnings:
        print(warning)
    print(f'Documents checked: {links} local links and {commands} module commands')


if __name__ == '__main__':
    main()
