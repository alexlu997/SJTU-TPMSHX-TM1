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
_UNIT = (
    r'°C|W/\(m[·*]K\)|W/mK|W/m|kW|MW|W|MPa|kPa|Pa|kg/s|g/s|m/s|'
    r'mm|cm|km|µm|μm|um|m|ms|min|hr|h|s|GiB|MiB|KiB|GB|MB|KB|B|K|%'
)
_QUANTITY = re.compile(
    rf'(?P<num>(?:(?<![A-Za-z0-9_.])[+\-\u2212])?\d+(?:[.,_]\d+)*(?:[eE][+\-\u2212]?\d+)?)'
    rf'(?:[\s\u202f]*(?P<unit>{_UNIT})(?![A-Za-z0-9_/]))?'
)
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
# Local absolute path and file:// URI detection (ignoring http:// and https:// URLs).
_HTTP_URL = re.compile(r'https?://[^\s)\]>,"\'`|]+', re.IGNORECASE)
_FILE_URI = re.compile(r'(?<![A-Za-z0-9_.])file://[^\s)\]>,"\'`|]+', re.IGNORECASE)
_LOCAL_PATH = re.compile(
    r'(?<![A-Za-z0-9_.:/~])(?:[A-Za-z]:[/\\][\w.\-]+|~[/\\][\w.\-]+|\\\\[\w.\-]+\\[\w.\-]+)'
    r'|(?<![\w.:/~])[/\\][\w.\-]+[/\\]'
)


def find_local_paths(text):
    """Return (line_number, match_text) pairs for local absolute paths or file:// URIs."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        # Strip HTTP(S) URLs first (stopping at Markdown table '|') so query values like ?url=file://... do not trigger.
        without_http = _HTTP_URL.sub(' ', line)
        for match in _FILE_URI.finditer(without_http):
            hits.append((number, match.group(0)))
        cleaned = _FILE_URI.sub(' ', without_http)
        for match in _LOCAL_PATH.finditer(cleaned):
            hits.append((number, match.group(0)))
    return hits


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


_RETIRED_LINK_MAP = frozenset(RETIRED_LINK_EQUIVALENCES)


def _non_code_link_matches(line):
    """Return _LINK matches in line that fall outside inline code spans."""
    code_spans = [(m.start(), m.end()) for m in _INLINE_CODE.finditer(line)]
    return [m for m in _LINK.finditer(line) if not any(cs <= m.start() < ce for cs, ce in code_spans)]


def _line_is_pure_retired_link_rewrite(old_line, new_line):
    """Return True if old_line -> new_line differs solely by approved retired Markdown link URLs."""
    if old_line == new_line:
        return True
    old_spans = _non_code_link_matches(old_line)
    new_spans = _non_code_link_matches(new_line)
    if len(old_spans) != len(new_spans):
        return False
    rebuilt = []
    pos = 0
    for o_m, n_m in zip(old_spans, new_spans):
        o_url = o_m.group(2).strip('<>')
        n_url = n_m.group(2).strip('<>')
        if o_url != n_url and (o_url, n_url) not in _RETIRED_LINK_MAP:
            return False
        # Replace only the link URL span (group 2) so '!', '[label]', angle brackets, and title must stay identical.
        url_start, url_end = o_m.start(2), o_m.end(2)
        if o_m.group(2).startswith('<') and o_m.group(2).endswith('>'):
            replacement_url = f'<{n_url}>'
        else:
            replacement_url = n_url
        rebuilt.append(old_line[pos:url_start])
        rebuilt.append(replacement_url)
        pos = url_end
    rebuilt.append(old_line[pos:])
    return ''.join(rebuilt) == new_line


def _is_pure_retired_link_rewrite(old_lines, new_lines):
    """Return True if old_lines -> new_lines differs solely by approved retired Markdown link URLs."""
    if len(old_lines) != len(new_lines):
        return False
    return all(_line_is_pure_retired_link_rewrite(o, n) for o, n in zip(old_lines, new_lines))


def _headings_match_with_retirements(old_headings, new_headings):
    if len(old_headings) != len(new_headings):
        return False
    return all(
        old_level == new_level and _line_is_pure_retired_link_rewrite(old_text, new_text)
        for (old_level, old_text), (new_level, new_text) in zip(old_headings, new_headings)
    )


def _links_match_with_retirements(old_links, new_links):
    if len(old_links) != len(new_links):
        return False
    for (old_label, old_target), (new_label, new_target) in zip(old_links, new_links):
        if old_label != new_label:
            return False
        if old_target != new_target and (old_target, new_target) not in _RETIRED_LINK_MAP:
            return False
    return True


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
    if fence:
        blocks.append('\n'.join(current))
    return blocks


def _structural_tokens(lines):
    """Extract contract-bearing tokens: headings, signed quantities/units, inline code, and links."""
    headings, quantities, codes, links = [], [], [], []
    for line in lines:
        heading = _HEADING.match(line)
        if heading:
            headings.append((len(heading.group(1)), heading.group(2).strip()))
        codes.extend(match.group(0) for match in _INLINE_CODE.finditer(line))
        no_code = _INLINE_CODE.sub('', line)
        links.extend((match.group(1).strip(), match.group(2).strip('<>')) for match in _LINK.finditer(no_code))
        no_targets = _LINK.sub(lambda match: match.group(1), no_code)
        quantities.extend(
            (match.group('num').replace('\u2212', '-'), match.group('unit') or '')
            for match in _QUANTITY.finditer(no_targets)
        )
    return headings, quantities, codes, links


def check(root, paths, *, require_repo_files=False):
    root = Path(root)
    path_set = set(paths)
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
    if require_repo_files:
        if CLAUDE_MD not in path_set or not (root / CLAUDE_MD).is_file():
            failures.append(f'{CLAUDE_MD}: required file is missing or untracked')
        if HAZARDS not in path_set or not (root / HAZARDS).is_file():
            failures.append(f'{HAZARDS}: required file is missing or untracked')
    if (CLAUDE_MD in path_set or (root / CLAUDE_MD).is_file()) and (root / CLAUDE_MD).is_file():
        claude_text = (root / CLAUDE_MD).read_text(encoding='utf-8').strip()
        if claude_text != CLAUDE_MD_EXPECTED:
            failures.append(f'{CLAUDE_MD}: must contain only {CLAUDE_MD_EXPECTED!r} (got {claude_text!r})')
    if HAZARDS in path_set and (root / HAZARDS).is_file():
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
        failures.extend(f'{HAZARDS}:{number}: local absolute path ({hit})'
                        for number, hit in find_local_paths(text))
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
    merge_base = _git(root, 'merge-base', base, head).strip()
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

    # 0. Required repository files must not be deleted.
    for required in (CLAUDE_MD, HAZARDS):
        if required in base_files and required not in head_files:
            failures.append(f'{required}: required file was deleted')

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
        old_text = _git_show(root, merge_base, path)
        new_text = _git_show(root, head, path)
        if old_text == new_text:
            continue
        if _fenced_blocks(old_text) != _fenced_blocks(new_text):
            failures.append(
                f'{path}: one-sided structural, numeric, code, or link edit without companion {partner}'
            )
            continue
        old_lines = prose(old_text).splitlines()
        new_lines = prose(new_text).splitlines()
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
        old_changed, new_changed = [], []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != 'equal':
                old_changed.extend(old_lines[i1:i2])
                new_changed.extend(new_lines[j1:j2])
        old_h, old_q, old_c, old_l = _structural_tokens(old_changed)
        new_h, new_q, new_c, new_l = _structural_tokens(new_changed)
        if (not _headings_match_with_retirements(old_h, new_h) or old_q != new_q or old_c != new_c
                or not _links_match_with_retirements(old_l, new_l)):
            failures.append(
                f'{path}: one-sided structural, numeric, code, or link edit without companion {partner}'
            )
        elif not _is_pure_retired_link_rewrite(old_changed, new_changed):
            warnings.append(
                f'Advisory: {path}: one-sided prose edit without companion {partner} '
                '(permitted for monolingual spelling or formatting fixes only)'
            )

    if failures:
        raise ValueError('\n'.join(failures))
    return warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, help='repository root to check (default: script repo root)')
    parser.add_argument('--base', help='base ref for cross-version hazard and bilingual sync checks')
    parser.add_argument('--head', default='HEAD', help='head ref for diff checks (default: HEAD)')
    args = parser.parse_args(argv)
    root = args.root.resolve() if args.root else Path(__file__).resolve().parents[2]
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', '*.md'], cwd=root, text=True, encoding='utf-8').split('\0')
    links, commands = check(root, [path for path in paths if path], require_repo_files=True)
    warnings = check_diff(root, args.base, args.head) if args.base else []
    for warning in warnings:
        print(warning)
    print(f'Documents checked: {links} local links and {commands} module commands')


if __name__ == '__main__':
    main()
