"""Check repository document links and concrete project module commands."""
import re
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlsplit

_LINK = re.compile(r'!?\[([^\]\n]*)\]\((<[^>\n]+>|[^\s)]+)(?:\s+"[^"]*")?\)')
_FENCE = re.compile(r'^\s*(`{3,}|~{3,})')
_INLINE_CODE = re.compile(r'(?P<ticks>`+).*?(?P=ticks)')
_LINE_FRAGMENT = re.compile(r'^L(\d+)(?:-L(\d+))?$')
# The public hazard index: at most 15 rows and no local absolute paths.
HAZARDS, HAZARD_ROWS = 'docs/agent-hazards.md', 15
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
    if HAZARDS in paths:
        text = (root / HAZARDS).read_text(encoding='utf-8')
        rows = len(re.findall(r'^\s*\|\s*H\d+\s*\|', text, re.MULTILINE))
        if rows > HAZARD_ROWS:
            failures.append(f'{HAZARDS}: {rows} rows; the limit is {HAZARD_ROWS}')
        failures.extend(f'{HAZARDS}:{number}: local absolute path'
                        for number, line in enumerate(text.splitlines(), 1) if _LOCAL_PATH.search(line))
    if failures:
        raise ValueError('\n'.join(failures))
    return links, commands


def main():
    root = Path(__file__).resolve().parents[2]
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', '*.md'], cwd=root, text=True).split('\0')
    links, commands = check(root, [path for path in paths if path])
    print(f'Documents checked: {links} local links and {commands} module commands')


if __name__ == '__main__':
    main()
