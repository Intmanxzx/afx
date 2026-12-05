"""Browser modules must parse as ESM and their named imports must exist."""
from pathlib import Path
import re
import shutil
import subprocess

import pytest

STATIC = Path('autofusex/server/static')


def test_static_modules_parse_as_esm():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    failures = []
    for path in sorted(STATIC.glob('*.js')):
        result = subprocess.run([node, '--input-type=module', '--check'], input=path.read_text(), capture_output=True, text=True)
        if result.returncode != 0:
            failures.append(f'{path}: {result.stderr.strip().splitlines()[-1] if result.stderr.strip() else result.returncode}')
    assert not failures, '\n'.join(failures)


def exports_of(source):
    names = set(re.findall(r'export\s+(?:async\s+)?(?:function|const|let|class)\s+([A-Za-z_$][\w$]*)', source))
    for block in re.findall(r'export\s*\{([^}]*)\}', source):
        for item in block.split(','):
            item = item.strip().split(' as ')
            if item:
                names.add(item[-1].strip())
    return names


def test_named_imports_resolve():
    failures = []
    for path in sorted(STATIC.glob('*.js')):
        for names, target in re.findall(r'import\s*\{([^}]*)\}\s*from\s*["\'](\./[\w.-]+\.js)["\']', path.read_text()):
            resolved = STATIC / target[2:]
            if not resolved.exists():
                failures.append(f'{path}: missing module {target}')
                continue
            provided = exports_of(resolved.read_text())
            for name in (n.strip() for n in names.split(',')):
                if name and name not in provided:
                    failures.append(f'{path}: {target} does not export {name}')
    assert not failures, '\n'.join(failures)
