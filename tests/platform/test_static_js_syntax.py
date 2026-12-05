"""Every browser module must parse as ECMAScript; node --check alone treats .js as CommonJS."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_static_modules_parse_as_esm():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    failures = []
    for path in sorted(Path('autofusex/server/static').glob('*.js')):
        result = subprocess.run([node, '--input-type=module', '--check'], input=path.read_text(), capture_output=True, text=True)
        if result.returncode != 0:
            failures.append(f'{path}: {result.stderr.strip().splitlines()[-1] if result.stderr.strip() else result.returncode}')
    assert not failures, '\n'.join(failures)
