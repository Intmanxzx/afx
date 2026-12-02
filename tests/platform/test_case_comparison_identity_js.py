from pathlib import Path
import shutil
import subprocess

import pytest


def test_case_comparison_keeps_chip_identity_and_current_heads():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-case.js').read_text()
    start = source.index('    const latest = {};')
    end = source.index('    const rows = Object.values(latest)', start)
    script = "const assert=require('node:assert/strict');\n" + '''
const executions = [
 {backend:'af-mlir',npu_arch:'950',exec_uuid:'950-new',is_head:true},
 {backend:'af-mlir',npu_arch:'910b',exec_uuid:'910-old',is_head:false},
 {backend:'af-mlir',npu_arch:'910b',exec_uuid:'910-head',is_head:true},
 {backend:'af-mlir',npu_arch:'950',exec_uuid:'950-old',is_head:false},
];
''' + source[start:end] + '''
assert.deepEqual(Object.values(latest).map(e=>e.exec_uuid), ['950-new','910-head']);
'''
    subprocess.run([node, '-e', script], check=True, capture_output=True, text=True)
