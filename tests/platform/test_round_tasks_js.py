from pathlib import Path
import shutil
import subprocess

import pytest


def test_round_task_status_reports_waiting_environment():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/round-tasks.js').read_text()
    script = r"""
import assert from 'node:assert/strict';
class E { constructor(tag, attrs, ...children) { this.tag=tag;this.attrs=attrs || {};this.children=children.flat(Infinity).filter(v=>v!=null); } }
const el=(tag,attrs,...children)=>new E(tag,attrs,children);
const archLabel=String,statusChip=()=>'';
""" + source.replace('import { el, archLabel, statusChip } from "./core.js";', '') + r"""
(async()=>{
  const waiting=roundTaskStatus({status:'pending',result:null,retry_environment_key:'abcdef1234567890',waiting_environment:true,
    environment_clients:[{name:'yunpeng-npu4',environment_key:'ef9c0bb6fa1d'}],environment_diff:[{field:'torch_npu',original:'a',current:'b'}]});
  assert.equal(waiting.children[0],'等待原环境');
  assert.match(waiting.attrs['data-tooltip'],/abcdef123456/);
  assert.match(waiting.attrs['data-tooltip'],/yunpeng-npu4/);
  assert.match(waiting.attrs['data-tooltip'],/torch_npu: a → b/);
  assert.equal(roundTaskStatus({status:'pending',result:null}).children[0],'待执行');
  assert.equal(roundTaskStatus({status:'leased',result:null}).children[0],'执行中');
  assert.equal(roundTaskDetail({status:'pending',detail:null,waiting_environment:true,
    environment_diff:[{field:'torch_npu',original:'a',current:'b'}]}).children[0].children[0],'torch_npu: a → b');
  console.log('ok');
})();
"""
    result = subprocess.run([node, '--input-type=module', '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'ok' in result.stdout
