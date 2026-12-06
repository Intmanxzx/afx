from pathlib import Path
import re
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
const archLabel=String,statusChip=t=>t.function_status+'/'+t.accuracy_ref;
""" + re.sub(r'^import [^\n]*from "[^"]+";\n', '', source, flags=re.M) + r"""
(async()=>{
  const waiting=roundTaskStatus({status:'pending',result:null,retry_environment_key:'abcdef1234567890',waiting_environment:true,
    environment_clients:[{name:'yunpeng-npu4',environment_key:'ef9c0bb6fa1d'}],environment_diff:[{field:'torch_npu',original:'a',current:'b'}]});
  assert.equal(waiting.children[0],'等待原环境');
  assert.match(waiting.attrs['data-tooltip'],/abcdef123456/);
  assert.match(waiting.attrs['data-tooltip'],/yunpeng-npu4/);
  assert.match(waiting.attrs['data-tooltip'],/torch_npu: a → b/);
  assert.equal(roundTaskStatus({status:'pending',result:null}).children[0],'待执行');
  assert.equal(roundTaskStatus({status:'leased',result:null}).children[0],'执行中');
  const pass = {status:'done', result:'pass', function_status:'pass', accuracy_ref:'eager-npu'};
  assert.equal(roundTaskDetail(pass), null);
  assert.equal(roundTaskStatus(pass), 'pass/eager-npu');
  const noAF = {status:'done', function_status:'unsupported', detail:'no_autofuse_coverage',
    invalid_reason:'no_autofuse_coverage'};
  assert.equal(roundTaskStatus({...noAF, result:'fail'}).children[0], '无AF融合');
  assert.equal(roundTaskDetail({result:'skip', detail:'verification_error_changed'}).children[0], '原错误已消失');
  for (const task of [
    {...noAF, result:'skip', target_issue_id:'HF14846'},
    {status:'done', result:'skip', detail:'→ MF123; reused skip from task 42'},
  ]) {
    const destination = task.target_issue_id || 'MF123';
    assert.equal(roundTaskStatus(task).children[0], '跳过');
    const detail = roundTaskDetail(task, id => assert.equal(id, destination));
    assert.equal(detail.tag, 'a');
    assert.equal(detail.children[0], (task.target_issue_id ? '转->' : '当时匹配 ') + destination);
    detail.attrs.onclick({preventDefault() {}});
  }
  console.log('ok');
})();
"""
    result = subprocess.run([node, '--input-type=module', '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'ok' in result.stdout
