from pathlib import Path
import shutil
import subprocess

import pytest


def test_case_sections_load_on_demand_retry_and_ignore_detached_results():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-repair.js').read_text()
    function = source[source.index('function lazyCaseSection('):source.index('function caseSection(')]
    script = r"""
const assert = require('node:assert/strict');
class E {
  constructor(tag, attrs, children) { this.tag=tag;this.attrs=attrs || {};this.children=children;this.open=!!this.attrs.open;this.isConnected=true;this.handlers={}; }
  replaceChildren(...children) { this.children=children; }
  addEventListener(name, fn) { this.handlers[name]=fn; }
}
const el=(tag,attrs,...children)=>new E(tag,attrs,children);
const errorBox=e=>el('error',{},e.message);
const caseSection=(id,page,scope,title)=>el('result',{},id,page,scope,title);
let calls=[], reject=false, finish;
const api=async path=>{calls.push(path);if(reject)throw Error('failed');return await new Promise(resolve=>{finish=resolve;});};
""" + function + r"""
(async()=>{
  const section=lazyCaseSection('HF1','history','历史');
  assert.equal(calls.length,0);
  section.open=true;
  const pending=section.handlers.toggle();
  assert.equal(calls.length,1);
  assert(calls[0].includes('scope=history&limit=20'));
  await section.handlers.toggle();
  assert.equal(calls.length,1);
  finish({cases:[]});await pending;
  assert.equal(section.children[1].children[0].tag,'result');
  await section.handlers.toggle();assert.equal(calls.length,1);
  reject=true;
  const retry=lazyCaseSection('HF1','regression','回归');retry.open=true;
  await retry.handlers.toggle();
  const button=retry.children[1].children[1];
  assert.equal(button.tag,'button');
  reject=false;
  const retried=button.attrs.onclick();finish({cases:[]});await retried;
  assert.equal(retry.children[1].children[0].tag,'result');
  const detached=lazyCaseSection('HF1','current','当前');detached.open=true;
  const old=detached.handlers.toggle();detached.isConnected=false;finish({cases:[]});await old;
  assert.notEqual(detached.children[1].children[0].tag,'result');
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
