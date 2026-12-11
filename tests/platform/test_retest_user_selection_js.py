from pathlib import Path
import shutil
import subprocess

import pytest


def test_retest_user_selection_is_available_to_developers():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-discovery.js').read_text()
    start = source.index('export async function retestDrawer')
    end = source.index('export async function pinGlobal')
    helper = source[start:end].replace('export async function retestDrawer', 'async function retestDrawer', 1)
    script = r'''
const assert = require('node:assert/strict');
class E {
  constructor(tag, attrs, children) {
    this.tag=tag; this.attrs=attrs||{}; Object.assign(this,attrs);
    this.children=children.flat(Infinity).filter(v=>v!=null);
  }
  replaceChildren(...children) { this.children=children.flat(Infinity).filter(v=>v!=null); }
  querySelector(selector) { return all(this).slice(1).find(n=>n.tag===selector.replace(/[^a-z]/g,'')) || null; }
}
const all = n => n instanceof E ? [n,...n.children.flatMap(all)] : [];
const el = (tag, attrs, ...children) => new E(tag, attrs, children);
const BACKEND_LABEL = {cpu:'CPU','af-mlir':'MLIR','af-legacy':'Legacy','triton-npu':'TritonNPU','eager-npu':'EagerNPU'};
const label = value => BACKEND_LABEL[value] || value;
const errorBox = message => el('div',{class:'error'},message);
const me = {user_id:'dev',role:'developer'};
const rkey = () => 'request-key';
const go = () => {};
let drawer, calls=[];
const openDrawer = (...args) => { drawer=args; };
const api = async (path, options) => {
  calls.push({path,options});
  if (path === '/api/retest-users') return {users:[
    {user_id:'dev',display_name:'Dev User',role:'developer',status:'active'},
    {user_id:'root',display_name:'Root User',role:'admin',status:'active'}]};
  if (path === '/api/retest-plans') return {plan_id:'a'.repeat(32)};
  if (path === '/api/retests') return {tasks:2};
  throw new Error('unexpected '+path);
};
''' + helper + r'''
(async()=>{
  await retestDrawer(['CASE-A'],[],{});
  assert.equal(calls[0].path, '/api/retest-users');
  const content = el('div',{},drawer);
  const userInputs = all(content).filter(n => n.tag==='input' && n.attrs.type==='checkbox' && ['dev','root'].includes(n.attrs.value));
  assert.equal(userInputs.length, 2);
  assert.deepEqual(userInputs.filter(i=>i.checked).map(i=>i.value), ['dev']);
  const submit = all(content).find(n=>n.tag==='button' && n.children.includes('提交复测'));
  await submit.onclick();
  let request = calls.find(c=>c.path==='/api/retests');
  assert.deepEqual(request.options.body.user_ids, ['dev']);

  calls=[];
  await retestDrawer(['CASE-B'],[],{});
  const nextContent = el('div',{},drawer);
  const nextUsers = all(nextContent).filter(n => n.tag==='input' && n.attrs.type==='checkbox' && ['dev','root'].includes(n.attrs.value));
  nextUsers.find(i=>i.attrs.value==='dev').checked=false;
  nextUsers.find(i=>i.attrs.value==='root').checked=true;
  const nextSubmit = all(nextContent).find(n=>n.tag==='button' && n.children.includes('提交复测'));
  await nextSubmit.onclick();
  request = calls.find(c=>c.path==='/api/retests');
  assert.deepEqual(request.options.body.user_ids, ['root']);
  console.log('ok');
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'ok' in result.stdout
