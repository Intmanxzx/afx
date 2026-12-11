from pathlib import Path
import shutil
import subprocess

import pytest


def test_completed_round_tasks_batch_retest_and_running_round_cancel():
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path("autofusex/server/static/page-discovery.js").read_text()
    start = source.index("function loadIssueRoundTasks")
    end = source.index("async function addRetestParticipants")
    helper = source[start:end]
    script = r'''
const assert = require('node:assert/strict');
class E {
  constructor(tag, attrs, children) {
    this.tag = tag; this.attrs = attrs || {};
    this.children = children.flat(Infinity).filter(v => v != null);
    Object.assign(this, this.attrs);
  }
  replaceChildren(...children) { this.children = children.flat(Infinity).filter(v => v != null); }
  prepend(...children) { this.children = [...children, ...this.children]; }
  setAttribute(key, value) { this.attrs[key] = value; }
}
const el = (tag, attrs, ...children) => new E(tag, attrs, children);
const all = node => node instanceof E ? [node, ...node.children.flatMap(all)] : [];
const caseTable = (rows, {extra}) => el('table', {}, rows.map(task =>
  el('tr', {}, ...extra.map(([, render]) => el('td', {}, render(task))))));
let tasks, calls = [], drawer = null, doneCalls = 0, confirmed = true;
const api = async (path, options) => {
  calls.push({path, options});
  return {tasks, page:1,total_pages:1,total:tasks.length};
};
const rkey = () => 'round-key';
const retestDrawer = (...args) => { drawer = args; };
const errorBox = message => el('div', {class:'error'}, message);
const pagination = () => el("nav");
const openCase = () => {};
const confirm = () => confirmed;
''' + helper + r'''
(async()=>{
  tasks = [
    {task_id:1,case_key:'CASE-A',backend:'af-mlir',status:'done',result:'pass',assigned_user:'yunpeng'},
    {task_id:2,case_key:'CASE-B',backend:'af-legacy',status:'done',result:'fail',assigned_user:'root'},
  ];
  let container = el('div'); container.isConnected = true;
  let load = loadIssueRoundTasks(container, {issue_id:'MF5640',round_no:9,participants:['yunpeng','root']}, async()=>{doneCalls++;});
  await load();
  const inputs = all(container).filter(n => n.tag === 'input');
  assert.equal(inputs.length, 2);
  assert.match(inputs[0].attrs['aria-label'], /^复测 CASE-A$/);
  inputs.forEach(input => input.onchange({target:{checked:true}}));
  const retest = all(container).find(n => n.tag === 'button' && n.children.includes('批量复测选中用例'));
  assert.equal(retest.disabled, false);
  await retest.onclick();
  assert.deepEqual(drawer[0], ['CASE-A', 'CASE-B']);
  assert.deepEqual(drawer[1], []);
  assert.deepEqual(drawer[2].selectedBackends, ['af-mlir', 'af-legacy']);
  assert.deepEqual(drawer[2].userIds, ['yunpeng', 'root']);
  assert.equal(doneCalls, 0);

  tasks = [{task_id:3,case_key:'CASE-RUNNING',backend:'af-mlir',status:'pending',result:null,assigned_user:null}];
  calls = [];
  container = el('div'); container.isConnected = true;
  load = loadIssueRoundTasks(container, {issue_id:'MF5640',round_no:10,participants:['yunpeng']}, async()=>{doneCalls++;});
  await load();
  const checkbox = all(container).find(n => n.tag === 'input');
  assert.match(checkbox.attrs['aria-label'], /^取消 CASE-RUNNING$/);
  checkbox.onchange({target:{checked:true}});
  const cancel = all(container).find(n => n.tag === 'button' && n.children.includes('取消选中任务'));
  await cancel.onclick();
  assert.equal(calls.at(-1).path, '/api/issues/MF5640/rounds/10/cancel');
  assert.deepEqual(calls.at(-1).options.body.task_ids, [3]);
  assert.equal(doneCalls, 1);

  tasks = [];
  container = el('div'); container.isConnected = true;
  await loadIssueRoundTasks(container, {issue_id:'MF5640',round_no:11}, async()=>{})().catch(()=>{});
  assert.ok(all(container).some(n => n.children.includes('本轮没有任务。')));
  console.log('ok');
})().catch(error => {console.error(error); process.exitCode=1;});
'''
    result = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
