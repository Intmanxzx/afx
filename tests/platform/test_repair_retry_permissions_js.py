from pathlib import Path
import shutil
import subprocess

import pytest


def test_round_marking_permissions_and_inline_refresh():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-repair.js').read_text()
    script = r'''
const assert = require('node:assert/strict');
class E {
  constructor(tag, attrs, children) { this.tag=tag;this.attrs=attrs;Object.assign(this,attrs);this.children=children.flat(Infinity).filter(v=>v!=null); }
  replaceChildren(...children) { this.children=children; }
  setAttribute(key,value) { this.attrs[key]=value; }
}
const el = (tag, attrs, ...children) => new E(tag, attrs, children);
const all = n => n instanceof E ? [n,...n.children.flatMap(all)] : [];
let me, calls=[];
let pager;
const isAdmin = () => me?.role === 'admin';
const fmt=String,archLabel=String,rkey=()=> 'retry-test',issueDrawer=()=>{},alert=()=>{};
const openCase=()=>{};
const qs=value=>'?'+new URLSearchParams(value).toString();
const paginatedList=(content,onchange,subject)=>({element:el('div',{class:'paginated-list'},content),update:(page,pages,total)=>{pager={page,pages,total,onchange,subject};}});
const caseTable=(rows,{extra})=>el('table',{},rows.map(row=>el('tr',{},row.result,row.target_issue_id,...extra.map(([,render])=>render(row)))));
const assignmentEditor=(id,done)=>el('button',{onclick:done},'标记问题');
const tasks=[{task_id:1,case_key:'pass',status:'done',result:'pass'},
  {task_id:2,case_id:2,case_key:'abnormal',status:'invalid',result:'invalid'}];
let latest;
const api=async (path, options)=> {
  calls.push({path,options});
  if (path === '/api/admin/users') return {users:[{user_id:'admin',role:'admin',status:'active'}]};
  if (path.endsWith('?view=related')) return latest;
  if (path.includes('/tasks?')) return {tasks,page:1,page_size:20,total:tasks.length,total_pages:1};
  return tasks;
};
''' + source[source.index('function roundPanel('):source.index('function evidenceVerdict(')]
    script += r'''
(async()=>{
  const issue={owner_user:'owner',lease_expires_at:Date.now()+60000,status:'claimed',round_no:2};
  const round={round_no:2,kind:'verify',outcome:'invalid'};
  for (const [user,patch,rpatch,allowed] of [
    [{user_id:'owner',role:'developer'},{},{},true],
    [{user_id:'admin',role:'admin'},{},{},true],
    [{user_id:'other',role:'developer'},{},{},true],
    [null,{},{},false],
    [{user_id:'owner',role:'viewer'},{},{},false],
    [{user_id:'owner',role:'developer'},{lease_expires_at:1},{},true],
    [{user_id:'owner',role:'developer'},{},{round_no:1},false],
    [{user_id:'owner',role:'developer'},{},{outcome:'passed'},false],
    [{user_id:'owner',role:'developer'},{status:'closed'},{},false]
  ]) {
    me=user;
    const panel=roundPanel('MF1',{...round,...rpatch},{...issue,...patch});
    await Promise.resolve();
    const toggle=all(panel).find(n=>n.attrs.class==='round-toggle');
    await toggle.attrs.onclick();
        const taskCall=calls.find(c=>c.path.includes('/tasks?'));
        assert.ok(taskCall, JSON.stringify(calls));
        assert.match(taskCall.path, /page=1&limit=20/);
        assert.equal(pager.page, 1); assert.equal(pager.pages, 1);
        assert.equal(pager.total, tasks.length); assert.equal(pager.subject, '任务');
    assert.equal(all(panel).filter(n=>n.children.includes('标记问题')).length, allowed ? 1 : 0);
    assert.ok(!all(panel).some(n=>n.tag==='input'));
  }
  me={user_id:'owner',role:'developer'};
  tasks[1].case_id=2;
  const panel=roundPanel('MF1',round,issue);
  const toggle=all(panel).find(n=>n.attrs.class==='round-toggle');
  await toggle.attrs.onclick();
  const mark=all(panel).find(n=>n.children.includes('标记问题'));
  tasks[1]={...tasks[1],status:'done',result:'skip',target_issue_id:'HF14846'};
  latest={...issue,status:'summarizing',rounds:[{...round,outcome:'passed',pass_count:1,fail_count:0,invalid_count:0}]};
  await mark.attrs.onclick();
  assert.equal(toggle.attrs['aria-expanded'],'true');
  assert.equal(toggle.textContent,'收起任务');
  assert.equal(all(panel).find(n=>n.attrs.class==='round-tasks').hidden,false);
  assert.ok(all(panel).some(n=>n.tag==='tr' && n.children.includes('HF14846')));
  assert.ok(all(panel).some(n=>n.attrs.class==='chip ok' && n.children.includes('通过')));
  assert.ok(!all(panel).some(n=>n.children.includes('标记问题')));
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
