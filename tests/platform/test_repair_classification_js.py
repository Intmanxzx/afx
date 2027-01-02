"""Repair labels share discovery's status widget and use each case's execution."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_repair_issue_and_case_classification_widgets():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    root = Path('autofusex/server/static')
    core = (root / 'core.js').read_text()
    widgets = (root / 'widgets.js').read_text()
    repair = (root / 'page-repair.js').read_text()
    script = r'''
const assert = require('node:assert/strict');
class E {
  closest() { return {classList:{contains:()=>false}}; }
  addEventListener() {}
  replaceChildren(...children) { this.children = children; }
  constructor(tag, attrs, children) {
    this.isConnected = true; this.open = !!attrs?.open;
    this.tag = tag; this.attrs = attrs; this.children = children.flat(Infinity).filter(v => v != null);
  }
}
const el = (tag, attrs, ...children) => new E(tag, attrs, children);
const text = n => n instanceof E ? n.children.map(text).join('') : String(n);
const label = String, archLabel = String, caseLabel = c => c.case_key, openCase=()=>{};
const TREATMENTS = [['ignore','忽略'],['low','低级'],['normal','中等'],['high','高级']];
let drawerNodes = [];
const openDrawer = (...nodes) => { drawerNodes = nodes; };
const retryableMutation=()=>()=>{}, eventHistory=()=>el('details',{});
let issueDrawerCurrent = null;
const me = null, openRelatedIssue=()=>{}, prVerificationLabel=()=>'', agentClusterPanel=()=>el('div',{}), reportPanel=()=>el('section',{}), membershipHistory=()=>el('details',{}), operationHistory=()=>el('details',{});
const isAdmin = () => false, STATUS_LABEL = {open:'未领取'}, time = String, fmt = String;
const qs = value => '?' + new URLSearchParams(value).toString();
const paginatedList = content => ({element:el('div', {class:'paginated-list'}, content), update(){}});
const fixture = {issue_id:'F1', title:'DUPLICATE TITLE', dimension:'function', category:'af_fronted',
  treatment:'normal', status:'open', rounds:[], events:[], arches:[], backend:'af-mlir',
  classifications:[{function_status:'ascgraph_fail',fail_stage:'af_fronted'}], log_summary:'retained error'};
const api = async path => path.includes('/F1') && !path.includes('/cases') ? {...fixture, backends:['af-mlir']}  : {cases:[]};
const subway = () => el('div', {});
''' + core[core.index('export const STAGE_LABEL'):core.index('// Offer current')].replace('export ', '')
    script += widgets[widgets.index('export function statusChip'):].replace('export ', '')
    summary = (root / 'issue-summary.js').read_text()
    script += summary[summary.index('export function issueClassification'):].replace('export ', '')
    table = (root / 'round-tasks.js').read_text()
    script += table[table.index('export function environmentWaitText'):].replace('export ', '')
    script += repair[repair.index('function similarLink'):repair.index('function subway')]
    script += repair[repair.index('export async function issueDrawer'):repair.index('function evidenceVerdict')].replace('export ', '')
    script += repair[repair.index('function evidenceVerdict'):]
    script += r'''
for (const kind of ['verify', 'regress']) {
  const panel = roundPanel('F1', {round_no:1, kind, fix_version:'9.2.0', outcome:'passed',
    task_count:1000, pass_count:979, fail_count:0, invalid_count:0, no_autofuse_count:21});
  assert(text(panel).includes('版本 9.2.0 · 任务 1000 · 通过 979 · 失败 0 · 无效 0 · 无AF融合 21'));
  const count = panel.children[1].children[1].children.find(node => node instanceof E);
  assert.equal(count.attrs.class, 'round-no-autofuse');
  assert.equal(text(count), '无AF融合 21');
}
const frontend = {function_status:'ascgraph_fail', fail_stage:'af_fronted'};
const compile = {function_status:'compile_fail', fail_stage:'mlir'};
const runtime = {function_status:'runtime_fail', fail_stage:'aclnn'};
for (const category of ['af_fronted','graph_check','lowering']) {
  assert.equal(text(issueClassification({category, classifications:[frontend]})), text(statusChip(frontend)));
}
assert.equal(text(issueClassification({classifications:[compile,runtime]})),
  text(statusChip(compile)) + text(statusChip(runtime)));
assert.equal(text(issueClassification({classifications:[]})), '未知');
assert.equal(text(issueClassification({classifications:[],current_case_count:0})), '无当前关联');
const table = caseList([
  {case_key:'one', backend:'af-mlir', npu_arch:'910b', ...compile, head_function_status:'compile_fail',head_fail_stage:'mlir'},
  {case_key:'one', backend:'af-legacy', npu_arch:'910b', ...runtime, head_function_status:'runtime_fail',head_fail_stage:'aclnn'},
  {case_key:'two', backend:'af-mlir', npu_arch:'910b', ...compile}
], 'current');
assert.deepEqual(table.children[0].children[0].children.map(text),
  ['用例','芯片','后端','Agent修复验证','不能修复原因','修复PR']);
const rows = table.children[1].children;
assert.equal(rows[0].children.length, 6);
assert.equal(text(rows[0].children[3]), '未验证');
assert.equal(text(rows[1].children[3]), '未验证');
assert.equal(text(rows[2].children[3]), '未验证');
assert.equal(text(rows[0].children[4]), '—');
assert.equal(text(rows[0].children[5]), '—');
const currentPass = caseList([{case_key:'fixed', ...compile, head_function_status:'pass', head_accuracy_status:'pass', repair_status:'passed'}], 'current');
assert.equal(text(currentPass.children[1].children[0].children[3]), '通过');
const fixed = caseList([{case_key:'fixed', ...compile, repair_status:'passed'}], 'current', 'F1', 'https://example.test/pr/1');
assert.equal(text(fixed.children[1].children[0].children[5]), 'PR');
assert.equal(fixed.children[1].children[0].children[5].children[0].tag, 'a');
assert.equal(fixed.children[1].children[0].children[5].children[0].attrs.href, 'https://example.test/pr/1');
const unresolvable = caseList([{case_key:'u', backend:'af-mlir', npu_arch:'910b', ...compile,
  repair_status:'unresolvable', repair_reason:'非 AutoFusion 问题：关闭 AF 后同样失败'}], 'current');
assert.equal(text(unresolvable.children[1].children[0].children[3]), '无法修复');
assert.equal(unresolvable.children[1].children[0].children[3].children[0].attrs['data-tooltip'], '非 AutoFusion 问题：关闭 AF 后同样失败');
assert.equal(text(unresolvable.children[1].children[0].children[4]), '非 AutoFusion 问题：关闭 AF 后同样失败');
assert.equal(unresolvable.children[1].children[0].children[4].children[0].attrs['data-tooltip'], '非 AutoFusion 问题：关闭 AF 后同样失败');
assert.equal(text(unresolvable.children[1].children[0].children[5]), '—');
const history = caseList([{case_key:'one', backend:'af-mlir', npu_arch:'910b',
  head_function_status:'compile_fail', head_fail_stage:'mlir', function_status:'pass',
  run_kind:'verify', result:'pass', current_issue_id:'F2'}]);
assert.deepEqual(history.children[0].children[0].children.map(text),
  ['用例','芯片','后端','结果','结果说明']);
const evidence = history.children[1].children[0].children;
assert.equal(evidence.length, 5);
assert.equal(text(evidence[3]), text(statusChip(compile)));
assert.equal(text(evidence[4]), '查看历史候选包验证功能通过当时对本问题的结论：通过当前问题 F2');
for (const [result, expected] of [['pass','通过'],['fail','失败'],['skip','跳过'],['invalid','无效'],[null,'未记录']]) {
  assert.equal(text(evidenceVerdict({result})), expected);
}
const mixed = caseList([
  {case_key:'passed-now', head_function_status:'pass', head_accuracy_status:'pass', result:'fail', ...compile},
  {case_key:'accuracy-now', head_function_status:'pass', head_accuracy_status:'fail', result:'fail', ...compile}
]).children[1].children;
assert.equal(text(mixed[0].children[3]), '通过');
assert.equal(text(mixed[1].children[3]), '精度失败');
assert.equal(mixed[0].children[3].children.length, 1);
assert.equal(mixed[1].children[3].children.length, 1);
assert.equal(mixed[0].children[4].children[0].tag, 'details');
assert.equal(mixed[0].children[4].children[0].attrs.open, undefined);
for (const [dimension, expected, cls] of [['function','构图失败 · AF前端','bad'],
    ['accuracy','精度失败','warn'], ['performance','性能问题','bad']]) {
  const cell = issueCell({...fixture, dimension});
  const link = cell.children[0];
  const summary = link.children[0];
  assert.equal(cell.attrs.class, 'issue-cell');
  assert.equal(link.tag, 'a');
  assert.equal(link.attrs['aria-label'], '查看问题 F1 详情');
  assert.equal(typeof link.attrs.onclick, 'function');
  assert.equal(text(summary.children[0]), 'F1');
  assert.equal(text(summary.children[1]), '中等');
  assert.equal(summary.children[1].attrs.class, 'chip priority-normal');
  assert.equal(text(summary.children[2]), expected);
  assert(text(summary.children[2]).includes(expected));
  if (dimension !== 'function') assert.equal(summary.children[2].attrs.class, 'chip ' + cls);
}
const accuracy = {...fixture, dimension:"accuracy", category:"Reduce · finite · 2-10x · <=1% · contiguous · "};
const accuracyDescription = "Reduce/有限值/超容差:2–10x/错误比例:≤1%/错误形态:连续";
assert.equal(accuracyReason(accuracy), accuracyDescription);
assert(text(issueCell(accuracy)).includes(accuracyDescription));
assert.equal(accuracyReason({category:"Reduce"}), "Reduce");
(async () => {
  await issueDrawer('F1');
  const rendered = drawerNodes.map(text).join('');
  assert(!rendered.includes('DUPLICATE TITLE'));
  assert.equal(rendered.split('retained error').length - 1, 1);
})().catch(error => {console.error(error); process.exitCode = 1;});
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
