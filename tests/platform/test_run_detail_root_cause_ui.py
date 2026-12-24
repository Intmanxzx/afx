from pathlib import Path
import shutil
import subprocess

import pytest


def test_run_detail_agent_root_cause_copy():
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path("autofusex/server/static/page-runs.js").read_text()
    assert "失败原因" not in source
    for text in ("Agent 分析根因", "关联问题", "issuesByCaseMap", "analysesByCase", "runEnvironmentIssue", "环境异常", "排队中", "分析中",
                 "/api/agent-analysis/runs/${runId}",
                 "M:testdev:${task.case_id}", '"框架", "执行结果"', 'colspan: "9"', 'colspan: "8"'):
        assert text in source
    assert "批跑状态" not in source
    helpers = source[source.index("async function copyText("):source.index("function failureBreakdown(")]
    harness = r'''
const assert = require('assert');
const el = (tag, attrs, ...children) => {
  const node = {tag, attrs: attrs || {}, children: children.flat(Infinity), style: {}, hidden: false, listeners: {},
    append(...items) { this.children.push(...items.flat(Infinity)); },
    replaceChildren(...items) { this.children = items.flat(Infinity).filter(Boolean); },
    setAttribute(key, value) { this.attrs[key] = value; },
    removeAttribute(key) { delete this.attrs[key]; },
    addEventListener(key, fn) { (this.listeners[key] ||= []).push(fn); },
    getBoundingClientRect() { return {left: 20, top: 30, bottom: 50, right: 220, width: 200, height: 20}; },
    contains(value) { return value === this || this.children.some(child => child && child.contains && child.contains(value)); }};
  return node;
};
const text = value => value && typeof value === 'object'
  ? (value.textContent !== undefined ? value.textContent : value.children.map(text).join(' '))
  : String(value ?? '');
const find = (node, predicate) => node && typeof node === 'object'
  ? [...(predicate(node) ? [node] : []), ...(node.children || []).flatMap(child => find(child, predicate))] : [];
let copied = null;
const navigator = {clipboard: {writeText: async value => { copied = value; }}};
const document = {body: {appended: [], append(node) { this.appended.push(node); }}, createElement() { return el('textarea'); }};
const window = {addEventListener() {}};
const innerWidth = 1000;
const innerHeight = 700;
const timers = [];
const setTimeout = (fn, ms) => timers.push([fn, ms]);
'''
    assertions = r'''
assert.strictEqual(agentRootCauseCell({result: 'pass'}, {cause_code: 'x', summary: 'y'}), '—');
assert.strictEqual(agentRootCauseCell({result: 'fail'}, null), '—');
assert.strictEqual(text(agentRootCauseCell({result: 'fail'}, null, {status: 'pending'})), '排队中');
assert.strictEqual(text(agentRootCauseCell({result: 'fail'}, null, {status: 'claimed'})), '分析中');
assert.strictEqual(text(agentRootCauseCell({result: 'fail'}, null, {status: 'failed', error: 'x'})), '分析失败');
assert.strictEqual(text(agentRootCauseCell({result: 'fail'}, null, {status: 'insufficient_evidence'})), '证据不足');
const summary = '错误片段、错误机制和触发条件';
const cell = agentRootCauseCell({result: 'fail'}, {cause_code: 'compile_root', summary});
assert.strictEqual(text(cell), 'compile_root ' + summary);
assert(!text(cell).includes('复制'));
assert.strictEqual(cell.attrs.tabindex, '0');
cell.listeners.pointerenter[0]();
const popover = document.body.appended[0];
assert(popover && !popover.hidden);
assert(text(popover).includes('compile_root'));
assert(text(popover).includes(summary));
const button = find(popover, node => node.tag === 'button')[0];
assert.strictEqual(text(button), '复制');
(async () => {
  await button.attrs.onclick({stopPropagation() {}});
  assert.strictEqual(copied, summary);
  assert.strictEqual(button.textContent, '已复制');
  assert.strictEqual(timers[0][1], 1200);
  timers[0][0]();
  assert.strictEqual(button.textContent, '复制');
  const codeOnly = agentRootCauseCell({result: 'fail'}, {cause_code: 'runtime_timeout'});
  codeOnly.listeners.focus[0]();
  const codeButton = find(popover, node => node.tag === 'button')[0];
  await codeButton.attrs.onclick({stopPropagation() {}});
  assert.strictEqual(copied, 'runtime_timeout');
})().catch(error => { console.error(error); process.exit(1); });
'''
    subprocess.run([node, "-e", harness + helpers + assertions],
                   check=True, capture_output=True, text=True)
