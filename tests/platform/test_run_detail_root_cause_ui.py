from pathlib import Path
import shutil
import subprocess

import pytest


def test_run_detail_agent_root_cause_copy():
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path("autofusex/server/static/page-runs.js").read_text()
    for text in ("Agent 分析根因", "/api/agent-analysis/runs/${runId}", "M:testdev:${task.case_id}",
                 'colspan: "10"'):
        assert text in source
    helpers = source[source.index("function failureReasonCell("):source.index("function failureBreakdown(")]
    harness = r'''
const assert = require('assert');
const el = (tag, attrs, ...children) => {
  const node = {tag, attrs: attrs || {}, children: children.flat(Infinity), listeners: {},
    append(...items) { this.children.push(...items.flat(Infinity)); }};
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key.startsWith('on')) node.listeners[key.slice(2)] = value;
  }
  return node;
};
const text = value => value && typeof value === 'object'
  ? (value.textContent !== undefined ? value.textContent : value.children.map(text).join(' '))
  : String(value ?? '');
let copied = null;
const navigator = {clipboard: {writeText: async value => { copied = value; }}};
const document = {};
const timers = [];
const setTimeout = (fn, ms) => timers.push([fn, ms]);
'''
    assertions = r'''
assert.strictEqual(agentRootCauseCell({result: 'pass'}, {cause_code: 'x', summary: 'y'}), '—');
assert.strictEqual(agentRootCauseCell({result: 'fail'}, null), '—');
const cell = agentRootCauseCell({result: 'fail'},
  {cause_code: 'compile_root', summary: '错误片段、错误机制和触发条件'});
assert.strictEqual(text(cell), 'compile_root 复制 错误片段、错误机制和触发条件');
const button = cell.children[0].children[1];
assert.strictEqual(button.attrs['aria-label'], '复制 Agent 分析根因');
(async () => {
  await button.listeners.click();
  assert.strictEqual(copied, '错误片段、错误机制和触发条件');
  assert.strictEqual(button.textContent, '已复制');
  assert.strictEqual(timers[0][1], 1200);
  timers[0][0]();
  assert.strictEqual(button.textContent, '复制');
  const codeOnly = agentRootCauseCell({result: 'fail'}, {cause_code: 'runtime_timeout'});
  await codeOnly.children[0].children[1].listeners.click();
  assert.strictEqual(copied, 'runtime_timeout');
})().catch(error => { console.error(error); process.exit(1); });
'''
    subprocess.run([node, "-e", harness + helpers + assertions],
                   check=True, capture_output=True, text=True)
