from pathlib import Path
import shutil
import subprocess

import pytest


def test_environment_selection_shows_agent_status():
    testdev = Path("autofusex/server/static/page-testdev.js").read_text()
    runs = Path("autofusex/server/static/page-runs.js").read_text()
    assert "agentStatusChip(c)" in testdev
    assert testdev.count("agentStatusChip(c)") == 1
    assert '"AFX版本", "Agent 状态", "状态"' in runs
    assert runs.count("agentStatusChip(c)") == 2
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    core = Path("autofusex/server/static/core.js").read_text()
    helper = core[core.index("export function agentStatusChip("):core.index("export function clientUnavailableReason(")]
    script = r'''
const assert = require('assert').strict;
const el = (tag, attrs, ...children) => ({tag, attrs: attrs || {}, children});
const time = value => String(value);
''' + helper.replace("export ", "") + r'''
const now = Date.now();
const base = {last_heartbeat_at: now,
  agent_capability: {agent: {provider: 'cannbot', installed: true, ready: true, version: '1'},
    model: {name: 'model-a', available: true}, skills: [{name: 'skill-a', version: '1.0.1'}]}};
const ready = agentStatusChip(base);
assert.equal(ready.children[0], 'Agent：可用 · Skill 1');
assert(ready.attrs['data-tooltip'].includes('cannbot'));
assert(ready.attrs['data-tooltip'].includes('skill-a@1.0.1'));
assert.equal(agentStatusChip({...base, last_heartbeat_at: 1}).children[0], 'Agent：离线 · 禁止执行任务 · Skill 1');
assert.equal(agentStatusChip({last_heartbeat_at: now}).children[0], 'Agent：未上报');
const missing = agentStatusChip({...base, agent_capability: {...base.agent_capability, agent: {installed: false}}});
assert.equal(missing.children[0], 'Agent：未安装 · 禁止执行任务 · Skill 1');
const unavailable = agentStatusChip({...base, agent_capability: {
  ...base.agent_capability, model: {name: 'model-a', available: false}}});
assert.equal(unavailable.children[0], '模型：不可用 · 禁止执行任务 · Skill 1');
const timed = {...base, agent_capability: {...base.agent_capability,
  model: {name: 'model-a', available: true, checked_at: now - 1000, probe_interval_seconds: 300}}};
assert.equal(agentStatusChip(timed).children[0], 'Agent：可用 · Skill 1');
const stale = {...timed, agent_capability: {...timed.agent_capability,
  model: {...timed.agent_capability.model, checked_at: 1}}};
assert.equal(agentStatusChip(stale).children[0], 'Agent：探测过期 · 禁止执行任务 · Skill 1');
'''
    result = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    assert result.returncode == 0
