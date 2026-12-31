from pathlib import Path
import shutil
import subprocess
import pytest


def test_three_controls_and_independent_toggle():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-ops.js').read_text()
    source = source[source.index('function clientControls('):source.index('// One bar per hour')]
    script = r'''
const assert = require('assert').strict;
const el = (tag, attrs, ...children) => ({tag, attrs, children: children.flat().filter(x => x != null), append(...items) { this.children.push(...items); }});
const me = {}; let admin = true; const isAdmin = () => admin; const time = () => '';
let calls = []; const api = async (path, body) => calls.push(body.body);
const rkey = () => 'key'; const render = () => {};
const buttons = root => root.children.flatMap(x => typeof x === 'object' ? (x.tag === 'button' ? [x] : buttons(x)) : []);
// The two columns keep fuzz/retest on top of each other and upgrade/delete beside them.
const columns = root => root.children.filter(x => x.tag === 'div' && x.children.every(y => y.tag === 'button'));
const controlColumns = root => root.children.filter(x => x.tag === 'div').flatMap(columns);
const texts = root => root.children.flatMap(x => typeof x === 'object' ? texts(x) : [x]);
''' + source + r'''
(async () => {
const client = {client_id:1, online:true, mine:true, npu_arch:'Ascend910B3', afx_version:'1', workload_states:{execution:{state:'running'}, retest:{state:'running'}}};
let bs = buttons(clientControls(client, '2'));
assert.deepEqual(bs.map(x => x.children[0]), ['停止用例执行','停止问题回归','升级','删除']);
assert.deepEqual(controlColumns(clientControls(client, '2')).map(c => c.children.map(b => b.children[0])), [['停止用例执行','停止问题回归'],['升级','删除']]);
assert.equal(bs.find(x => x.children[0] === '删除').attrs.disabled, true);
client.npu_arch = 'unknown';
assert.equal(buttons(clientControls(client, '2')).find(x => x.children[0] === '删除').attrs.disabled, false);
client.npu_arch = 'Ascend910B3';
await bs[0].attrs.onclick({currentTarget:{}});
assert.equal(calls[0].workload, 'execution'); assert.equal(calls[0].state, 'stopped');
client.workload_controls = {execution:{state:'stopped'}};
bs = buttons(clientControls(client, '2'));
assert.deepEqual(bs.map(x => x.children[0]), ['启动用例执行','停止问题回归','升级','删除']);
client.daemon_state = 'stopped'; client.daemon_state_at = Date.now();
client.workload_states.execution.state = 'stopped';
const labels = texts(clientControls(client, '2'));
assert(!labels.some(x => String(x).includes('Fuzz：'))); assert(labels.includes('用例执行：已停止')); assert(labels.includes('问题回归：已开启'));
assert(!labels.some(x => String(x).includes('复测：'))); assert(!labels.some(x => String(x).includes('上次状态')));
client.online = false;
assert.deepEqual(buttons(clientControls(client, '2')).map(x => x.children[0]), ['启动用例执行','停止问题回归','升级','删除']);
assert.deepEqual(controlColumns(clientControls(client, '2')).map(c => c.children.map(b => b.children[0])), [['启动用例执行','停止问题回归'],['升级','删除']]);
admin = false;
assert(!buttons(clientControls(client, '2')).some(x => x.children[0] === '删除'));
})();
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_agent_capability_has_dedicated_column_between_afx_and_backends():
    source = Path('autofusex/server/static/page-ops.js').read_text()
    assert '"afx", "Agent 状态", "后端版本"' in source
    assert source.index('c.afx_version') < source.index('agentCapabilityChip(c)') < source.index('el("td", { class: "small backend-versions"')
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    helper = source[source.index('function agentCapabilityChip('):source.index('function clientControls(')]
    script = r'''
const assert = require('assert').strict;
const el = (tag, attrs, ...children) => ({tag, attrs, children});
const time = value => String(value);
''' + helper + r'''
const base = {online:true, agent_capability:{agent:{provider:'cannbot',installed:true,ready:true,version:'1'},
  model:{name:'model-a',available:true},skills:[{name:'skill-a',version:'1'},{name:'skill-b',version:'1'}]}};
const ready = agentCapabilityChip(base);
assert.equal(ready.children[0], 'Agent：可用 · Skill 2');
assert(ready.attrs['data-tooltip'].includes('model-a'));
assert(ready.attrs['data-tooltip'].includes('skill-a@1'));
assert.equal(agentCapabilityChip({...base, online:false}).children[0], 'Agent：离线 · 禁止执行任务 · Skill 2');
assert.equal(agentCapabilityChip({online:true}).children[0], 'Agent：未上报');
const missing = agentCapabilityChip({...base, agent_capability:{...base.agent_capability, agent:{installed:false}}});
assert.equal(missing.children[0], 'Agent：未安装 · 禁止执行任务 · Skill 2');
const unavailable = agentCapabilityChip({...base, agent_capability:{...base.agent_capability, model:{available:false}}});
assert.equal(unavailable.children[0], '模型：不可用 · 禁止执行任务 · Skill 2');
const timed = {...base, agent_capability:{...base.agent_capability, model:{...base.agent_capability.model,
  checked_at: Date.now() - 1000, probe_interval_seconds: 300}}};
const fresh = agentCapabilityChip(timed);
assert.equal(fresh.children[0], 'Agent：可用 · Skill 2');
assert(fresh.attrs['data-tooltip'].includes('上次探测：'));
assert(fresh.attrs['data-tooltip'].includes('探测周期：300 秒'));
const stale = agentCapabilityChip({...timed, agent_capability:{...timed.agent_capability,
  model:{...timed.agent_capability.model, checked_at: 1}}});
assert.equal(stale.children[0], 'Agent：探测过期 · 禁止执行任务 · Skill 2');
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
