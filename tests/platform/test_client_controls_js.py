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
const client = {client_id:1, online:true, mine:true, afx_version:'1', workload_states:{execution:{state:'running'}, retest:{state:'running'}}};
let bs = buttons(clientControls(client, '2'));
assert.deepEqual(bs.map(x => x.children[0]), ['停止用例执行','停止问题回归','升级']);
assert.deepEqual(controlColumns(clientControls(client, '2')).map(c => c.children.map(b => b.children[0])), [['停止用例执行','停止问题回归'],['升级']]);
await bs[0].attrs.onclick({currentTarget:{}});
assert.equal(calls[0].workload, 'execution'); assert.equal(calls[0].state, 'stopped');
client.workload_controls = {execution:{state:'stopped'}};
bs = buttons(clientControls(client, '2'));
assert.deepEqual(bs.map(x => x.children[0]), ['启动用例执行','停止问题回归','升级']);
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
