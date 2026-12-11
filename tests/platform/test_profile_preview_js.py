from pathlib import Path
import shutil
import subprocess

import pytest


def test_profile_preview_does_not_change_production_selection():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-ops.js').read_text()
    source = source[source.index('async function taskConfigurationPanel('):source.index('async function classificationJobsPanel(')]
    script = r'''
const assert = require('assert').strict;
const el = (tag, attrs, ...children) => ({tag, attrs, children:children.flat(), dataset:{},
  append(...items) { this.children.push(...items); },
  replaceChildren(...items) { this.children = items; },
  addEventListener(name, listener) { this[name] = listener; }});
const profiles = [
  {profile_code:'000', profile_id:'legacy', production_enabled:true},
  {profile_code:'001', profile_id:'ab-common', production_enabled:false, configuration:{category_weights:{'MatMul(1)':18}}, category_sampling:{total_weight:36,categories:[{category:'MatMul',weight:18,probability:.5,display_name_count:1,target_count:2,operators:[{display_name:'mm',targets:['aten.mm.default','aten.mm.dtype']}]}]}},
  {profile_code:'002', profile_id:'future', production_enabled:true},
];
let admin = true, selectedCode = '000';
const isAdmin = () => admin;
const writes = [];
const api = async (path, request) => {
  if (request) writes.push(request.body.profile_code);
  if (path.endsWith('/profiles')) return {profiles};
  return {profile_code:selectedCode};
};
const nodes = root => [root, ...(root.children || []).flatMap(nodes)];
const find = (root, tag) => nodes(root).find(x => x?.tag === tag);
''' + source + r'''
(async () => {
  const panel = await taskConfigurationPanel();
  const select = find(panel, 'select'), save = find(panel, 'button'), active = find(panel, 'strong');
  assert.equal(panel.children[1].attrs.class, 'config-actions config-actions-top');
  assert.equal(panel.children[1].children[0], save);
  assert.equal(active.textContent, '000');
  assert.equal(save.disabled, true);
  assert(!select.children[1].attrs.disabled);
  select.value = '001'; select.change();
  assert(nodes(panel).includes('50%'));
const detail = find(panel, 'details'); detail.open = true; detail.toggle();
assert(nodes(panel).includes('25%'));
assert(nodes(panel).includes('aten.mm.default'));
assert(nodes(panel).some(x => typeof x === 'string' && x.includes('MatMul(1)')));
  assert.equal(active.textContent, '000');
  assert.equal(save.disabled, true);
  await save.attrs.onclick();
  assert.deepEqual(writes, []);
  select.value = '002'; select.change();
  assert.equal(save.disabled, false);
  await save.attrs.onclick();
  assert.deepEqual(writes, ['002']);
  assert.equal(active.textContent, '002');
  admin = false;
  const reader = await taskConfigurationPanel();
  const preview = find(reader, 'select');
  assert(!preview.disabled);
  preview.value = '001'; preview.change();
  assert(nodes(reader).includes('50%'));
  assert.equal(find(reader, 'button'), undefined);
  selectedCode = '002';
  const nonLegacy = await taskConfigurationPanel();
  assert.equal(find(nonLegacy, 'select').value, '002');
  assert.equal(find(nonLegacy, 'strong').textContent, '002');
  for (selectedCode of [undefined, 'ZZZ']) {
    const invalid = await taskConfigurationPanel();
    assert.equal(find(invalid, 'select'), undefined);
    assert(nodes(invalid).some(x => x?.textContent === '服务端未返回有效的当前 Fuzz Profile'));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
