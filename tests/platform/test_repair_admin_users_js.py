"""Exercise the repair module's imports and asynchronous rerun user picker."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_admin_rerun_users_use_owner_or_live_session():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-repair.js').read_text()
    script = r'''
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
class E {
  constructor(tag, attrs = {}, children = []) {
    this.tag = tag; Object.assign(this, attrs); this.children = children.flat(Infinity);
  }
  replaceChildren(...children) { this.children = children; }
}
const users = [
  {user_id:'admin', role:'admin', status:'active'},
  {user_id:'owner', role:'developer', status:'active'},
  {user_id:'inactive', role:'developer', status:'disabled'},
  {user_id:'viewer', role:'viewer', status:'active'},
];
const bindings = {
  el:(tag, attrs, ...children) => new E(tag, attrs, children),
  api:async path => { assert.equal(path, '/api/admin/users'); return {users}; },
  STATUS_LABEL:{open:'未领取', claimed:'已领取', verifying:'验证'},
  errorBox:error => { throw error; },
  select:() => new E('select'), PAGES:{}, isAdmin:() => true, me:null,
};
const source = fs.readFileSync(0, 'utf8');
const module = new vm.SourceTextModule(source + '\nexport { adminStatusEditor };');
let auth;
(async () => {
  await module.link((specifier, referencingModule) => {
    const names = [...source.matchAll(/import\s*\{([^}]+)\}\s*from\s*"([^"]+)"/g)]
      .filter(match => match[2] === specifier)
      .flatMap(match => match[1].split(',').map(name => name.trim()));
    const dependency = new vm.SyntheticModule(names, function() {
      for (const name of names) this.setExport(name, bindings[name]);
    });
    if (specifier === './auth.js') auth = dependency;
    return dependency;
  });
  await module.evaluate();
  for (const [owner, session, expected] of [
    [null, {user_id:'admin'}, 'admin'],
    ['owner', {user_id:'admin'}, 'owner'],
    [null, null, null],
  ]) {
    auth.setExport('me', session);
    const panel = module.namespace.adminStatusEditor({status:'open', owner_user:owner});
    await new Promise(resolve => setImmediate(resolve));
    const labels = panel.children[2].children.slice(1);
    const inputs = labels.map(label => label.children[0]);
    assert.deepEqual(inputs.map(input => input.value), ['admin','owner']);
    assert.deepEqual(inputs.filter(input => input.checked).map(input => input.value),
      expected ? [expected] : []);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
    result = subprocess.run(
        [node, '--experimental-vm-modules', '-e', script],
        input=source, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
