"""A login attempt uses the submitted token and preserves the server's rejection reason."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_account_switch_uses_submitted_token_and_preserves_auth_error():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    core = Path('autofusex/server/static/core.js')
    script = r"""
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

globalThis.localStorage = new Map();
localStorage.getItem = key => localStorage.get(key) ?? null;
localStorage.setItem = (key, value) => localStorage.set(key, value);
const source = readFileSync(process.argv[1]);
const { api, setToken, token } = await import('data:text/javascript;base64,' + source.toString('base64'));
const submissions = [];
globalThis.fetch = async (path, { headers }) => {
  assert.equal(path, '/api/me');
  assert.equal(headers['X-AFX-Capabilities'], undefined);
  submissions.push(headers.Authorization);
  const valid = headers.Authorization === 'Bearer afx_account_b';
  const response = valid ? { ok: true, data: { user_id: 'account_b' } }
                         : { ok: false, error: { code: 'unauthorized', message: 'token expired' } };
  return { ok: valid, status: valid ? 200 : 401, json: async () => response };
};

setToken('afx_account_a');
setToken(null);
await assert.rejects(api('/api/me', { credential: 'afx_expired', handleUnauthorized: false }), {
  status: 401, code: 'unauthorized', message: 'token expired',
});
assert.equal(token(), null);
const identity = await api('/api/me', { credential: 'afx_account_b', handleUnauthorized: false });
assert.equal(identity.user_id, 'account_b');
assert.deepEqual(submissions, ['Bearer afx_expired', 'Bearer afx_account_b']);
"""
    subprocess.run([node, '--input-type=module', '-e', script, str(core)], check=True)
