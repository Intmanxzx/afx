"""A response lost after commit must not create a second issue/report on retry."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_mutations_reuse_key_until_success_or_payload_changes():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/issue-actions.js').read_text()
    helper = source[source.index('export function retryableMutation'):source.index('export function reportPanel')]
    script = '''
const assert = require('node:assert/strict');
let number = 0, fail = true;
const rkey = () => String(++number), requests = [];
const api = async (path, options) => {
  requests.push(options.body);
  if (fail) throw new Error('response lost');
  return {ok:true};
};
''' + helper.replace('export ', '') + '''
(async () => {
 const mutate = retryableMutation();
 await assert.rejects(mutate('/assign','POST',{title:'one'}));
 await assert.rejects(mutate('/assign','POST',{title:'one'}));
 assert.equal(requests[0].request_key, requests[1].request_key);
 await assert.rejects(mutate('/assign','POST',{title:'two'}));
 assert.notEqual(requests[1].request_key, requests[2].request_key);
 fail = false;
 await mutate('/assign','POST',{title:'two'});
 assert.equal(requests[2].request_key, requests[3].request_key);
 await mutate('/assign','POST',{title:'two'});
 assert.notEqual(requests[3].request_key, requests[4].request_key);
})().catch(error => {console.error(error); process.exit(1);});
'''
    subprocess.run([node, '-e', script], check=True, capture_output=True, text=True)
