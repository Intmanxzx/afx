"""History paging handles double clicks, transient errors and navigation."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_history_paging_serializes_clicks_and_retries_same_cursor():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-case.js').read_text()
    start = source.index('    const loadMore = el(')
    end = source.index('    more.replaceChildren(cursor ? loadMore', start)
    script = r"""
const assert=require('node:assert/strict');
let pending=[],calls=[],executions=[],cursor='page1',draws=0;
const root={isConnected:true}, key='case';
const more={replaceChildren(...items){this.items=items;}};
const el=(tag,attrs,text)=>({attrs,textContent:text,disabled:false});
const errorBox=e=>e.message;
const drawHistory=()=>draws++;
const api=path=>{calls.push(path);return new Promise((resolve,reject)=>pending.push({resolve,reject}));};
""" + source[start:end] + r"""
(async()=>{
const first=loadMore.attrs.onclick();
await loadMore.attrs.onclick();
assert.equal(calls.length,1);
pending[0].reject(new Error('offline'));await first;
assert.equal(loadMore.disabled,false);
assert.equal(more.items[0],'offline');
const retry=loadMore.attrs.onclick();
assert.equal(calls[0],calls[1]);
pending[1].resolve({executions:[{exec_uuid:'one'}],next_cursor:'page2'});await retry;
assert.equal(executions.length,1);assert.equal(draws,1);
const stale=loadMore.attrs.onclick();root.isConnected=false;
pending[2].resolve({executions:[{exec_uuid:'two'}],next_cursor:null});await stale;
assert.equal(executions.length,1);assert.equal(cursor,'page2');assert.equal(draws,1);
})().catch(e=>{console.error(e);process.exit(1)});
"""
    subprocess.run([node, '-e', script], check=True, capture_output=True, text=True)
