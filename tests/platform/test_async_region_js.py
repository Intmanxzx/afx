from pathlib import Path
import shutil
import subprocess
import pytest


def test_region_ignores_superseded_requests_and_retries_locally():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/async-region.js').read_text()
    source = source[source.index('export function loadRegion'):].replace('export ', '')
    script = '''
const assert=require('node:assert/strict');
const el=(tag,attrs,...children)=>({tag,attrs,children}), errorBox=e=>e.message;
const target={isConnected:true,setAttribute(){},removeAttribute(){},replaceChildren(...items){this.items=items;}};
let pending=[], rendered=[];
const read=()=>new Promise((resolve,reject)=>pending.push({resolve,reject}));
''' + source + '''
(async()=>{
 const retry=loadRegion(target,read,value=>rendered.push(value));
 const second=retry();
 pending[1].resolve('new');await second;
 pending[0].resolve('old');await Promise.resolve();
 assert.deepEqual(rendered,['new']);
 const failure=retry();pending[2].reject(new Error('offline'));await failure;
 assert.equal(target.items[0],'offline');
 const recovery=target.items[1].attrs.onclick();pending[3].resolve('recovered');await recovery;
 assert.deepEqual(rendered,['new','recovered']);
 const stale=retry();target.isConnected=false;pending[4].resolve('detached');await stale;
 assert.deepEqual(rendered,['new','recovered']);
})().catch(e=>{console.error(e);process.exit(1)});
'''
    subprocess.run([node,'-e',script],check=True,capture_output=True,text=True)
