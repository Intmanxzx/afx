from pathlib import Path
import shutil
import subprocess
import pytest


def test_drawer_internal_replacement_does_not_count_as_outside_click():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/ui.js').read_text()
    section = source[source.index('let drawerOutsideHandler'):source.index('export function showActionBar')].replace('export ', '')
    script = '''
const assert=require('node:assert/strict');
let hidden=true, handler, dialog=null;
const d={replaceChildren(){},scrollTop:0,contains(){return false;},classList:{remove(){hidden=false;},add(){hidden=true;}}};
const $=()=>d, el=()=>({}), setTimeout=fn=>fn();
const document={addEventListener(_,fn){handler=fn;},removeEventListener(){},querySelector(){return dialog;}};
''' + section + '''
openDrawer();
handler({target:{},composedPath:()=>[{},d,document]});
assert.equal(hidden,false);
dialog={close(){dialog=null;}};
handler({target:{},composedPath:()=>[{},document]});
assert.equal(hidden,false);
closeDrawer();
assert.equal(dialog,null);
openDrawer();
handler({target:{},composedPath:()=>[{},document]});
assert.equal(hidden,true);
'''
    subprocess.run([node,'-e',script],check=True,capture_output=True,text=True)
