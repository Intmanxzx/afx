from pathlib import Path
import shutil
import subprocess

import pytest


def test_case_sections_load_on_demand_page_and_ignore_detached_results():
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = Path('autofusex/server/static/page-repair.js').read_text()
    function = source[source.index('function lazyCaseSection('):source.index('function adminStatusEditor(')]
    script = r"""
const assert = require('node:assert/strict');
class E {
  constructor(tag, attrs, children) { this.tag=tag;this.attrs=attrs || {};this.children=children;this.open=!!this.attrs.open;this.isConnected=true;this.handlers={}; }
  replaceChildren(...children) { this.children=children; }
  addEventListener(name, fn) { this.handlers[name]=fn; }
}
const el=(tag,attrs,...children)=>new E(tag,attrs,children);
const errorBox=e=>el('error',{},e.message);
const qs=obj=>'?'+new URLSearchParams(Object.entries(obj).filter(([,v])=>v!==undefined&&v!==null)).toString();
const caseList=(cases,mode)=>el('table',{},mode,cases);
let pagers=[];
const paginatedList=(content,onchange,subject)=>{const pager={content,onchange,subject,state:null,element:el('pager')};pagers.push(pager);return {element:pager.element,update:(page,pages,total)=>{pager.state={page,pages,total};}};};
let calls=[], reject=false, finish;
const api=async path=>{calls.push(path);if(reject)throw Error('failed');return await new Promise(resolve=>{finish=resolve;});};
"""+ function + r"""
(async()=>{
  const section=lazyCaseSection('HF1','history','历史');
  assert.equal(calls.length,0);
  section.open=true;
  const pending=section.handlers.toggle();
  assert.equal(calls.length,1);
  assert.equal(calls[0], '/api/issues/HF1/cases?scope=history&page=1&limit=20');
  await section.handlers.toggle();
  assert.equal(calls.length,1);
  finish({cases:[{case_key:'one'}],page:1,total_pages:3,total:41});await pending;
  assert.equal(section.children[1].tag,'pager');
  assert.equal(pagers[0].content.children[0].tag,'div');
  assert.equal(pagers[0].state.page,1);
  await section.handlers.toggle();assert.equal(calls.length,1);

  const nextPending=pagers[0].onchange(2);
  assert.equal(calls[1], '/api/issues/HF1/cases?scope=history&page=2&limit=20');
  finish({cases:[{case_key:'two'}],page:2,total_pages:3,total:41});await nextPending;
  assert.equal(pagers[0].state.page,2);

  reject=true;
  const retry=lazyCaseSection('HF1','regression','回归');retry.open=true;
  await retry.handlers.toggle();
  const retryContent=pagers[1].content;
  assert.equal(retryContent.children[1].tag,'button');
  reject=false;
  const retried=retryContent.children[1].attrs.onclick();finish({cases:[],page:1,total_pages:0,total:0});await retried;
  assert.equal(retryContent.children[0].tag,'div');

  const detached=lazyCaseSection('HF1','current','当前',true);detached.open=true;
  await new Promise(resolve=>setTimeout(resolve,0));
  detached.isConnected=false;finish({cases:[],page:1,total_pages:0,total:0});await new Promise(resolve=>setTimeout(resolve,0));
  assert.equal(pagers[2].state,null);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
