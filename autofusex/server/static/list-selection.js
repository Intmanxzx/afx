"use strict";
import { el, errorBox } from './core.js';

// Each page owns one store; identity includes user and filters, never pagination.
export function selectionStore() {
  let identity, keys;
  return { forFilter(next) {
    if (identity !== next) { identity = next; keys = new Set(); }
    return keys;
  }};
}

export function selectionControls({selected, panel, pageKeys, allKeys, allSelection, onchange}) {
  let generation = 0, busy = false;
  const status = el('div', {role:'status'});
  const notify = () => onchange();
  const invalidate = () => { generation++; busy=false; all.disabled=false; all.textContent='选择全部'; };
  const clear = () => { invalidate(); status.replaceChildren(); selected.clear(); delete selected.plan; notify(); };
  const all = el('button', {type:'button', title:'选择当前筛选命中的全部用例（包括其他页）', onclick:async()=>{
    const current=++generation;
    busy=true;all.disabled=true;all.textContent='选择中…';status.replaceChildren();notify();
    try {
      const keys=allSelection ? await allSelection() : await allKeys();
      if(!panel.isConnected || current!==generation)return;
      selected.clear();
      if (Array.isArray(keys)) keys.forEach(key=>selected.add(key));
      else { selected.plan = keys; }
    } catch(error) {
      if(panel.isConnected && current===generation)status.replaceChildren(errorBox(error));
    } finally {
      if(current===generation) {invalidate();if(panel.isConnected)notify();}
    }
  }}, '选择全部');
  const toolbar=el('div',{class:'toolbar'},all,
    el('button',{type:'button',onclick:()=>{invalidate();pageKeys().forEach(key=>selected.plan ? selected.delete(key) : selected.add(key));notify();}},'选择当前页'),
    el('button',{type:'button',onclick:clear},'清空选择'));
  return {toolbar,status,clear,get busy(){return busy;}, get plan(){return selected.plan?.plan_id;}, get count(){return selected.plan ? selected.plan.count - selected.size : selected.size;}};
}
