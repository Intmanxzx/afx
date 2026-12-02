"use strict";
import { el, api, time } from './core.js';
import { go } from './router.js';
import { operatorSummary, paginatedList } from './widgets.js';
import { ISSUE_CATEGORIES, filterPanel, filterActions } from './result-filter.js';
import { retestDrawer } from './page-discovery.js';
import { showActionBar, hideActionBar } from './ui.js';
import { me } from './auth.js';
import { selectionStore, selectionControls } from './list-selection.js';
const librarySelection = selectionStore();
const categoryLabels = Object.fromEntries(ISSUE_CATEGORIES.map(v=>[v.toLowerCase(),v]));
export function baizeLibrary(params) {
  const summary = el('p', {role:'status'}), rows = el('tbody');
  const signature = JSON.stringify([me?.user_id, [...params].filter(([key])=>key!=='page').sort()]);
  const selected=librarySelection.forFilter(signature);
  const change = patch => go('models', {...Object.fromEntries(params), page:null, ...patch});
  const table = el('table', {class:'grid'}, el('thead', {}, el('tr', {},
    el('th', {}, '选择'), ...['用例名称','用例特征','上传者','上传时间','详情'].map(t => el('th', {}, t)))), rows);
  const list = paginatedList(el('div', {class:'table-wrap'}, table), page => change({page}), '用例');
  const { aside: filters, body } = filterPanel();
  function field(title,key,entries) {
    const selected = new Set((params.get(key)||'').split(',').filter(Boolean));
    const choose = values => change({[key]:values.join(',')||'none'});
    return el('section', {class:'visual-filter-field'},
      el('div', {class:'filter-field-heading'}, el('h3', {}, title),
        filterActions(title, () => choose(entries.map(([value])=>value)),
          () => choose([]), () => change({[key]:null}))),
      el('div', {class:'legend-group-items'}, ...entries.map(([value,label]) => el('button', {
        class:'legend-toggle', 'aria-pressed':String(!selected.size || selected.has(value)),
        onclick:()=>{ const next=new Set(selected.size ? selected : entries.map(([v])=>v)); next.delete('none'); next.has(value)?next.delete(value):next.add(value);choose([...next]); }
      }, label))));
  }
  let items=[];

  function updateSelection() {
    for(const checkbox of rows.querySelectorAll('input[data-case]'))checkbox.checked=selected.has(checkbox.dataset.case);
    if(selected.size || selection.busy)panel.dataset.custom='1';else delete panel.dataset.custom;
    if(selected.size) {
      panel.dataset.custom='1';
      showActionBar(el('span',{},'已选 '+selected.size+' 个用例'),
        el('button',{onclick:()=>retestDrawer([...selected],[])},'复测 / 全量回归'),
        el('button',{onclick:()=>selection.clear()},'取消选择'));
    } else {hideActionBar();}
  }
  const panel=el('section',{class:'panel'});
  const selection=selectionControls({selected,panel,pageKeys:()=>items.map(item=>'B:'+item.import_key),
    allKeys:async()=>{
      const query=new URLSearchParams();
      for(const key of ['q','user','op','category','dtype'])if(params.has(key))query.set(key,params.get(key));
      return (await api('/api/baize/selection?'+query)).case_keys;
    },onchange:updateSelection});
  let loadVersion = 0;
  async function load() {
    const ticket = ++loadVersion;
    summary.hidden=false;
    summary.textContent='正在加载…';
    try {
      const query=new URLSearchParams({limit:'50'});
      for(const key of ['q','user','op','category','dtype','page']) if(params.has(key))query.set(key,params.get(key));
      const result=await api('/api/baize/imports?'+query);
      if (ticket !== loadVersion || !panel.isConnected) return;
      const reset = () => change({state:null,user:null,op:null,category:null,dtype:null});
      const selectAll = () => change(Object.fromEntries(['user','category','dtype'].map(key=>[key,result.facets[key].join(',')||'none'])));
      rows.replaceChildren();body.replaceChildren(filterActions('全部', selectAll,
        () => change({user:'none',category:'none',dtype:'none'}), reset, true),
        ...[['user','上传者'],['category','算子类型'],['dtype','数据类型']].map(([key,title])=>field(title,key,result.facets[key].map(v=>[v,key==='category'?(categoryLabels[v]||v):v]))));
      items=result.items;
      for(const item of result.items) {
        const features=item.features||{};
        const detail=el('details',{},el('summary',{},'查看详情'),el('p',{},item.path),
          el('p',{},'SHA-256：'+item.source_sha256));
        if(item.reason)detail.append(el('p',{},item.reason));
        if(item.environment)detail.append(el('pre',{class:'log'},JSON.stringify(item.environment,null,2)));
        rows.append(el('tr',{},el('td',{},el('input',{type:'checkbox','data-case':'B:'+item.import_key,'aria-label':'选择 '+item.name,checked:selected.has('B:'+item.import_key),onchange:event=>{event.target.checked?selected.add('B:'+item.import_key):selected.delete('B:'+item.import_key);updateSelection();}})),el('td',{},el('strong',{},item.name),el('div',{class:'muted small'},item.path)),
          el('td',{},operatorSummary(features.op_display, features.ops),
            el('div',{class:'muted small'},(features.dtypes||[]).join(' · ')),
            el('div',{class:'mono small'},(features.shapes||[]).join(' / '))),
          el('td',{},(item.contributors||[]).join('、')||'未知'),
          el('td',{},time(item.uploaded_at)),el('td',{},detail)));
      }
      summary.textContent='';
      summary.hidden=true;
      if(!result.total)rows.append(el('tr',{},el('td',{colSpan:6,class:'empty'},'暂无匹配用例')));
      list.update(result.page,result.total_pages,result.total);
      updateSelection();
    } catch(error) {
      if (ticket !== loadVersion || !panel.isConnected || error.name === "AbortError") return;
      summary.hidden=false;
      summary.replaceChildren(error.message, el("button", {onclick:load}, "重试"));
    }
  }
  panel.append(el('h2',{},'Baize 用例库'),filters,selection.toolbar,selection.status,summary,list.element);
  return {panel,refresh:load};
}
