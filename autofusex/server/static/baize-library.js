"use strict";
import { el, api, time } from './core.js';
import { go } from './router.js';
import { operatorSummary, pagination as pageNavigation } from './widgets.js';
import { ISSUE_CATEGORIES, filterPanel, filterActions } from './result-filter.js';
const categoryLabels = Object.fromEntries(ISSUE_CATEGORIES.map(v=>[v.toLowerCase(),v]));
export function baizeLibrary(params) {
  const summary = el('p', {role:'status'}), rows = el('tbody'), pagination = el('div', {class:'toolbar'});
  const change = patch => go('models', {...Object.fromEntries(params), page:null, ...patch});
  const table = el('table', {class:'grid'}, el('thead', {}, el('tr', {},
    ...['用例名称','用例特征','上传者','上传时间','详情'].map(t => el('th', {}, t)))), rows);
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
  async function load() {
    summary.textContent='正在加载…';
    try {
      const query=new URLSearchParams({limit:'50'});
      for(const key of ['q','user','op','category','dtype','page']) if(params.has(key))query.set(key,params.get(key));
      const result=await api('/api/baize/imports?'+query);
      const reset = () => change({state:null,user:null,op:null,category:null,dtype:null});
      const selectAll = () => change(Object.fromEntries(['user','category','dtype'].map(key=>[key,result.facets[key].join(',')||'none'])));
      rows.replaceChildren();body.replaceChildren(filterActions('全部', selectAll,
        () => change({user:'none',category:'none',dtype:'none'}), reset, true),
        ...[['user','上传者'],['category','算子类型'],['dtype','数据类型']].map(([key,title])=>field(title,key,result.facets[key].map(v=>[v,key==='category'?(categoryLabels[v]||v):v]))));
      for(const item of result.items) {
        const features=item.features||{};
        const detail=el('details',{},el('summary',{},'查看详情'),el('p',{},item.path),
          el('p',{},'SHA-256：'+item.source_sha256));
        if(item.reason)detail.append(el('p',{},item.reason));
        if(item.environment)detail.append(el('pre',{class:'log'},JSON.stringify(item.environment,null,2)));
        rows.append(el('tr',{},el('td',{},el('strong',{},item.name),el('div',{class:'muted small'},item.path)),
          el('td',{},operatorSummary(features.op_display, features.ops),
            el('div',{class:'muted small'},(features.dtypes||[]).join(' · ')),
            el('div',{class:'mono small'},(features.shapes||[]).join(' / '))),
          el('td',{},(item.contributors||[]).join('、')||'未知'),
          el('td',{},time(item.uploaded_at)),el('td',{},detail)));
      }
      summary.textContent='共 '+result.total+' 个用例';
      if(!result.total)rows.append(el('tr',{},el('td',{colSpan:5,class:'empty'},'暂无匹配用例')));
      const page=result.page, pages=Math.max(1,result.total_pages);
      pagination.replaceChildren(pageNavigation(page,pages,result.total,n=>change({page:n}),'用例'));
    } catch(error) {summary.textContent=error.message;}
  }
  const panel=el('section',{class:'panel'},el('h2',{},'Baize 用例库'),filters,summary,table,pagination);
  return {panel,refresh:load};
}
