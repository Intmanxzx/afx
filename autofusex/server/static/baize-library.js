"use strict";
import { el, api } from './core.js';

export function baizeLibrary() {
  const labels = {extracted:'已提取', skipped:'已跳过', unsupported:'暂不支持'};
  const search = el('input', {type:'search', placeholder:'搜索文件名或目录', 'aria-label':'搜索导入用例'});
  const state = el('select', {'aria-label':'提取状态'}, el('option', {value:''}, '全部状态'),
    ...Object.entries(labels).map(([value,text]) => el('option', {value}, text)));
  const summary = el('p', {role:'status'}), rows = el('tbody');
  const table = el('table', {class:'grid'}, el('thead', {}, el('tr', {},
    ...['文件 / 目录','来源','状态','版本与详情'].map(t => el('th', {}, t)))), rows);
  let cursor = '', ticket = 0;
  const more = el('button', {onclick:() => load(false)}, '加载更多');
  async function load(reset = true) {
    const current = ++ticket;
    if (reset) { cursor = ''; rows.replaceChildren(); }
    more.disabled = true;
    summary.textContent = '正在加载用例…';
    try {
      const query = new URLSearchParams({q:search.value.trim(), state:state.value, after:cursor, limit:'50'});
      const result = await api('/api/baize/imports?' + query);
      if (current !== ticket) return;
      for (const item of result.items) {
        const details = el('details', {}, el('summary', {}, item.source_sha256.slice(0,12)),
          el('p', {}, '原始文件 SHA-256：' + item.source_sha256));
        if (item.reason) details.append(el('p', {}, item.reason));
        if (item.contributors?.length) details.append(el('p', {}, '贡献者：' + item.contributors.join('、')));
        if (item.environment && Object.keys(item.environment).length) details.append(
          el('h4', {}, '用例环境变量'), el('pre', {class:'log'}, JSON.stringify(item.environment,null,2)));
        if (item.specification_sha256) details.append(el('p', {}, '提取规格：' + item.specification_sha256));
        rows.append(el('tr', {}, el('td', {class:'mono'}, item.path), el('td', {}, 'baize'),
          el('td', {}, labels[item.state] || item.state), el('td', {}, details)));
      }
      summary.textContent = `匹配 ${result.total} 条 · 已提取 ${result.counts.extracted || 0} · 已跳过 ${result.counts.skipped || 0} · 暂不支持 ${result.counts.unsupported || 0}`;
      if (!result.total) rows.append(el('tr', {}, el('td', {colSpan:4, class:'empty'}, '暂无匹配的导入用例')));
      cursor = result.next_cursor || ''; more.hidden = !cursor;
    } catch (error) { if (current === ticket) summary.textContent = error.message; }
    finally { if (current === ticket) more.disabled = false; }
  }
  search.onkeydown = event => {if (event.key === 'Enter') load();};
  state.onchange = () => load();
  const panel = el('section', {class:'panel'}, el('h2', {}, '全局用例库'),
    el('div', {class:'toolbar'}, search, state, el('button', {onclick:() => load()}, '搜索')), summary, table, more);
  return {panel, refresh:() => load()};
}
