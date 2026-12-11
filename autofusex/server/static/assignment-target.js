"use strict";
import {el, api, qs, errorBox} from "./core.js";
import {issueSummary} from "./issue-summary.js";

export function assignmentTarget(type, title) {
  const input = el('input', {placeholder:'目标 issue ID；留空则新建', 'aria-label':'目标 issue ID',
    autocomplete:'off', role:'combobox', 'aria-autocomplete':'list', 'aria-expanded':'false'});
  const list = el('div', {class:'assignment-target-list', role:'listbox', 'aria-label':'目标 issue 候选', hidden:true});
  const element = el('div', {class:'assignment-field assignment-target'},
    el('label', {}, el('span', {class:'assignment-label'}, '目标 issue ID'), input), list);
  let selected = null, revision = 0, timer = null, next = null, active = -1;
  const hide = () => { revision++; clearTimeout(timer); list.hidden = true; input.setAttribute('aria-expanded', 'false'); };
  const clear = () => { selected = null; title.value = ''; title.disabled = false; };
  const pick = issue => {
    selected = issue; input.value = issue.issue_id;
    title.value = issue.title || ''; title.disabled = true; hide();
  };
  const reset = () => { hide(); input.value = ''; clear(); };
  const load = async (more = false) => {
    clearTimeout(timer);
    const ticket = ++revision, kind = type.value, query = input.value.trim();
    if (!kind || type.disabled) return;
    if (!more) { list.replaceChildren(el('div', {class:'muted small assignment-target-note'}, '加载中…')); next = null; }
    list.hidden = false; input.setAttribute('aria-expanded', 'true'); active = -1;
    try {
      const page = await api('/api/issues' + qs({issue_type:kind, q:query || null, view:'rows', limit:20, after:more ? next : null}));
      if (ticket !== revision || !element.isConnected) return;
      if (!more) list.replaceChildren();
      list.querySelector('.assignment-target-more')?.remove();
      const issues = page.issues.filter(issue => issue.issue_type === kind && issue.membership_status !== 'merged');
      list.append(...issues.map(issue => el('button', {class:'assignment-target-option', role:'option', type:'button',
        onmousedown:event => event.preventDefault(), onclick:() => pick(issue)}, issueSummary(issue, issue.title || issue.log_summary || ''))));
      if (!list.children.length) list.append(el('div', {class:'muted small assignment-target-note'}, '暂无匹配的问题'));
      next = page.next_cursor;
      if (next) list.append(el('button', {class:'assignment-target-more', type:'button', onclick:() => load(true)}, '加载更多'));
    } catch (err) {
      if (ticket === revision && element.isConnected) list.replaceChildren(errorBox(err),
        el('button', {type:'button', onclick:() => load()}, '重试'));
    }
  };
  const resolve = async () => {
    const id = input.value.trim();
    if (!id) return null;
    if (selected?.issue_id === id && selected.issue_type === type.value) return selected;
    const kind = type.value;
    const issue = await api('/api/issues/' + encodeURIComponent(id) + '?view=basic');
    if (input.value.trim() !== id || type.value !== kind) throw new Error('目标已变化，请重新确认');
    if (issue.issue_type !== kind) throw new Error('目标 issue 类型与所选问题类型不一致');
    if (issue.membership_status === 'merged' || issue.duplicate_of) throw new Error('目标 issue 已合并，请选择其他问题');
    pick(issue); return issue;
  };
  input.addEventListener('focus', () => load());
  input.addEventListener('click', () => { if (list.hidden) load(); });
  input.addEventListener('input', () => {
    clear(); hide(); timer = setTimeout(load, 180);
  });
  element.addEventListener('focusout', event => { if (!element.contains(event.relatedTarget)) hide(); });
  input.addEventListener('keydown', event => {
    const options = [...list.querySelectorAll('[role="option"]')];
    if (event.key === 'Escape' && !list.hidden) { event.stopPropagation(); hide(); }
    else if (['ArrowDown', 'ArrowUp'].includes(event.key) && options.length && !list.hidden) {
      event.preventDefault(); active = (active + (event.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length;
      options.forEach((option, index) => option.setAttribute('aria-selected', String(index === active)));
      options[active].scrollIntoView({block:'nearest'});
    } else if (event.key === 'Enter' && !list.hidden && active >= 0) { event.preventDefault(); options[active]?.click(); }
  });
  type.addEventListener('change', reset);
  return {element, input, pick, reset, resolve, hide};
}
