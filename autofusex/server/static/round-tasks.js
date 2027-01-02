"use strict";
// Shared rendering of verify/regression round tasks (issue page and retest records).
import { el, archLabel, label } from "./core.js";
import { caseLabel, statusChip } from "./widgets.js";

export function environmentWaitText(task) {
  const clients = (task.environment_clients || []).map(c => `${c.name || c.client_id}（${c.environment_key || "未上报"}）`).join("、");
  const diff = (task.environment_diff || []).map(d => `${d.field}: ${d.original} → ${d.current}`).join("\n");
  return ["补跑要求在原环境执行（指纹 " + (task.retry_environment_key || "").slice(0, 12) + "…），当前没有能提供该环境的在线客户端。",
    clients ? "在线客户端：" + clients : "", diff ? "环境差异：\n" + diff : ""].filter(Boolean).join("\n");
}

export function roundTaskStatus(task) {
  const states = {unknown:["gray", "未知"], pass:["ok", "通过"], fail:["bad", "失败"], invalid:["warn", "无效"],
    skip:["gray", "跳过"], pending:["gray", "待执行"], leased:["info", "执行中"],
    done:["gray", "已完成"], cancelled:["gray", "已取消"]};
  if (task.waiting_environment && task.status === "pending")
    return el("span", {class:"chip warn", "data-tooltip": environmentWaitText(task)}, "等待原环境");
  if (task.result !== 'skip' && (task.detail === 'no_autofuse_coverage' || task.invalid_reason === 'no_autofuse_coverage')) return el('span', {class:'chip warn'}, '无AF融合');
  const title = task.detail === 'reference_worker_failed' ? 'CPU参考异常' : task.detail;
  if (task.function_status && (!task.result || task.result === 'pass' || task.result === 'fail' &&
      (task.function_status !== 'pass' || task.accuracy_status === 'fail'))) return statusChip(task);
  const [tone, text] = states[task.result || task.status] || ["gray", task.result || task.status || "未知"];
  return el("span", {class:"chip " + tone, title:title || null}, text);
}

export function roundTaskDetail(task, openIssue) {
  const detail = task.detail || task.pick_reason || "";
  if (task.result !== 'skip') return null;
  if (detail === 'close_assignment_pass') return el('span', {}, '关闭时已通过');
  const destination = task.target_issue_id || /^→ *([A-Z]+[0-9]+)(?:$|;)/.exec(detail)?.[1];
  if (destination) {
    const label = (detail === 'pending_issue_assignment' ? '待转->' : detail === 'already_assigned' ? '已关联 ' :
      task.target_issue_id ? '转->' : '当时匹配 ') + destination;
    if (!openIssue) return el('span', {}, label);
    return el('a', {href:'#', onclick:event => {
      event.preventDefault();
      openIssue(destination);
    }}, label);
  }
  if (detail === 'verification_error_changed') return el('span', {}, '原错误已消失');
  return null;
}

export function caseTable(rows, {openCase, openIssue, result = roundTaskStatus,
                                 detail = row => roundTaskDetail(row, openIssue), extra = [], showResult = true}) {
  const columns = [
    ['用例', row => el('a', {href:'#case?key=' + encodeURIComponent(row.case_key), class:'mono small',
      title:row.external_ref || row.case_key, onclick:event => {event.preventDefault(); openCase(row.case_key);}}, caseLabel(row)), 'case-key'],
    ['芯片', row => archLabel(row.npu_arch), 'case-chip'],
    ['后端', row => (row.backends || row.backend || '').split(',').filter(Boolean).map(label).join(' / '), 'case-backend'],
    ...(showResult ? [
      ['结果', result, 'issue-case-status'],
      ['结果说明', detail, 'case-result-note'],
    ] : []),
    ...extra,
  ];
  return el('table', {class:'grid case-result-table'},
    el('thead', {}, el('tr', {}, columns.map(([title, , cls]) => el('th', {scope:'col', class:cls}, title)))),
    el('tbody', {}, rows.map(row => el('tr', {}, columns.map(([, render, cls]) => el('td', {class:cls}, render(row)))))));
}
