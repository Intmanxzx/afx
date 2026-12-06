"use strict";
// Shared rendering of verify/regression round tasks (issue page and retest records).
import { el, archLabel } from "./core.js";
import { statusChip } from "./widgets.js";

export function environmentWaitText(task) {
  const clients = (task.environment_clients || []).map(c => `${c.name || c.client_id}（${c.environment_key || "未上报"}）`).join("、");
  const diff = (task.environment_diff || []).map(d => `${d.field}: ${d.original} → ${d.current}`).join("\n");
  return ["补跑要求在原环境执行（指纹 " + (task.retry_environment_key || "").slice(0, 12) + "…），当前没有能提供该环境的在线客户端。",
    clients ? "在线客户端：" + clients : "", diff ? "环境差异：\n" + diff : ""].filter(Boolean).join("\n");
}

export function roundTaskStatus(task, openIssue) {
  const states = {unknown:["gray", "未知"], pass:["ok", "通过"], fail:["bad", "失败"], invalid:["warn", "无效"],
    skip:["gray", "跳过"], pending:["gray", "待执行"], leased:["info", "执行中"],
    done:["gray", "已完成"], cancelled:["gray", "已取消"]};
  if (task.waiting_environment && task.status === "pending")
    return el("span", {class:"chip warn", "data-tooltip": environmentWaitText(task)}, "等待原环境");
  const destination = task.target_issue_id || (task.result === 'skip' && /^→ *([A-Z]+[0-9]+)/.exec(task.detail || '')?.[1]);
  if (destination) return openIssue ? el('a', {href:'#', onclick:event => {event.preventDefault(); openIssue(destination);}}, '转->' + destination) : el('span', {class:'chip'}, '转->' + destination);
  if (task.detail === 'no_autofuse_coverage' || task.invalid_reason === 'no_autofuse_coverage') return el('span', {class:'chip warn'}, '无AF融合');
  if (task.result === 'pass' && task.detail?.includes('reused pass from task')) return el('span', {class:'chip ok',title:task.detail}, '复用·通过');
  if (task.result === 'fail' && task.function_status && (task.function_status !== 'pass' || task.accuracy_status === 'fail')) return statusChip(task);
  const [tone, text] = states[task.result || task.status] || ["gray", task.result || task.status || "未知"];
  return el("span", {class:"chip " + tone}, text);
}

export function roundTaskDetail(task, openIssue = () => {}) {
  const detail = task.detail === "reference_worker_failed" ? "CPU参考异常" : task.detail || "";
  const destination = /^→ *([A-Z][0-9]+)$/.exec(detail);
  if (destination) return el("a", {href:"#", onclick:e => {
    e.preventDefault(); openIssue(destination[1]);
  }}, "转至问题 " + destination[1]);
  if (task.function_status) return statusChip(task);
  const [status, accuracy] = detail.split("/");
  if (["gen_fail", "ascgraph_fail", "build_fail", "compile_fail", "runtime_fail", "timeout", "unsupported", "pass"].includes(status)) {
    return statusChip({backend:task.backend, function_status:status, accuracy_status:accuracy === "fail" ? "fail" : null});
  }
  const diff = (task.environment_diff || []).map(d => el("div", {}, `${d.field}: ${d.original} → ${d.current}`));
  if (task.waiting_environment && diff.length) return el("div", {class:"muted small"}, diff);
  return el("span", {class:"muted", title:detail || null}, detail || "—");
}
