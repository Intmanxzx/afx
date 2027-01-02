"use strict";
// 执行记录：按 baize-workbench.html 重构批跑记录 / 用例执行记录，默认仅看当前用户。
import { el, api, time, fmt, errorBox, rkey, archLabel, archFamily, clientUnavailableReason, agentStatusChip, batchLabel, selectableClients } from "./core.js";
import { PAGES, go, render } from "./router.js";
import { openDrawer, closeDrawer } from "./ui.js";
import { requireLogin } from "./auth.js";

const FRAMEWORK_LABEL = { TF: "TF", PyTorch: "PyTorch" };

function shortTime(ms) {
  if (!ms) return "—";
  const date = new Date(ms), pad = value => String(value).padStart(2, "0");
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function taskDurationMs(task) {
  if (task.started_at == null) return null;
  const end = task.finished_at ?? (task.status === "claimed" ? Date.now() : null);
  if (end == null) return null;
  return Math.max(0, Number(end) - Number(task.started_at));
}

function formatDuration(ms) {
  if (ms == null) return "—";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  const total = Math.floor(ms / 1000);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  if (hours > 0) return `${hours}h${minutes}m${seconds}s`;
  return `${minutes}m${seconds}s`;
}

function executionTimeCell(task) {
  const legacyFinished = task.started_at == null && task.status === "done" && task.finished_at != null;
  const start = task.started_at ?? (legacyFinished ? task.finished_at : null);
  if (start == null) return el("td", { class: "small" }, "—");
  const ms = taskDurationMs(task);
  const title = task.started_at
    ? `${time(task.started_at)} ~ ${task.finished_at ? time(task.finished_at) : "执行中"}`
    : "历史任务未记录开始时间，显示完成时间";
  return el("td", { title, class: "small" },
    el("div", {}, time(start)),
    ms != null ? el("div", { class: "muted small" }, formatDuration(ms)) : null);
}

const FAILURE_TYPE_LABEL = { function: "功能失败", performance: "性能失败", accuracy: "精度失败", case_issue: "用例问题", oom: "OOM失败", framework: "框架问题", environment: "环境问题" };
const FAILURE_TYPE_CHIP = { function: "bad", performance: "warn", accuracy: "info", case_issue: "gray", oom: "bad", framework: "warn", environment: "warn" };

function failureTypeChip(type) {
  if (!type) return "—";
  return el("span", { class: "chip " + (FAILURE_TYPE_CHIP[type] || "gray") }, FAILURE_TYPE_LABEL[type] || type);
}

const ISSUE_DIMENSION_LABEL = { function: "功能问题", accuracy: "精度问题", performance: "性能问题", case_issue: "用例问题", framework: "框架问题" };
const ISSUE_PREFIX_DIMENSION = { F: "function", A: "accuracy", P: "performance", C: "case_issue" };
function groupedIssueSummary(summary) {
  let groups = Array.isArray(summary?.issue_groups) ? summary.issue_groups : [];
  if (!groups.length && Array.isArray(summary?.issue_ids) && summary.issue_ids.length) {
    const map = new Map();
    for (const id of summary.issue_ids) {
      const dimension = ISSUE_PREFIX_DIMENSION[String(id).slice(0, 1)] || "case_issue";
      if (!map.has(dimension)) map.set(dimension, []);
      map.get(dimension).push(id);
    }
    groups = [...map].map(([dimension, issue_ids]) => ({ dimension, issue_ids }));
  }
  if (!groups.length) return null;
  return el("div", { class: "small", style: { display: "flex", gap: "12px", flexWrap: "wrap" } },
    ...groups.map(group => el("span", {}, `${ISSUE_DIMENSION_LABEL[group.dimension] || group.dimension}：`,
      ...(group.issue_ids || []).flatMap((id, index) => [index ? "、" : null, issueLink(id)]))));
}

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); return true; }
  } catch {}
  const area = document.createElement("textarea");
  area.value = text;
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch {}
  area.remove();
  return ok;
}

let agentRootCausePopover = null;
let agentRootCauseHideTimer = null;
let agentRootCauseTrigger = null;

function hideAgentRootCausePopover() {
  clearTimeout(agentRootCauseHideTimer);
  agentRootCauseHideTimer = null;
  if (agentRootCauseTrigger) agentRootCauseTrigger.removeAttribute("aria-describedby");
  agentRootCauseTrigger = null;
  if (agentRootCausePopover) agentRootCausePopover.hidden = true;
}

function scheduleHideAgentRootCausePopover() {
  clearTimeout(agentRootCauseHideTimer);
  agentRootCauseHideTimer = setTimeout(hideAgentRootCausePopover, 120);
}

function showAgentRootCausePopover(trigger, causeCode, rootCause, finding = null) {
  clearTimeout(agentRootCauseHideTimer);
  agentRootCauseHideTimer = null;
  if (!agentRootCausePopover) {
    agentRootCausePopover = el("div", { class: "agent-root-cause-popover", id: "agent-root-cause-tooltip", role: "tooltip" });
    agentRootCausePopover.addEventListener("pointerenter", () => {
      clearTimeout(agentRootCauseHideTimer);
      agentRootCauseHideTimer = null;
    });
    agentRootCausePopover.addEventListener("pointerleave", scheduleHideAgentRootCausePopover);
    window.addEventListener("scroll", event => {
      if (!agentRootCausePopover || agentRootCausePopover.hidden) return;
      if (event.target && agentRootCausePopover.contains?.(event.target)) return;
      hideAgentRootCausePopover();
    }, true);
    document.body.append(agentRootCausePopover);
  }
  const copy = el("button", { class: "mini-btn agent-root-cause-copy", type: "button",
    "aria-label": "复制 Agent 分析根因",
    onclick: async event => {
      event?.stopPropagation?.();
      const ok = await copyText(rootCause);
      copy.textContent = ok ? "已复制" : "复制失败";
      setTimeout(() => { copy.textContent = "复制"; }, 1200);
    } }, "复制");
  const detailsButton = finding ? el("button", { class: "mini-btn agent-root-cause-copy", type: "button",
    "aria-label": "查看 Agent 分析详情",
    onclick: event => {
      event?.stopPropagation?.();
      hideAgentRootCausePopover();
      openFindingDetails(finding);
    } }, "详情") : null;
  agentRootCausePopover.replaceChildren(
    causeCode ? el("div", { class: "small muted mono" }, causeCode) : null,
    el("div", { class: "agent-root-cause-popover-text" }, rootCause),
    el("div", { class: "agent-root-cause-popover-actions" }, detailsButton, copy));
  agentRootCausePopover.hidden = false;
  agentRootCauseTrigger = trigger;
  trigger.setAttribute("aria-describedby", "agent-root-cause-tooltip");
  const bounds = trigger.getBoundingClientRect();
  const tip = agentRootCausePopover.getBoundingClientRect();
  const left = Math.max(8, Math.min(bounds.left, innerWidth - tip.width - 8));
  let top = bounds.bottom + 8;
  if (top + tip.height > innerHeight - 8) top = Math.max(8, bounds.top - tip.height - 8);
  agentRootCausePopover.style.left = left + "px";
  agentRootCausePopover.style.top = top + "px";
}

function agentRootCauseCell(task, finding, analysis) {
  if (task.result === "pass") return "—";
  if (!finding) {
    if (analysis?.status === "pending") {
      return el("span", { class: "chip gray" }, "排队中");
    }
    if (analysis?.status === "claimed") {
      return el("span", { class: "chip info" }, "分析中");
    }
    if (analysis?.status === "insufficient_evidence") {
      return el("span", { class: "chip warn", title: analysis.error || "" }, "证据不足");
    }
    if (analysis && ["failed", "timeout"].includes(analysis.status)) {
      return el("span", { class: "chip gray", title: analysis.error || "" }, "分析失败");
    }
    return "—";
  }
  const causeCode = String(finding.cause_code || "").trim();
  const summary = String(finding.summary || "").trim();
  const rootCause = summary || causeCode;
  if (!rootCause) return "—";
  const trigger = el("div", { class: "agent-root-cause", tabindex: "0", "aria-label": `Agent 分析根因：${rootCause}` },
    causeCode ? el("div", { class: "small muted mono" }, causeCode) : null,
    el("div", { class: "failure-reason agent-root-cause-preview" }, rootCause));
  trigger.addEventListener("pointerenter", () => showAgentRootCausePopover(trigger, causeCode, rootCause, finding));
  trigger.addEventListener("pointerleave", scheduleHideAgentRootCausePopover);
  trigger.addEventListener("focus", () => showAgentRootCausePopover(trigger, causeCode, rootCause, finding));
  trigger.addEventListener("blur", scheduleHideAgentRootCausePopover);
  return trigger;
}

function failureBreakdown(run) {
  const parts = [
    ["function", run.function_failed || 0], ["performance", run.performance_failed || 0],
    ["accuracy", run.accuracy_failed || 0], ["case_issue", run.case_issue_failed || 0],
    ["oom", run.oom_failed || 0],
  ].filter(([, count]) => count > 0);
  if (!parts.length) return "—";
  return el("div", { class: "failure-types" }, parts.map(([type, count]) =>
    el("span", { class: "chip " + FAILURE_TYPE_CHIP[type] }, `${FAILURE_TYPE_LABEL[type]} ${fmt(count)}`)));
}

function frameworkChip(value) {
  const cls = value === "TF" ? "ok" : value === "PyTorch" ? "info" : "warn";
  return el("span", { class: "chip " + cls }, FRAMEWORK_LABEL[value] || value || "—");
}

function testdevTaskStatus(task) {
  if (task.status === "done") return task.result === "pass" ? ["成功", "ok"] : ["失败", "warn"];
  if (task.status === "claimed") return ["执行中", "info"];
  if (task.status === "cancelled") return ["已取消", "gray"];
  return ["待执行", "gray"];
}

function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const a = el("a", { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function downloadPlog(taskId, baseName) {
  if (!requireLogin("请先登录后再操作")) return;
  try {
    const created = await api(`/api/testdev/tasks/${taskId}/plog-request`, {
      method: "POST", body: { request_key: rkey() },
    });
    const requestId = created.request_id;
    for (let attempt = 0; attempt < 120; attempt += 1) {
      await new Promise(resolve => setTimeout(resolve, 1000));
      const info = await api(`/api/testdev/plog-requests/${requestId}`);
      if (info.status === "failed") throw new Error(info.error || "获取 plog 失败");
      if (info.status === "ready") {
        const blob = await api(`/api/testdev/plog-requests/${requestId}/download`, { raw: true });
        const url = URL.createObjectURL(blob);
        const a = el("a", { href: url, download: info.filename || `${baseName}.tar.gz` });
        document.body.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        return;
      }
    }
    throw new Error("等待 plog 超时");
  } catch (err) {
    alert(err.message || String(err));
  }
}

function runEnvironmentIssue(run, clients) {
  const envs = Array.isArray(run?.environments) ? run.environments : [];
  if (!envs.length || !["pending", "running"].includes(run.status)) return null;
  const byId = new Map((clients || []).map(client => [client.machine_id, client]));
  const reasons = envs.map(id => {
    const client = byId.get(id);
    return client ? clientUnavailableReason(client) : "环境不存在";
  });
  if (reasons.some(reason => !reason)) return null;
  return { label: "环境异常", detail: [...new Set(reasons)].join("；") };
}

function runStatusChip(run, clients) {
  const issue = runEnvironmentIssue(run, clients);
  if (issue) return el("span", { class: "chip bad", title: issue.detail, "data-tooltip": issue.detail }, issue.label);
  const done = (run.passed || 0) + (run.failed || 0);
  const total = run.task_total ?? 0;
  return el("span", { class: "chip " + (run.status === "done" ? "ok" : run.status === "running" ? "info" : "gray") },
    `${({ done: "已完成", running: "执行中", pending: "排队中", cancelled: "已取消" }[run.status] || run.status)} ${done}/${total}`);
}

function caseFileLabel(path) {
  return String(path || "").split("/").pop().replace(/\.py$/i, "");
}

async function openCaseSourceDrawer(caseId, task, afterSave) {
  if (!requireLogin("请先登录后再操作")) return;
  let data;
  try { data = await api(`/api/testdev/cases/${caseId}`); }
  catch (err) { openDrawer(el("h2", {}, "用例代码"), errorBox(err)); return; }
  let source = data.source || "";
  const caseName = data.case_name || caseFileLabel(task.case_path);
  const textarea = el("textarea", { id: "td-case-source", spellcheck: "false", autocomplete: "off", autocapitalize: "off", autocorrect: "off", wrap: "off" });
  textarea.value = source;
  let editor = null;
  const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
  const status = el("span", { class: "small muted", role: "status" });
  const save = el("button", { class: "primary", type: "button", onclick: async () => {
    save.disabled = true; error.hidden = true; error.textContent = ""; status.textContent = "";
    try {
      if (editor) editor.save();
      const value = textarea.value;
      if (value === source) throw new Error("用例内容未变化。");
      await api(`/api/testdev/cases/${caseId}/edit`, { method: "POST", body: { source: value } });
      source = value;
      status.textContent = "已保存，生成新版本";
      afterSave?.();
    } catch (err) { error.textContent = err.message || String(err); error.hidden = false; }
    finally { save.disabled = false; }
  } }, "保存版本");
  const cancel = el("button", { type: "button", onclick: () => closeDrawer() }, "关闭");
  openDrawer(
    el("h2", {}, "用例代码", el("span", { class: "mono" }, caseName)),
    el("p", { class: "muted small" }, `${task.case_path || ""} · 仅支持修改 Python 源码`),
    el("label", { class: "td-edit-field" }, "Python 源码", textarea),
    error,
    el("div", { class: "toolbar td-edit-actions" }, status, save, cancel));
  if (typeof CodeMirror !== "undefined") {
    editor = CodeMirror.fromTextArea(textarea, { mode: "python", lineNumbers: true, indentUnit: 4, tabSize: 4, lineWrapping: false });
    editor.setSize(null, 520);
  }
}

function caseSourceButton(task, afterSave) {
  const label = caseFileLabel(task.case_path);
  return el("button", { type: "button", class: "run-link mono small", title: `查看/编辑用例代码：${task.case_path || ""}`,
    onclick: () => openCaseSourceDrawer(task.case_id, task, afterSave) }, label);
}

function pagerBar({ page, limit, total, onPage, onLimit }) {
  const totalPages = Math.max(1, Math.ceil((total || 0) / limit));
  const current = Math.min(Math.max(1, page || 1), totalPages);
  const sizeSelect = el("select", { "aria-label": "每页条数" },
    ...[20, 50, 100].map(n => el("option", { value: String(n), selected: n === limit ? "" : null }, `${n} 条`)));
  sizeSelect.value = String(limit);
  sizeSelect.addEventListener("change", () => onLimit(Number(sizeSelect.value)));
  const jump = el("input", { type: "number", min: "1", max: String(totalPages), value: String(current),
    "aria-label": "跳转页码", style: { width: "64px" } });
  const jumpPage = () => onPage(Math.min(totalPages, Math.max(1, parseInt(jump.value, 10) || 1)));
  jump.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); jumpPage(); } });
  return el("div", { class: "toolbar td-pager" },
    el("span", { class: "muted small" }, `共 ${fmt(total || 0)} 条，第 ${current} / ${totalPages} 页`),
    el("span", { class: "td-spacer" }),
    el("label", { class: "muted small", style: { display: "inline-flex", alignItems: "center", gap: "4px" } }, "每页", sizeSelect),
    el("button", { class: "mini-btn", type: "button", disabled: current <= 1 ? "" : null, onclick: () => onPage(current - 1) }, "上一页"),
    el("button", { class: "mini-btn", type: "button", disabled: current >= totalPages ? "" : null, onclick: () => onPage(current + 1) }, "下一页"),
    el("span", { class: "muted small" }, "跳至"), jump, el("span", { class: "muted small" }, "页"),
    el("button", { class: "mini-btn", type: "button", onclick: jumpPage }, "跳转"));
}

const AGENT_ANALYSIS_STATE = {
  not_needed: ["无需分析", "gray"], waiting_execution: ["等待批跑结束", "gray"],
  analyzing: ["Agent 分析中", "info"], no_clusterable_findings: ["暂无可用分析结果", "warn"],
  waiting_cluster: ["等待聚类", "info"], clustering: ["Agent 聚类中", "info"],
  clustered: ["聚类完成", "ok"], cluster_failed: ["聚类失败", "bad"],
  cancelled: ["分析已取消", "gray"],
};

function agentAnalysisChip(summary) {
  const [label, cls] = AGENT_ANALYSIS_STATE[summary?.state] || ["未开始分析", "gray"];
  return el("span", { class: "chip " + cls }, label);
}

function issueLink(issueId) {
  return el("button", { type: "button", class: "run-link mono", "aria-label": `查看问题 ${issueId} 详情`,
    onclick: async event => {
      event.preventDefault();
      const { issueDrawer } = await import("./page-repair.js");
      await issueDrawer(issueId);
    } }, issueId);
}

function issuesByCaseMap(agent) {
  const result = new Map();
  for (const cluster of agent?.clusters || []) {
    if (!cluster.issue_id) continue;
    for (const member of cluster.members || []) {
      if (member.case_key) result.set(member.case_key, cluster.issue_id);
    }
  }
  return result;
}

async function cancelRunAnalysis(runId, reload) {
  if (!requireLogin("请先登录后再操作")) return;
  if (!confirm("确定取消该批跑剩余待分析的失败用例吗？已完成的分析结果和 Issue 会保留。")) return;
  try {
    await api(`/api/agent-analysis/runs/${runId}/cancel`, { method: "POST", body: { request_key: rkey() } });
    if (reload) reload();
  } catch (err) { alert(err.message); }
}

function findingDetailText(value) {
  if (value == null || value === "") return "";
  if (Array.isArray(value)) return value.map((item, index) => `${index + 1}. ${typeof item === "string" ? item : JSON.stringify(item)}`).join("\n");
  if (typeof value === "object") return JSON.stringify(value, null, 2);
  return String(value);
}

function openFindingDetails(finding) {
  const content = el("div", {}, findingDetails(finding, true));
  openDrawer(el("h2", {}, "Agent 分析详情"),
    el("p", { class: "muted small" }, finding.case_key || ""), content);
}

function findingDetails(finding, open = false) {
  const section = (title, text) => text ? el("div", { style: { marginTop: "6px" } },
    el("strong", { class: "small" }, title),
    el("div", { class: "small", style: { whiteSpace: "pre-wrap", marginTop: "2px" } }, text)) : null;
  const evidence = (finding.evidence || []).map((item, index) => {
    if (typeof item === "string") return `${index + 1}. ${item}`;
    const location = item.file ? `${item.file}${item.line != null ? ":" + item.line : ""}` : "—";
    return `${index + 1}. [${item.kind || "证据"}] ${location}${item.excerpt ? "\n   " + item.excerpt : ""}${item.role ? "\n   " + item.role : ""}`;
  }).join("\n");
  return el("details", { open: open ? true : null },
    el("summary", { class: "small" }, "展开详情"),
    section("主要算子/模块", finding.primary_op),
    section("根因链", findingDetailText(finding.root_cause_chain)),
    section("证据", evidence),
    section("已排除", findingDetailText(finding.ruled_out)),
    section("缺失证据", findingDetailText(finding.missing_evidence)),
    section("修复建议", findingDetailText(finding.suggested_fix)),
    section("验证步骤", findingDetailText(finding.verification_steps)));
}

function openAgentAnalysis(runId) {
  const content = el("div", { class: "muted" }, "加载中…");
  openDrawer(el("h2", {}, "Agent 分析与聚类"), el("p", { class: "muted small" }, "逐用例分析结果、聚类成员和自动生成的 Issue"), content);
  api(`/api/agent-analysis/runs/${runId}`).then(data => {
    const clusters = (data.clusters || []).map(cluster => el("section", { class: "panel" },
      el("h3", {}, `${cluster.title}（${cluster.cluster_id}）`),
      el("p", {}, cluster.summary),
      el("p", { class: "small muted" }, `状态：${cluster.status}　Issue：`, cluster.issue_id ? issueLink(cluster.issue_id) : "未生成",
        `　置信度：${Number(cluster.confidence || 0).toFixed(2)}`),
      el("ul", {}, (cluster.members || []).map(member => el("li", {}, `${member.case_key} / analysis task ${member.analysis_task_id}`)))));
    const findings = (data.findings || []).map(finding => el("tr", {},
      el("td", {}, finding.case_key), el("td", {}, findingDetails(finding)),
      el("td", {}, finding.cause_code || "—"), el("td", {}, finding.failure_stage || "—"),
      el("td", {}, Number(finding.confidence || 0).toFixed(2)), el("td", {}, finding.summary || "—")));
    const pendingAnalysis = data.summary?.analysis_pending || 0;
    content.replaceChildren(
      el("div", { class: "toolbar" }, agentAnalysisChip(data.summary),
        pendingAnalysis > 0 ? el("button", { class: "mini-btn danger", type: "button",
          onclick: () => cancelRunAnalysis(runId, () => openAgentAnalysis(runId)) }, `取消剩余分析（${fmt(pendingAnalysis)}）`) : null),
      el("h3", {}, "聚类结果"), ...(clusters.length ? clusters : [el("p", { class: "muted" }, "暂无聚类结果")]),
      el("h3", {}, "逐用例分析结果"),
      findings.length ? el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, ["用例", "详情", "根因编码", "失败阶段", "置信度", "分析说明"].map(text => el("th", {}, text)))),
        el("tbody", {}, findings))) : el("p", { class: "muted" }, "暂无分析结果"));
  }).catch(err => content.replaceChildren(errorBox(err)));
}

const TASK_FILTER_FIELDS = [
  { key: "q", label: "用例", type: "text", placeholder: "输入用例编号、文件名或路径", maxlength: 256 },
  { key: "outcome", label: "执行结果", type: "enum", options: [
    { value: ["pass"], label: "成功" }, { value: ["fail"], label: "失败" },
    { value: ["claimed"], label: "执行中" }, { value: ["pending"], label: "待执行" },
    { value: ["cancelled"], label: "已取消" },
  ] },
  { key: "failure_type", label: "失败类型", type: "enum", options: [
    { value: ["function"], label: "功能失败" }, { value: ["performance"], label: "性能失败" },
    { value: ["accuracy"], label: "精度失败" }, { value: ["case_issue"], label: "用例问题" },
    { value: ["oom"], label: "OOM失败" }, { value: ["framework"], label: "框架问题" },
    { value: ["environment"], label: "环境问题" },
  ] },
  { key: "analysis_status", label: "Agent 分析状态", type: "enum", options: [
    { value: ["pending"], label: "排队中" }, { value: ["claimed"], label: "分析中" },
    { value: ["succeeded"], label: "分析完成" }, { value: ["insufficient_evidence"], label: "证据不足" },
    { value: ["failed"], label: "分析失败" }, { value: ["cancelled"], label: "已取消分析" },
    { value: ["none"], label: "未生成分析" },
  ] },
  { key: "reason", label: "失败原因 / Agent 根因", type: "text", placeholder: "输入失败原因或 Agent 根因关键字", maxlength: 256 },
  { key: "issue", label: "关联问题", type: "text", placeholder: "输入问题编号或标题", maxlength: 256 },
];

function runFilterPayload(filters) {
  const payload = {};
  if (filters.q) payload.q = filters.q;
  if (filters.outcome.length) payload.outcome = filters.outcome.join(",");
  if (filters.failure_type.length) payload.failure_type = filters.failure_type.join(",");
  if (filters.analysis_status.length) payload.analysis_status = filters.analysis_status.join(",");
  if (filters.reason) payload.reason = filters.reason;
  if (filters.issue) payload.issue = filters.issue;
  return payload;
}

function createRunFilterBar({ filters, onChange, initialOpen = false }) {
  const filterSearch = el("input", { type: "search", readonly: true, placeholder: "点击选择筛选条件（可多选）", "aria-label": "筛选逐用例执行记录", autocomplete: "off", "aria-expanded": "false" });
  const filterPanel = el("div", { class: "issue-filter-panel hidden", role: "listbox" });
  const filterChips = el("div", { class: "issue-filter-chips" });
  const filterBackdrop = el("div", { class: "issue-filter-backdrop hidden", onclick: closeFilterPanel });
  const filterBox = el("div", { class: "issue-filter-box" }, filterSearch, filterBackdrop, filterPanel);
  const filterBar = el("div", { class: "toolbar td-filter" }, filterBox, filterChips);
  let openField = null;
  function fieldCount(field) {
    if (field.type === "text") return filters[field.key] ? 1 : 0;
    return field.options.filter(option => option.value.every(v => filters[field.key].includes(v))).length;
  }
  function renderFilterChips() {
    const chips = [];
    const chip = (text, remove) => el("span", { class: "issue-filter-chip" }, text,
      el("button", { type: "button", class: "issue-filter-chip-x", "aria-label": "移除 " + text,
        onclick: event => { event.stopPropagation(); remove(); } }, "×"));
    if (filters.q) chips.push(chip("用例：" + filters.q, () => { filters.q = ""; onChange(); }));
    for (const field of TASK_FILTER_FIELDS) {
      if (field.type !== "enum") continue;
      for (const option of field.options) {
        if (option.value.every(v => filters[field.key].includes(v))) {
          chips.push(chip(field.label + "：" + option.label, () => {
            filters[field.key] = filters[field.key].filter(v => !option.value.includes(v));
            onChange();
          }));
        }
      }
    }
    for (const key of ["reason", "issue"]) {
      if (!filters[key]) continue;
      const field = TASK_FILTER_FIELDS.find(item => item.key === key);
      chips.push(chip(field.label + "：" + filters[key], () => { filters[key] = ""; onChange(); }));
    }
    filterChips.replaceChildren(...chips);
  }
  function renderFilterPanel() {
    filterPanel.replaceChildren();
    if (openField === null) {
      filterPanel.append(el("div", { class: "issue-filter-title" }, "选择筛选条件", el("span", { class: "issue-filter-title-spacer" }),
        el("button", { type: "button", class: "issue-filter-close", "aria-label": "关闭筛选",
          onclick: event => { event.stopPropagation(); closeFilterPanel(); } }, "×")));
      for (const field of TASK_FILTER_FIELDS) {
        const count = fieldCount(field);
        filterPanel.append(el("button", { type: "button", class: "issue-filter-option", role: "option",
          onclick: event => { event.stopPropagation(); openField = field.key; renderFilterPanel(); } },
          el("span", {}, field.label), count ? el("span", { class: "muted small" }, "已选 " + count) : null));
      }
      return;
    }
    const field = TASK_FILTER_FIELDS.find(f => f.key === openField);
    filterPanel.append(el("div", { class: "issue-filter-title" },
      el("button", { type: "button", class: "issue-filter-back", "aria-label": "返回筛选条件",
        onclick: event => { event.stopPropagation(); openField = null; renderFilterPanel(); } }, "‹"),
      el("span", {}, field.label), el("span", { class: "issue-filter-title-spacer" }),
      el("button", { type: "button", class: "issue-filter-close", "aria-label": "关闭筛选",
        onclick: event => { event.stopPropagation(); closeFilterPanel(); } }, "×")));
    if (field.type === "text") {
      const input = el("input", { type: "text", value: filters[field.key] || "", placeholder: field.placeholder, maxlength: field.maxlength, "aria-label": field.label });
      const apply = () => {
        filters[field.key] = input.value.trim();
        openField = null;
        onChange(true);
      };
      input.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); apply(); } });
      filterPanel.append(el("div", { class: "issue-filter-input-row" }, input,
        el("button", { type: "button", class: "primary", onclick: event => { event.stopPropagation(); apply(); } }, "确定")));
      setTimeout(() => input.focus(), 0);
      return;
    }
    for (const option of field.options) {
      const selected = option.value.every(v => filters[field.key].includes(v));
      filterPanel.append(el("button", { type: "button", class: "issue-filter-option" + (selected ? " selected" : ""),
        role: "option", "aria-selected": String(selected),
        onclick: event => {
          event.stopPropagation();
          if (selected) filters[field.key] = filters[field.key].filter(v => !option.value.includes(v));
          else filters[field.key] = [...new Set([...filters[field.key], ...option.value])];
          openField = null;
          onChange(true);
        } }, option.label, selected ? el("span", { class: "issue-filter-check" }, "✓") : null));
    }
  }
  function closeFilterPanel() {
    filterPanel.classList.add("hidden");
    filterBackdrop.classList.add("hidden");
    filterSearch.setAttribute("aria-expanded", "false");
    openField = null;
  }
  function openFilterPanel() {
    filterPanel.classList.remove("hidden");
    filterBackdrop.classList.remove("hidden");
    filterSearch.setAttribute("aria-expanded", "true");
    openField = null;
    renderFilterPanel();
  }
  filterSearch.addEventListener("click", event => {
    event.stopPropagation();
    if (filterPanel.classList.contains("hidden")) openFilterPanel(); else closeFilterPanel();
  });
  filterBox.addEventListener("keydown", event => {
    if (event.key === "Escape") { closeFilterPanel(); filterSearch.blur(); }
  });
  if (typeof document !== "undefined") {
    const closeOnOutsideClick = event => {
      if (!filterBox.isConnected) { document.removeEventListener("click", closeOnOutsideClick); return; }
      if (!filterBox.contains(event.target)) closeFilterPanel();
    };
    document.addEventListener("click", closeOnOutsideClick);
  }
  renderFilterChips();
  if (initialOpen) {
    filterPanel.classList.remove("hidden");
    filterBackdrop.classList.remove("hidden");
    filterSearch.setAttribute("aria-expanded", "true");
    openField = null;
    renderFilterPanel();
  }
  return { filterBar, hasFilters: () => TASK_FILTER_FIELDS.some(field => fieldCount(field) > 0), closeFilterPanel };
}

function environmentStatsTable(stats) {
  const rows = (stats || []).map(item => {
    const versions = item.backend_versions || {};
    const af = versions.autofuse || versions.af || "未上报";
    const tf = versions.tensorflow || versions.tf || "未上报";
    const torchNpu = versions["torch-npu"] || versions.torch_npu || "未上报";
    return el("tr", {},
      el("td", {}, el("strong", {}, item.display_name || item.environment),
        el("div", { class: "muted small mono" }, item.environment),
        el("div", { class: "muted small" }, `AFX ${item.afx_version || "未上报"}`)),
      el("td", {}, archLabel(item.npu_arch)),
      el("td", { class: "small" }, af),
      el("td", { class: "small" }, tf),
      el("td", { class: "small" }, torchNpu),
      el("td", {}, fmt(item.case_count || 0)),
      el("td", {}, fmt(item.execution_count || 0)),
      el("td", {}, fmt(item.success_count || 0)),
      el("td", {}, fmt(item.function_fail_count || 0)),
      el("td", {}, fmt(item.performance_fail_count || 0)),
      el("td", {}, fmt(item.accuracy_fail_count || 0)),
      el("td", {}, fmt(item.case_issue_fail_count || 0)),
      el("td", {}, fmt(item.oom_fail_count || 0)));
  });
  return el("div", { class: "table-wrap" }, el("table", { class: "grid" },
    el("thead", {}, el("tr", {}, ["执行环境", "架构", "AF版本", "TF版本", "Torch_npu版本", "执行用例数", "执行数量", "成功", "功能失败", "性能失败", "精度失败", "用例问题", "OOM失败"].map(t => el("th", {}, t)))),
    el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "13", class: "empty" }, "暂无环境执行记录"))])));
}

PAGES.runs = async (root, params) => {
  const state = {
    sub: params.get("sub") === "cases" ? "cases" : "batch",
    scope: "mine",
    detailRun: params.get("run") ? Number(params.get("run")) : null,
    runSort: params.get("sort") === "time_asc" ? "time_asc" : "time_desc",
    caseSort: "time_desc",
    runFilters: {
      q: params.get("q") || "",
      outcome: (params.get("outcome") || "").split(",").filter(Boolean),
      failure_type: (params.get("failure_type") || "").split(",").filter(Boolean),
      analysis_status: (params.get("analysis_status") || "").split(",").filter(Boolean),
      reason: params.get("reason") || "",
      issue: params.get("issue") || "",
    },
    batchPage: 1,
    batchLimit: 20,
    runPage: Math.max(1, Number(params.get("page") || 1) || 1),
    detailLimit: Math.max(1, Math.min(500, Number(params.get("limit") || 20) || 20)),
    casePage: Number(params.get("page") || 1),
    caseLimit: 20,
    selectedRuns: new Set(),
    runMeta: new Map(),
  };
  const tabs = el("nav", { class: "subtabs", role: "tablist", "aria-label": "执行记录视图" });
  const view = el("div");
  const resumeSelectedBtn = el("button", { class: "primary hidden", type: "button", onclick: () => resumeSelectedRuns() }, "继续执行批跑");
  const cancelSelectedBtn = el("button", { class: "primary hidden", type: "button", onclick: () => stopSelectedRuns() }, "批量取消批跑");
  const tabsRow = el("div", { class: "td-tabs-row" }, tabs, resumeSelectedBtn, cancelSelectedBtn);
  root.append(
    el("div", { class: "section-head td-head td-testdev-head" }, el("div", {}, el("h2", {}, "执行记录"))),
    el("div", { class: "panel td-toolbar-panel" }, tabsRow, view));

  function updateRetestBtn() {}

  function syncCancelButton() {
    const selected = [...state.selectedRuns].map(runId => state.runMeta.get(runId)).filter(Boolean);
    const cancelCount = selected.filter(run => run.status === "pending" || run.status === "running").length;
    const resumeCount = selected.filter(run => run.status === "cancelled").length;
    cancelSelectedBtn.textContent = cancelCount ? `批量取消批跑（${cancelCount}）` : "批量取消批跑";
    cancelSelectedBtn.disabled = cancelCount === 0;
    resumeSelectedBtn.textContent = resumeCount ? `继续执行批跑（${resumeCount}）` : "继续执行批跑";
    resumeSelectedBtn.disabled = resumeCount === 0;
    const hidden = state.sub !== "batch" || !!state.detailRun;
    cancelSelectedBtn.classList.toggle("hidden", hidden);
    resumeSelectedBtn.classList.toggle("hidden", hidden);
  }

  function selectSub(sub) {
    state.sub = sub;
    state.detailRun = null;
    const raw = location.hash.replace(/^#/, "");
    const query = new URLSearchParams(raw.includes("?") ? raw.slice(raw.indexOf("?") + 1) : "");
    if (sub === "cases") query.set("sub", "cases"); else query.delete("sub");
    const text = query.toString();
    history.replaceState(null, "", "#runs" + (text ? "?" + text : ""));
    renderTabs();
    updateRetestBtn();
    draw();
  }
  function renderTabs() {
    tabs.replaceChildren(
      el("button", { type: "button", role: "tab", "aria-selected": String(state.sub === "batch"), onclick: () => selectSub("batch") }, "批跑记录"),
      el("span", { class: "th-help", "data-tooltip": "只显示当前用户的执行记录", "aria-label": "批跑记录说明" }, "?"),
      el("button", { type: "button", role: "tab", "aria-selected": String(state.sub === "cases"), onclick: () => selectSub("cases") }, "用例执行记录"),
    );
  }
  function renderToolbar() {
    updateRetestBtn();
  }

  let detailSelectionRun = null;
  let detailSelection = new Set();
  let detailTaskSelection = new Set();

  function archMismatchMessage(original, current) {
    return `芯片不一致：原批跑 ${original || "—"}，当前 ${current || "—"}，请使用与原批跑相同的芯片`;
  }

  function openCaseRetest(runId, caseIds, arches, after, allCases = false, filterPayload = null, filteredCount = null) {
    if (!requireLogin("请先登录后再操作")) return;
    if (!allCases && !filterPayload && !caseIds.length) { alert("请先勾选要复跑的用例"); return; }
    const requiredArch = Array.isArray(arches) && arches.length === 1 ? arches[0] : "";
    const dlg = el("dialog", { class: "testdev-dialog" });
    const body = el("div", {}, el("p", { class: "muted" }, "加载执行环境…"));
    const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
    const cancel = el("button", { type: "button", onclick: () => dlg.close() }, "取消");
    const confirm = el("button", { class: "primary", type: "button", disabled: "" }, "提交复跑");
    const label = el("input", { value: batchLabel(filterPayload ? "复跑筛选" : allCases ? "复跑全部" : "复测", filterPayload ? filteredCount : allCases ? null : caseIds.length), maxlength: "80", placeholder: "留空自动生成" });
    const footer = el("div", { class: "toolbar" }, confirm, cancel);
    dlg.append(el("h2", {}, filterPayload ? "复跑筛选结果" : allCases ? "复跑全部用例" : "复跑选中用例"), body, error, footer);
    dlg.addEventListener("close", () => dlg.remove());
    document.body.append(dlg);
    dlg.showModal();
    let checks = [];
    const updateAvailability = () => {
      const selected = checks.filter(x => x.input.checked);
      const arch = archFamily(requiredArch) || archFamily(selected[0]?.client.npu_arch) || "";
      for (const item of checks) {
        const mismatch = !!arch && !!item.client.npu_arch && archFamily(item.client.npu_arch) !== arch;
        const mismatchReason = mismatch ? archMismatchMessage(requiredArch || selected[0]?.client.npu_arch, item.client.npu_arch) : "";
        item.input.title = mismatchReason || item.reason || "";
        item.statusChip.textContent = mismatch ? "芯片与原批跑不一致" : item.reason || "可执行";
        item.statusChip.className = mismatch || item.reason ? "chip gray" : "chip ok";
        item.statusChip.title = mismatchReason;
        item.input.disabled = Boolean(item.blocked || mismatch || (!item.input.checked && !!selected[0] && !!arch && !!item.client.npu_arch && archFamily(item.client.npu_arch) !== arch));
      }
    };
    api("/api/clients").then(clients => {
      clients = selectableClients(clients);
      const envBox = el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, ["选择", "环境名称", "芯片", "AFX版本", "Agent 状态", "状态"].map(t => el("th", {}, t)))),
        el("tbody", {}, clients.map(c => {
          const reason = clientUnavailableReason(c);
          const input = el("input", { type: "checkbox", value: c.machine_id, disabled: reason ? "" : null, "aria-label": "选择环境 " + (c.display_name || c.machine_id) });
          const statusChip = reason ? el("span", { class: "chip gray" }, reason) : el("span", { class: "chip ok" }, "可执行");
          checks.push({ client: c, input, blocked: Boolean(reason), reason, statusChip });
          input.addEventListener("change", updateAvailability);
          return el("tr", {}, el("td", {}, input),
            el("td", {}, el("strong", {}, c.display_name || c.hostname || c.machine_id), el("div", { class: "muted small mono" }, c.machine_id)),
            el("td", {}, archLabel(c.npu_arch)), el("td", {}, c.afx_version || "—"),
            el("td", {}, agentStatusChip(c)),
            el("td", {}, statusChip));
        }))));
      updateAvailability();
      const targetText = filterPayload
        ? `当前筛选命中的 ${fmt(filteredCount ?? 0)} 个用例`
        : allCases ? "本次批跑关联的全部用例" : `${fmt(caseIds.length)} 个用例`;
      body.replaceChildren(
        el("p", {}, `将复跑${targetText}（新建复测批次，不修改原结果）；${requiredArch ? `复跑环境芯片系列需与原始批跑一致（A2/A3 系列内可混用）（${archLabel(requiredArch)}）。` : "不能同时选择不同芯片版本的环境。"}`),
        envBox,
        el("label", {}, "复跑名称", label));
      confirm.disabled = false;
    }).catch(err => body.replaceChildren(errorBox(err)));
    confirm.addEventListener("click", async () => {
      error.hidden = true; error.textContent = "";
      const selected = checks.filter(x => x.input.checked);
      if (!selected.length) { error.textContent = "请至少选择一个执行环境"; error.hidden = false; return; }
      const unavailable = selected.find(x => x.blocked);
      if (unavailable) { error.textContent = clientUnavailableReason(unavailable.client); error.hidden = false; return; }
      if (new Set(selected.map(x => archFamily(x.client.npu_arch)).filter(Boolean)).size > 1) {
        error.textContent = "不能同时选择不同芯片版本的环境"; error.hidden = false; return;
      }
      if (requiredArch && selected.some(x => x.client.npu_arch && archFamily(x.client.npu_arch) !== archFamily(requiredArch))) {
        error.textContent = "复跑环境芯片系列需与原始批跑一致（A2/A3 系列内可混用）"; error.hidden = false; return;
      }
      confirm.disabled = true;
      try {
        const payload = {
          request_key: rkey(), run_ids: [runId],
          environments: selected.map(x => x.client.machine_id), label: label.value.trim(),
        };
        if (filterPayload) Object.assign(payload, filterPayload);
        else if (!allCases) payload.case_ids = [...caseIds];
        const result = await api("/api/testdev/runs/retest", { method: "POST", body: payload });
        dlg.close();
        after?.(result);
      } catch (err) {
        error.replaceChildren(errorBox(err)); error.hidden = false;
        confirm.disabled = false;
      }
    });
  }

  function openRunDetail(runId) {
    const target = "runs?run=" + runId;
    if (location.hash.replace(/^#/, "") === target) {
      closeDrawer();
      void render();
    } else {
      go("runs", { run: runId });
    }
  }

  function openBatchRetest() {
    if (!requireLogin("请先登录后再操作")) return;
    if (!state.selectedRuns.size) { alert("请先勾选要复测的批跑记录"); return; }
    const dlg = el("dialog", { class: "testdev-dialog" });
    const body = el("div", {}, el("p", { class: "muted" }, "加载执行环境…"));
    const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
    const cancel = el("button", { type: "button", onclick: () => dlg.close() }, "取消");
    const confirm = el("button", { class: "primary", type: "button", disabled: "" }, "提交复测");
    const label = el("input", { value: batchLabel("复测") + `-${state.selectedRuns.size}批`, maxlength: "80", placeholder: "留空自动生成" });
    const footer = el("div", { class: "toolbar" }, confirm, cancel);
    dlg.append(el("h2", {}, "批量复测"), body, error, footer);
    dlg.addEventListener("close", () => dlg.remove());
    document.body.append(dlg);
    dlg.showModal();
    const sourceArches = new Set();
    for (const runId of state.selectedRuns) {
      for (const arch of state.runMeta.get(runId)?.npu_arches || []) sourceArches.add(arch);
    }
    const requiredArch = sourceArches.size === 1 ? [...sourceArches][0] : "";
    if (sourceArches.size > 1) {
      error.textContent = "所选批跑记录的执行芯片型号不一致，无法一起复测";
      error.hidden = false;
      confirm.disabled = true;
    }
    let checks = [];
    const updateAvailability = () => {
      const selected = checks.filter(x => x.input.checked);
      const arch = archFamily(requiredArch) || archFamily(selected[0]?.client.npu_arch) || "";
      for (const item of checks) {
        const mismatch = !!arch && !!item.client.npu_arch && archFamily(item.client.npu_arch) !== arch;
        const mismatchReason = mismatch ? archMismatchMessage(requiredArch || selected[0]?.client.npu_arch, item.client.npu_arch) : "";
        item.input.title = mismatchReason || item.reason || "";
        item.statusChip.textContent = mismatch ? "芯片与原批跑不一致" : item.reason || "可执行";
        item.statusChip.className = mismatch || item.reason ? "chip gray" : "chip ok";
        item.statusChip.title = mismatchReason;
        item.input.disabled = Boolean(item.blocked || mismatch || (!item.input.checked && !!selected[0] && !!arch && !!item.client.npu_arch && archFamily(item.client.npu_arch) !== arch));
      }
    };
    api("/api/clients").then(clients => {
      clients = selectableClients(clients);
      const envBox = el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, ["选择", "环境名称", "芯片", "AFX版本", "Agent 状态", "状态"].map(t => el("th", {}, t)))),
        el("tbody", {}, clients.map(c => {
          const reason = clientUnavailableReason(c);
          const input = el("input", { type: "checkbox", value: c.machine_id, disabled: reason ? "" : null, "aria-label": "选择环境 " + (c.display_name || c.machine_id) });
          const statusChip = reason ? el("span", { class: "chip gray" }, reason) : el("span", { class: "chip ok" }, "可执行");
          checks.push({ client: c, input, blocked: Boolean(reason), reason, statusChip });
          input.addEventListener("change", updateAvailability);
          return el("tr", {},
            el("td", {}, input),
            el("td", {}, el("strong", {}, c.display_name || c.hostname || c.machine_id), el("div", { class: "muted small mono" }, c.machine_id)),
            el("td", {}, archLabel(c.npu_arch)),
            el("td", {}, c.afx_version || "—"),
            el("td", {}, agentStatusChip(c)),
            el("td", {}, statusChip));
        }))));
      updateAvailability();
      body.replaceChildren(
        el("p", {}, `将复测所选 ${state.selectedRuns.size} 条批跑记录中的用例；${requiredArch ? `复测环境芯片型号必须与原始批跑一致（${archLabel(requiredArch)}）。` : "不能同时选择不同芯片版本的环境。"}`),
        envBox,
        el("label", {}, "复测名称", label));
      confirm.disabled = sourceArches.size > 1;
    }).catch(err => body.replaceChildren(errorBox(err)));
    confirm.addEventListener("click", async () => {
      error.hidden = true; error.textContent = "";
      const selected = checks.filter(x => x.input.checked);
      if (!selected.length) { error.textContent = "请至少选择一个执行环境"; error.hidden = false; return; }
      const unavailable = selected.find(x => x.blocked);
      if (unavailable) { error.textContent = clientUnavailableReason(unavailable.client); error.hidden = false; return; }
      if (new Set(selected.map(x => archFamily(x.client.npu_arch)).filter(Boolean)).size > 1) {
        error.textContent = "不能同时选择不同芯片版本的环境"; error.hidden = false; return;
      }
      if (requiredArch && selected.some(x => x.client.npu_arch && archFamily(x.client.npu_arch) !== archFamily(requiredArch))) {
        error.textContent = "复测环境芯片型号必须与原始批跑一致"; error.hidden = false; return;
      }
      confirm.disabled = true;
      try {
        const result = await api("/api/testdev/runs/retest", { method: "POST", body: {
          request_key: rkey(), run_ids: [...state.selectedRuns], environments: selected.map(x => x.client.machine_id), label: label.value.trim(),
        } });
        dlg.close();
        state.selectedRuns.clear();
        state.sub = "batch";
        state.detailRun = result.run?.run_id ?? null;
        state.runPage = 1;
        renderToolbar();
        draw();
      } catch (err) {
        error.replaceChildren(errorBox(err)); error.hidden = false;
        confirm.disabled = false;
      }
    });
  }
  function draw() {
    syncCancelButton();
    view.replaceChildren();
    if (state.sub === "batch") {
      if (state.detailRun) drawRunDetail(state.detailRun);
      else loadBatchList();
    } else {
      loadCaseExecutionList();
    }
  }

  function envLabel(machineId, clients) {
    const client = clients.find(c => c.machine_id === machineId);
    return client?.display_name || client?.hostname || machineId;
  }

  function openEnvDetail(run) {
    openDrawer(
      el("h2", {}, "执行环境详情"),
      el("p", { class: "muted" }, `批次：${run.label || `批次 ${run.run_id}`}`),
      environmentStatsTable(run.environment_stats),
    );
  }

  async function stopRun(runId, reload = () => loadBatchList()) {
    if (!requireLogin("请先登录后再操作")) return;
    if (!confirm("确定取消该批跑并终止未完成任务吗？已完成的结果会保留。")) return;
    try {
      await api(`/api/testdev/runs/${runId}/stop`, { method: "POST", body: { request_key: rkey() } });
      if (state.detailRun === runId) draw();
      else reload();
    } catch (err) { alert(err.message); }
  }

  async function retryTask(taskId, reload = () => draw()) {
    if (!requireLogin("请先登录后再操作")) return;
    if (!confirm("确定重试该用例吗？会清除原结果并重新加入待执行队列，失败后会自动重新分析。")) return;
    try {
      await api(`/api/testdev/tasks/${taskId}/retry`, { method: "POST", body: { request_key: rkey() } });
      reload();
    } catch (err) { alert(err.message); }
  }

  async function retryTasks(runId, taskIds, filters, count, reload) {
    if (!requireLogin("请先登录后再操作")) return;
    const target = filters ? `当前筛选命中的 ${fmt(count ?? 0)} 个用例` : `${fmt(taskIds.length)} 个用例`;
    if (!confirm(`确定批量重试${target}吗？会覆盖原结果并重新加入待执行队列，失败后会自动重新分析。`)) return;
    const body = { request_key: rkey() };
    if (filters) Object.assign(body, filters);
    else body.task_ids = [...taskIds];
    try {
      const result = await api(`/api/testdev/runs/${runId}/retry`, { method: "POST", body });
      if (result?.skipped) alert(`已重试 ${fmt(result.retried)} 个，跳过 ${fmt(result.skipped)} 个（仅完成/已取消任务可重试）`);
      reload();
    } catch (err) { alert(err.message); }
  }

  async function stopSelectedRuns() {
    const runIds = [...state.selectedRuns].filter(runId => {
      const run = state.runMeta.get(runId);
      return run && (run.status === "pending" || run.status === "running");
    });
    if (!runIds.length) { alert("请先勾选要取消的批跑记录"); return; }
    if (!confirm(`确定取消所选 ${runIds.length} 条批跑记录并终止未完成任务吗？已完成的结果会保留。`)) return;
    let failed = 0;
    for (const runId of runIds) {
      try {
        await api(`/api/testdev/runs/${runId}/stop`, { method: "POST", body: { request_key: rkey() } });
      } catch (err) { failed += 1; }
    }
    state.selectedRuns.clear();
    renderToolbar();
    await loadBatchList();
    if (failed) alert(`有 ${failed} 条批跑取消失败`);
  }

  function openResumeDialog(runIds, presetEnvs, reload) {
    if (!requireLogin("请先登录后再操作")) return;
    const dlg = el("dialog", { class: "testdev-dialog" });
    const body = el("div", { class: "muted" }, "加载执行环境…");
    const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
    const cancel = el("button", { type: "button", onclick: () => dlg.close() }, "取消");
    const confirm = el("button", { class: "primary", type: "button", disabled: "" }, "继续执行");
    dlg.append(el("h2", {}, "继续执行批跑"),
      el("p", { class: "muted small" }, `将重新排队 ${runIds.length} 条批跑的未完成用例；可以选择新的执行环境。`),
      body, error, el("div", { class: "toolbar" }, confirm, cancel));
    dlg.addEventListener("close", () => dlg.remove());
    document.body.append(dlg);
    dlg.showModal();
    let inputs = [];
    const selectedEnvironments = () => {
      const selected = inputs.filter(item => item.input.checked).map(item => item.client);
      if (!selected.length) throw new Error("请至少选择一个执行环境");
      const unavailable = selected.find(c => clientUnavailableReason(c));
      if (unavailable) throw new Error(clientUnavailableReason(unavailable));
      const arches = new Set(selected.map(c => c.npu_arch || "").filter(Boolean));
      if (arches.size > 1) throw new Error("不能同时选择不同芯片版本的环境");
      return selected.map(c => c.machine_id);
    };
    api("/api/clients").then(clients => {
      clients = selectableClients(clients);
      const box = el("fieldset", { class: "td-env-field" }, el("legend", {}, "执行环境（可多选，至少选择一个，且芯片版本需一致）"));
      inputs = [];
      const updateAvailability = () => {
        const selected = inputs.filter(item => item.input.checked);
        const arch = selected[0]?.client.npu_arch || "";
        for (const item of inputs) {
          const mismatch = !item.input.checked && !!arch && !!item.client.npu_arch && item.client.npu_arch !== arch;
          item.input.disabled = Boolean(item.blocked || mismatch);
        }
      };
      for (const client of clients || []) {
        const reason = clientUnavailableReason(client);
        const input = el("input", { type: "checkbox", name: "td-resume-env", value: client.machine_id, disabled: reason ? "" : null });
        input.checked = !reason && (presetEnvs || []).includes(client.machine_id);
        const blocked = Boolean(reason);
        inputs.push({ input, client, blocked });
        input.addEventListener("change", updateAvailability);
        box.append(el("label", { class: "td-env-option" + (blocked ? " unavailable" : "") },
          input, " ", el("strong", {}, client.display_name || client.hostname || client.machine_id),
          el("small", { class: "muted" }, ` ${client.machine_id} · ${client.npu_arch || "—"} · AFX ${client.afx_version || "—"}`),
          el("span", { style: { marginLeft: "6px" } }, agentStatusChip(client)),
          reason ? el("span", { class: "chip gray", style: { marginLeft: "6px" } }, reason) : null));
      }
      updateAvailability();
      if (!(clients || []).some(c => !clientUnavailableReason(c))) {
        box.append(el("p", { class: "muted small" }, "当前没有可执行用例的环境；请确认客户端在线、已升级并启动用例执行。"));
      }
      body.replaceChildren(box);
      confirm.disabled = false;
    }).catch(err => body.replaceChildren(errorBox(err)));
    confirm.addEventListener("click", async () => {
      error.hidden = true; error.textContent = "";
      let environments;
      try { environments = selectedEnvironments(); }
      catch (err) { error.textContent = err.message; error.hidden = false; return; }
      confirm.disabled = true;
      try {
        for (const runId of runIds) {
          await api(`/api/testdev/runs/${runId}/resume`, {
            method: "POST", body: { request_key: rkey(), environments },
          });
        }
        dlg.close();
        state.selectedRuns.clear();
        renderToolbar();
        if (state.detailRun && runIds.includes(state.detailRun)) draw();
        else reload();
      } catch (err) {
        error.textContent = err.message || String(err); error.hidden = false; confirm.disabled = false;
      }
    });
  }

  function resumeRun(runId, reload = () => loadBatchList(), run = null) {
    if (!requireLogin("请先登录后再操作")) return;
    const preset = Array.isArray(run?.environments) ? run.environments : [];
    openResumeDialog([runId], preset, reload);
  }

  function resumeSelectedRuns() {
    const runs = [...state.selectedRuns].map(runId => state.runMeta.get(runId)).filter(run => run && run.status === "cancelled");
    if (!runs.length) { alert("请先勾选已取消的批跑记录"); return; }
    const runIds = runs.map(run => run.run_id);
    const sets = runs.map(run => new Set(Array.isArray(run.environments) ? run.environments : []));
    const preset = [...sets[0]].filter(id => sets.every(set => set.has(id)));
    openResumeDialog(runIds, preset, () => loadBatchList());
  }

  async function loadBatchList() {
    view.replaceChildren(el("div", {}, el("div", { class: "muted" }, "加载中…")));
    try {
      const [data, clientsRaw, retestRuns] = await Promise.all([
        api(`/api/testdev/runs?page=${state.batchPage}&limit=${state.batchLimit}&scope=${state.scope}`),
        api("/api/clients").catch(() => []),
        api(`/api/testdev/runs?limit=200&scope=${state.scope}&run_kind=retest`).catch(() => ({ runs: [] })),
      ]);
      const clients = selectableClients(clientsRaw);
      state.retestRunsBySource = new Map();
      for (const retestRun of retestRuns.runs || []) {
        let sources = retestRun.source_run_ids || [];
        if (typeof sources === "string") { try { sources = JSON.parse(sources); } catch { sources = []; } }
        for (const sourceId of sources) {
          if (!state.retestRunsBySource.has(sourceId)) state.retestRunsBySource.set(sourceId, []);
          state.retestRunsBySource.get(sourceId).push(retestRun);
        }
      }
      state.runMeta = new Map(data.runs.map(run => [run.run_id, run]));
      const cancelable = run => run.status === "pending" || run.status === "running";
      const resumable = run => run.status === "cancelled";
      const selectable = run => cancelable(run) || resumable(run);
      const selectableIds = new Set(data.runs.filter(selectable).map(run => run.run_id));
      for (const runId of [...state.selectedRuns]) {
        if (!selectableIds.has(runId)) state.selectedRuns.delete(runId);
      }
      const rowBoxes = new Map();
      const selectAllBox = el("input", { type: "checkbox", "aria-label": "全选可操作批跑" });
      const syncSelection = () => {
        const selectableList = [...selectableIds];
        const selectedSelectable = selectableList.filter(runId => state.selectedRuns.has(runId)).length;
        selectAllBox.disabled = selectableList.length === 0;
        selectAllBox.checked = selectableList.length > 0 && selectedSelectable === selectableList.length;
        selectAllBox.indeterminate = selectedSelectable > 0 && selectedSelectable < selectableList.length;
        syncCancelButton();
      };
      selectAllBox.addEventListener("change", () => {
        for (const runId of selectableIds) {
          if (selectAllBox.checked) state.selectedRuns.add(runId); else state.selectedRuns.delete(runId);
        }
        for (const [runId, box] of rowBoxes) box.checked = state.selectedRuns.has(runId);
        syncSelection();
      });
      const rows = data.runs.map(run => {
        const envs = Array.isArray(run.environments) ? run.environments : [];
        const canCancel = cancelable(run);
        const canResume = resumable(run);
        const box = el("input", {
          type: "checkbox",
          "aria-label": "选择批跑 " + (run.label || run.run_id),
          disabled: canCancel || canResume ? null : "",
          title: canCancel ? "选择后可取消批跑" : canResume ? "选择后可继续执行批跑" : "已完成批跑不可操作",
        });
        box.checked = (canCancel || canResume) && state.selectedRuns.has(run.run_id);
        if (canCancel || canResume) {
          rowBoxes.set(run.run_id, box);
          box.addEventListener("change", () => {
            if (box.checked) state.selectedRuns.add(run.run_id); else state.selectedRuns.delete(run.run_id);
            syncSelection();
          });
        }
        return el("tr", {},
          el("td", {}, box),
          el("td", {},
            el("button", { class: "run-link", type: "button", title: `#${run.run_id} · ${run.label || "未命名批次"}`, onclick: () => openRunDetail(run.run_id) },
              `#${run.run_id} · ${run.label || "未命名批次"}`)),
          el("td", {},
            envs.length ? el("button", { class: "mini-btn", type: "button", onclick: () => openEnvDetail(run) }, "查看详情") : "—"),
          el("td", {}, (run.npu_arches || []).length ? run.npu_arches.map(archLabel).join("、") : "—"),
          el("td", {}, fmt(run.task_total)),
          el("td", {}, fmt((run.passed || 0) + (run.failed || 0))),
          el("td", {}, fmt(run.passed)),
          el("td", {}, fmt(run.failed)),
          el("td", {}, failureBreakdown(run)),
          el("td", {}, fmt(run.pending)),
          el("td", {}, runStatusChip(run, clients)),
          el("td", { class: "small" }, time(run.created_at)),
          el("td", {},
            (() => {
              const linked = state.retestRunsBySource.get(run.run_id) || [];
              if (!linked.length) return "—";
              const latest = Math.max(...linked.map(r => r.created_at || 0));
              return el("button", { class: "retest-records-link", type: "button",
                title: `查看复跑记录：共 ${fmt(linked.length)} 条，最近 ${time(latest)}`,
                onclick: () => openRetestRecords(run.run_id) },
                el("span", { class: "retest-records-action" }, "查看"),
                el("span", { class: "retest-records-count" }, `${fmt(linked.length)} 条`),
                el("span", { class: "retest-records-time" }, shortTime(latest)),
                el("span", { class: "retest-records-arrow", "aria-hidden": "true" }, "›"));
            })(),
          ),
          el("td", {}, canCancel
            ? el("button", { class: "mini-btn danger", type: "button", onclick: () => stopRun(run.run_id) }, "取消批跑")
            : canResume
              ? el("button", { class: "mini-btn", type: "button", onclick: () => resumeRun(run.run_id, () => loadBatchList(), run) }, "继续执行批跑")
              : "—"));
      });
      syncSelection();
      view.replaceChildren(el("div", {},
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, [el("th", {}, selectAllBox), ...["批次", "执行环境", "执行NPU型号", "执行数量", "已完成", "成功数量", "失败数量", "失败类型", "待执行", "状态", "批跑时间", "复跑记录", "操作"].map(t => el("th", {}, t))])),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "14", class: "empty" }, "暂无批跑记录"))]))),
        pagerBar({ page: data.page, limit: state.batchLimit, total: data.total, onPage: next => { state.batchPage = next; loadBatchList(); }, onLimit: next => { state.batchLimit = next; state.batchPage = 1; loadBatchList(); } })));
      updateRetestBtn();
    } catch (err) { view.replaceChildren(el("div", {}, errorBox(err))); }
  }

  async function drawRunDetail(runId) {
    view.replaceChildren(el("div", {}, el("div", { class: "muted" }, "加载中…")));
    try {
      const taskQuery = new URLSearchParams({ page: String(state.runPage), limit: String(state.detailLimit) });
      if (state.runFilters.q) taskQuery.set("q", state.runFilters.q);
      if (state.runFilters.outcome.length) taskQuery.set("outcome", state.runFilters.outcome.join(","));
      if (state.runFilters.failure_type.length) taskQuery.set("failure_type", state.runFilters.failure_type.join(","));
      if (state.runFilters.analysis_status.length) taskQuery.set("analysis_status", state.runFilters.analysis_status.join(","));
      if (state.runFilters.reason) taskQuery.set("reason", state.runFilters.reason);
      if (state.runFilters.issue) taskQuery.set("issue", state.runFilters.issue);
      if (state.runSort) taskQuery.set("sort", state.runSort);
      const [detail, clientsRaw, agent] = await Promise.all([
        api(`/api/testdev/runs/${runId}?${taskQuery}`),
        api("/api/clients").catch(() => []),
        api(`/api/agent-analysis/runs/${runId}`).catch(() => null),
      ]);
      const clients = selectableClients(clientsRaw);
      const findingsByCase = new Map((agent?.findings || []).map(finding => [finding.case_key, finding]));
      const analysesByCase = new Map((agent?.analyses || []).map(item => [item.case_key, item]));
      const issueByCase = issuesByCaseMap(agent);
      if (detailSelectionRun !== runId) {
        detailSelectionRun = runId;
        detailSelection = new Set();
        detailTaskSelection = new Set();
      }
      const selectedCases = detailSelection;
      const selectedTasks = detailTaskSelection;
      const tasks = detail.tasks;
      const totalTasks = detail.task_total;
      const totalPages = Math.max(1, Math.ceil(totalTasks / state.detailLimit));
      const activeRun = detail.run.status === "pending" || detail.run.status === "running";
      const resumableRun = detail.run.status === "cancelled";
      const retestAll = el("button", { class: "primary", type: "button", onclick: () => openCaseRetest(runId, [], detail.run.npu_arches || [], result => {
        if (result?.run?.run_id) openRunDetail(result.run.run_id);
      }, true) }, "复跑全部用例");
      const retestSelected = el("button", { class: "primary", type: "button", disabled: "", onclick: () => openCaseRetest(runId, [...selectedCases], detail.run.npu_arches || [], result => {
        selectedCases.clear(); selectedTasks.clear();
        if (result?.run?.run_id) openRunDetail(result.run.run_id);
      }) }, "复跑选中");
      const retrySelected = el("button", { class: "primary", type: "button", disabled: "", onclick: () => retryTasks(runId, [...selectedTasks], null, null, () => {
        selectedCases.clear(); selectedTasks.clear(); draw();
      }) }, "重试选中");
      const updateSelection = () => {
        retestSelected.disabled = selectedCases.size === 0;
        retestSelected.textContent = selectedCases.size ? `复跑选中（${selectedCases.size}）` : "复跑选中";
        retrySelected.disabled = selectedTasks.size === 0;
        retrySelected.textContent = selectedTasks.size ? `重试选中（${selectedTasks.size}）` : "重试选中";
      };
      const pageCaseIds = tasks.map(task => task.case_id);
      const rowBoxes = new Map();
      const selectAllBox = el("input", { type: "checkbox", "aria-label": "全选当前页用例" });
      const syncSelectAll = () => {
        const selected = pageCaseIds.filter(id => selectedCases.has(id)).length;
        selectAllBox.checked = pageCaseIds.length > 0 && selected === pageCaseIds.length;
        selectAllBox.indeterminate = selected > 0 && selected < pageCaseIds.length;
      };
      selectAllBox.addEventListener("change", () => {
        for (const task of tasks) {
          if (selectAllBox.checked) { selectedCases.add(task.case_id); selectedTasks.add(task.task_id); }
          else { selectedCases.delete(task.case_id); selectedTasks.delete(task.task_id); }
          const box = rowBoxes.get(task.case_id);
          if (box) box.checked = selectAllBox.checked;
        }
        updateSelection(); syncSelectAll();
      });
      const rows = tasks.map(task => {
        const box = el("input", { type: "checkbox", "aria-label": "选择用例 " + task.case_path.split("/").pop() });
        box.checked = selectedCases.has(task.case_id);
        rowBoxes.set(task.case_id, box);
        box.addEventListener("change", () => {
          if (box.checked) { selectedCases.add(task.case_id); selectedTasks.add(task.task_id); }
          else { selectedCases.delete(task.case_id); selectedTasks.delete(task.task_id); }
          updateSelection(); syncSelectAll();
        });
        return el("tr", {},
          el("td", {}, box),
          el("td", { title: task.case_path }, caseSourceButton(task, () => draw()), el("div", { class: "muted small" }, task.source_commit.slice(0, 12))),
          el("td", {}, frameworkChip(task.framework)),
          el("td", {}, el("span", { class: "chip " + testdevTaskStatus(task)[1] }, testdevTaskStatus(task)[0])),
          el("td", {}, task.result === "pass" ? "—" : failureTypeChip(task.failure_type)),
          el("td", {}, agentRootCauseCell(task, findingsByCase.get(`M:testdev:${task.case_id}`), analysesByCase.get(`M:testdev:${task.case_id}`))),
          el("td", {}, issueByCase.has(`M:testdev:${task.case_id}`) ? issueLink(issueByCase.get(`M:testdev:${task.case_id}`)) : "—"),
          el("td", {}, task.claimed_by ? envLabel(task.claimed_by, clients) : "—"),
          executionTimeCell(task),
          el("td", {}, el("div", { class: "toolbar", style: { margin: 0 } },
            task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadText(`${runId}-${task.task_id}.log`, task.log || "") }, "下载日志") : null,
            task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadPlog(task.task_id, `${runId}-${task.task_id}`) }, "下载Plog") : null,
            task.status === "done" || task.status === "cancelled" ? el("button", { class: "mini-btn", type: "button", onclick: () => retryTask(task.task_id, () => draw()) }, "重试") : null)));
      });
      updateSelection(); syncSelectAll();
      const envs = Array.isArray(detail.run.environments) ? detail.run.environments : [];
      const envStats = detail.run.environment_stats || [];
      const envIssue = runEnvironmentIssue(detail.run, clients);
      const syncRunFilterUrl = () => {
        const raw = location.hash.replace(/^#/, "");
        const query = new URLSearchParams(raw.includes("?") ? raw.slice(raw.indexOf("?") + 1) : "");
        if (state.runFilters.q) query.set("q", state.runFilters.q); else query.delete("q");
        if (state.runFilters.outcome.length) query.set("outcome", state.runFilters.outcome.join(",")); else query.delete("outcome");
        if (state.runFilters.failure_type.length) query.set("failure_type", state.runFilters.failure_type.join(",")); else query.delete("failure_type");
        if (state.runFilters.analysis_status.length) query.set("analysis_status", state.runFilters.analysis_status.join(",")); else query.delete("analysis_status");
        if (state.runFilters.reason) query.set("reason", state.runFilters.reason); else query.delete("reason");
        if (state.runFilters.issue) query.set("issue", state.runFilters.issue); else query.delete("issue");
        if (state.runPage > 1) query.set("page", String(state.runPage)); else query.delete("page");
        if (state.runSort && state.runSort !== "time_desc") query.set("sort", state.runSort); else query.delete("sort");
        if (state.detailLimit && state.detailLimit !== 20) query.set("limit", String(state.detailLimit)); else query.delete("limit");
        const text = query.toString();
        history.replaceState(null, "", "#runs" + (text ? "?" + text : ""));
      };
      const applyRunFilters = (keepPanelOpen = false) => {
        state.runPage = 1;
        syncRunFilterUrl();
        state.runFilterOpen = keepPanelOpen;
        draw();
      };
      const filterOpen = state.runFilterOpen;
      state.runFilterOpen = false;
      const { filterBar, hasFilters: hasRunFilters } = createRunFilterBar({
        filters: state.runFilters, onChange: applyRunFilters, initialOpen: filterOpen,
      });
      const retestFiltered = el("button", { class: "primary", type: "button", disabled: hasRunFilters() && detail.task_total > 0 ? null : "", onclick: () => openCaseRetest(runId, [], detail.run.npu_arches || [], result => {
        if (result?.run?.run_id) openRunDetail(result.run.run_id);
      }, false, runFilterPayload(state.runFilters), detail.task_total) }, hasRunFilters() ? `复跑筛选结果（${fmt(detail.task_total)}）` : "复跑筛选结果");
      const retryFiltered = el("button", { class: "primary", type: "button", disabled: hasRunFilters() && detail.task_total > 0 ? null : "", onclick: () => retryTasks(runId, null, runFilterPayload(state.runFilters), detail.task_total, () => {
        selectedCases.clear(); selectedTasks.clear(); draw();
      }) }, hasRunFilters() ? `重试筛选结果（${fmt(detail.task_total)}）` : "重试筛选结果");
      view.replaceChildren(el("div", {},
        envIssue ? el("div", { class: "error-box", role: "alert" }, `环境异常：${envIssue.detail}`) : null,
        el("div", { class: "bar" }, el("button", { type: "button", onclick: () => {
          state.detailRun = null; state.runPage = 1; state.runFilterOpen = false;
          state.runFilters = { q: "", outcome: [], failure_type: [], analysis_status: [], reason: "", issue: "" };
          if (location.hash === "#runs") draw(); else go("runs");
        } }, "← 返回批跑记录"),
          activeRun ? el("button", { class: "mini-btn danger", type: "button", onclick: () => stopRun(runId) }, "取消批跑") : null,
          resumableRun ? el("button", { class: "mini-btn", type: "button", onclick: () => resumeRun(runId, () => loadBatchList(), detail.run) }, "继续执行批跑") : null),
        el("p", { class: "muted" }, `批次：${detail.run.label || "未命名批次"}　批跑时间：${time(detail.run.created_at)}　完成时间：${time(detail.run.finished_at)}　状态：`, runStatusChip(detail.run, clients)),
        el("div", { class: "toolbar" }, agentAnalysisChip(detail.run.agent_analysis),
          el("span", { class: "small muted" }, `失败 ${fmt(detail.run.agent_analysis?.failed_cases)} · 已完成分析 ${fmt(detail.run.agent_analysis?.analysis_succeeded)} · 待分析 ${fmt(detail.run.agent_analysis?.analysis_pending)} · 已取消分析 ${fmt(detail.run.agent_analysis?.analysis_cancelled)} · 聚类 ${fmt(detail.run.agent_analysis?.cluster_count)}`),
          groupedIssueSummary(detail.run.agent_analysis),
          el("button", { class: "mini-btn", type: "button", onclick: () => openAgentAnalysis(runId) }, "查看 Agent 分析"),
          (detail.run.agent_analysis?.analysis_pending || 0) > 0 ? el("button", { class: "mini-btn danger", type: "button", onclick: () => cancelRunAnalysis(runId, () => draw()) }, `取消剩余分析（${fmt(detail.run.agent_analysis.analysis_pending)}）`) : null),
        envStats.length ? el("div", {}, el("h3", { class: "section-label" }, "各环境执行情况"),
          environmentStatsTable(envStats)) : null,
        el("div", { class: "section-row" }, el("h3", { class: "section-label" }, "逐用例执行记录"),
          el("div", { class: "toolbar", style: { margin: 0 } }, retestAll, retestSelected, retestFiltered, retrySelected, retryFiltered)),
        el("div", { class: "small muted", style: { marginBottom: "6px" } }, "说明：复跑会新建复测批次，不修改当前批次原结果；重试会在当前批次原地重跑并覆盖原结果。"),
        filterBar,
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, [el("th", {}, selectAllBox), ...["用例 / 快照", "框架", "执行结果", "失败类型", "Agent 分析根因", "关联问题", "执行机器"].map(t => el("th", {}, t)),
            el("th", {}, el("button", { type: "button", title: "点击按执行时间排序", style: { background: "none", border: "none", padding: 0, font: "inherit", color: "inherit", cursor: "pointer" }, onclick: () => { state.runSort = state.runSort === "time_desc" ? "time_asc" : "time_desc"; state.runPage = 1; syncRunFilterUrl(); draw(); } }, `执行时间${state.runSort === "time_asc" ? " ↑" : state.runSort === "time_desc" ? " ↓" : ""}`)),
            el("th", {}, "操作")])),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "10", class: "empty" }, hasRunFilters() ? "暂无匹配任务" : "暂无任务"))]))),
        pagerBar({ page: detail.page, limit: state.detailLimit, total: totalTasks,
          onPage: next => { state.runPage = next; syncRunFilterUrl(); draw(); },
          onLimit: next => { state.detailLimit = next; state.runPage = 1; syncRunFilterUrl(); draw(); } }),
      ));
    } catch (err) { view.replaceChildren(el("div", {}, errorBox(err))); }
  }

  function openRetestRecords(sourceRunId) {
    const content = el("div", { class: "muted" }, "加载中…");
    openDrawer(el("h2", {}, "复跑记录"), el("p", { class: "muted small" }, "该批跑记录产生的复跑批次"), content);
    let linkedPage = 1, linkedLimit = 20;
    api(`/api/testdev/runs?limit=200&scope=${state.scope}&run_kind=retest`).then(data => {
      const linked = (data.runs || []).filter(r => {
        let sources = r.source_run_ids || [];
        if (typeof sources === "string") { try { sources = JSON.parse(sources); } catch { sources = []; } }
        return sources.includes(sourceRunId);
      });
      const render = () => {
        const totalPages = Math.max(1, Math.ceil(linked.length / linkedLimit));
        const currentPage = Math.min(linkedPage, totalPages);
        const visible = linked.slice((currentPage - 1) * linkedLimit, currentPage * linkedLimit);
        const rows = visible.map(r => {
          const pending = r.pending || 0;
          return el("tr", {},
          el("td", { class: "small" }, time(r.created_at)),
          el("td", {}, el("strong", { class: "mono small" }, r.label || `复测批次 ${r.run_id}`)),
          el("td", {}, "批跑复测"),
          el("td", {}, fmt(r.task_total || 0)),
          el("td", {}, fmt(r.passed || 0)),
          el("td", {}, fmt(r.failed || 0)),
          el("td", {}, failureBreakdown(r)),
          el("td", {}, fmt(pending)),
          el("td", {}, el("span", { class: "chip " + (r.status === "done" ? "ok" : r.status === "cancelled" ? "gray" : "info") }, r.status === "done" ? "已完成" : r.status === "cancelled" ? "已停止" : "执行中")),
          el("td", { class: "small" }, r.created_by || "—"),
          el("td", {}, el("button", { class: "mini-btn", type: "button", onclick: () => openRetestRunDetail(r.run_id, sourceRunId) }, "查看详情"),
            pending > 0 ? el("button", { class: "mini-btn", type: "button", style: { marginLeft: "4px" }, onclick: () => stopRun(r.run_id, () => openRetestRecords(sourceRunId)) }, "停止复测") : null),
          );
        });
        content.replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["复测时间", "复测批次", "类型", "用例数", "成功", "失败", "失败类型", "待执行", "状态", "创建人", "操作"].map(t => el("th", {}, t)))),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "11", class: "empty" }, "暂无复跑记录"))]))),
          pagerBar({ page: currentPage, limit: linkedLimit, total: linked.length,
            onPage: next => { linkedPage = next; render(); },
            onLimit: next => { linkedLimit = next; linkedPage = 1; render(); } }));
      };
      render();
    }).catch(err => content.replaceChildren(errorBox(err)));
  }

  function openRetestRunDetail(runId, sourceRunId) {
    const content = el("div", { class: "muted" }, "加载中…");
    openDrawer(
      el("div", { class: "bar" }, el("button", { type: "button", onclick: () => openRetestRecords(sourceRunId) }, "← 返回复跑记录")),
      el("h2", {}, "复跑详情"),
      content);
    let page = 1, limit = 20, filterOpen = false;
    const filters = { q: "", outcome: [], failure_type: [], analysis_status: [], reason: "", issue: "" };
    const selectedCases = new Set();
    const selectedTasks = new Set();
    const load = async (nextPage = page) => {
      content.replaceChildren(el("div", { class: "muted" }, "加载中…"));
      try {
        const taskQuery = new URLSearchParams({ page: String(nextPage), limit: String(limit) });
        if (filters.q) taskQuery.set("q", filters.q);
        if (filters.outcome.length) taskQuery.set("outcome", filters.outcome.join(","));
        if (filters.failure_type.length) taskQuery.set("failure_type", filters.failure_type.join(","));
        if (filters.analysis_status.length) taskQuery.set("analysis_status", filters.analysis_status.join(","));
        if (filters.reason) taskQuery.set("reason", filters.reason);
        if (filters.issue) taskQuery.set("issue", filters.issue);
        if (state.runSort) taskQuery.set("sort", state.runSort);
        const [detail, clientsRaw, agent] = await Promise.all([
          api(`/api/testdev/runs/${runId}?${taskQuery}`),
          api("/api/clients").catch(() => []),
          api(`/api/agent-analysis/runs/${runId}`).catch(() => null),
        ]);
        const clients = selectableClients(clientsRaw);
        const findingsByCase = new Map((agent?.findings || []).map(finding => [finding.case_key, finding]));
        const analysesByCase = new Map((agent?.analyses || []).map(item => [item.case_key, item]));
        const issueByCase = issuesByCaseMap(agent);
        page = detail.page || nextPage;
        const totalPages = Math.max(1, Math.ceil(detail.task_total / limit));
        const retestAll = el("button", { class: "primary", type: "button", onclick: () => openCaseRetest(sourceRunId || runId, [], detail.run.npu_arches || [], result => {
          selectedCases.clear(); selectedTasks.clear();
          if (result?.run?.run_id) openRunDetail(result.run.run_id);
        }, true) }, "复跑全部用例");
        const retestSelected = el("button", { class: "primary", type: "button", disabled: "", onclick: () => openCaseRetest(runId, [...selectedCases], detail.run.npu_arches || [], result => {
          selectedCases.clear(); selectedTasks.clear();
          if (result?.run?.run_id) openRunDetail(result.run.run_id);
        }) }, "复跑选中");
        const retrySelected = el("button", { class: "primary", type: "button", disabled: "", onclick: () => retryTasks(runId, [...selectedTasks], null, null, () => {
          selectedCases.clear(); selectedTasks.clear(); load(page);
        }) }, "重试选中");
        const updateSelection = () => {
          retestSelected.disabled = selectedCases.size === 0;
          retestSelected.textContent = selectedCases.size ? `复跑选中（${selectedCases.size}）` : "复跑选中";
          retrySelected.disabled = selectedTasks.size === 0;
          retrySelected.textContent = selectedTasks.size ? `重试选中（${selectedTasks.size}）` : "重试选中";
        };
        const pageCaseIds = detail.tasks.map(task => task.case_id);
        const rowBoxes = new Map();
        const selectAllBox = el("input", { type: "checkbox", "aria-label": "全选当前页用例" });
        const syncSelectAll = () => {
          const selected = pageCaseIds.filter(id => selectedCases.has(id)).length;
          selectAllBox.checked = pageCaseIds.length > 0 && selected === pageCaseIds.length;
          selectAllBox.indeterminate = selected > 0 && selected < pageCaseIds.length;
        };
        selectAllBox.addEventListener("change", () => {
          for (const task of detail.tasks) {
            if (selectAllBox.checked) { selectedCases.add(task.case_id); selectedTasks.add(task.task_id); }
            else { selectedCases.delete(task.case_id); selectedTasks.delete(task.task_id); }
            const box = rowBoxes.get(task.case_id);
            if (box) box.checked = selectAllBox.checked;
          }
          updateSelection(); syncSelectAll();
        });
        const rows = detail.tasks.map(task => {
          const box = el("input", { type: "checkbox", "aria-label": "选择用例 " + task.case_path.split("/").pop() });
          box.checked = selectedCases.has(task.case_id);
          rowBoxes.set(task.case_id, box);
          box.addEventListener("change", () => {
            if (box.checked) { selectedCases.add(task.case_id); selectedTasks.add(task.task_id); }
            else { selectedCases.delete(task.case_id); selectedTasks.delete(task.task_id); }
            updateSelection(); syncSelectAll();
          });
          return el("tr", {},
            el("td", {}, box),
            el("td", { title: task.case_path }, caseSourceButton(task, () => load(page)), el("div", { class: "muted small" }, task.source_commit.slice(0, 12))),
            el("td", {}, frameworkChip(task.framework)),
            el("td", {}, el("span", { class: "chip " + testdevTaskStatus(task)[1] }, testdevTaskStatus(task)[0])),
            el("td", {}, task.result === "pass" ? "—" : failureTypeChip(task.failure_type)),
            el("td", {}, agentRootCauseCell(task, findingsByCase.get(`M:testdev:${task.case_id}`), analysesByCase.get(`M:testdev:${task.case_id}`))),
            el("td", {}, issueByCase.has(`M:testdev:${task.case_id}`) ? issueLink(issueByCase.get(`M:testdev:${task.case_id}`)) : "—"),
            el("td", {}, task.claimed_by ? envLabel(task.claimed_by, clients) : "—"),
            executionTimeCell(task),
            el("td", {}, el("div", { class: "toolbar", style: { margin: 0 } },
              task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadText(`${runId}-${task.task_id}.log`, task.log || "") }, "下载日志") : null,
              task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadPlog(task.task_id, `${runId}-${task.task_id}`) }, "下载Plog") : null,
              task.status === "done" || task.status === "cancelled" ? el("button", { class: "mini-btn", type: "button", onclick: () => retryTask(task.task_id, () => load(page)) }, "重试") : null)));
        });
        updateSelection(); syncSelectAll();
        const envStats = detail.run.environment_stats || [];
        const applyRetestFilters = (keepPanelOpen = false) => {
          page = 1;
          filterOpen = keepPanelOpen;
          load(1);
        };
        const opened = filterOpen;
        filterOpen = false;
        const { filterBar, hasFilters } = createRunFilterBar({
          filters, onChange: applyRetestFilters, initialOpen: opened,
        });
        const retestFiltered = el("button", { class: "primary", type: "button", disabled: hasFilters() && detail.task_total > 0 ? null : "", onclick: () => openCaseRetest(runId, [], detail.run.npu_arches || [], result => {
          selectedCases.clear(); selectedTasks.clear();
          if (result?.run?.run_id) openRunDetail(result.run.run_id);
        }, false, runFilterPayload(filters), detail.task_total) }, hasFilters() ? `复跑筛选结果（${fmt(detail.task_total)}）` : "复跑筛选结果");
        const retryFiltered = el("button", { class: "primary", type: "button", disabled: hasFilters() && detail.task_total > 0 ? null : "", onclick: () => retryTasks(runId, null, runFilterPayload(filters), detail.task_total, () => {
          selectedCases.clear(); selectedTasks.clear(); load(page);
        }) }, hasFilters() ? `重试筛选结果（${fmt(detail.task_total)}）` : "重试筛选结果");
        content.replaceChildren(
          el("p", { class: "muted" }, `批次：${detail.run.label || "未命名批次"}　批跑时间：${time(detail.run.created_at)}　完成时间：${time(detail.run.finished_at)}　状态：`, runStatusChip(detail.run, clients)),
          el("div", { class: "toolbar" }, agentAnalysisChip(detail.run.agent_analysis),
            el("span", { class: "small muted" }, `失败 ${fmt(detail.run.agent_analysis?.failed_cases)} · 已完成分析 ${fmt(detail.run.agent_analysis?.analysis_succeeded)} · 待分析 ${fmt(detail.run.agent_analysis?.analysis_pending)} · 已取消分析 ${fmt(detail.run.agent_analysis?.analysis_cancelled)} · 聚类 ${fmt(detail.run.agent_analysis?.cluster_count)}`),
            groupedIssueSummary(detail.run.agent_analysis),
            el("button", { class: "mini-btn", type: "button", onclick: () => openAgentAnalysis(runId) }, "查看 Agent 分析"),
            (detail.run.agent_analysis?.analysis_pending || 0) > 0 ? el("button", { class: "mini-btn danger", type: "button", onclick: () => cancelRunAnalysis(runId, () => load(page)) }, `取消剩余分析（${fmt(detail.run.agent_analysis.analysis_pending)}）`) : null),
          envStats.length ? el("div", {}, el("h3", { class: "section-label" }, "各环境执行情况"), environmentStatsTable(envStats)) : null,
          el("div", { class: "section-row" }, el("h3", { class: "section-label" }, "逐用例执行记录"),
            el("div", { class: "toolbar", style: { margin: 0 } }, retestAll, retestSelected, retestFiltered, retrySelected, retryFiltered)),
          el("div", { class: "small muted", style: { marginBottom: "6px" } }, "说明：复跑会新建复测批次，不修改当前批次原结果；重试会在当前批次原地重跑并覆盖原结果。"),
          filterBar,
          el("div", { class: "table-wrap" }, el("table", { class: "grid" },
            el("thead", {}, el("tr", {}, [el("th", {}, selectAllBox), ...["用例 / 快照", "框架", "执行结果", "失败类型", "Agent 分析根因", "关联问题", "执行机器"].map(t => el("th", {}, t)),
            el("th", {}, el("button", { type: "button", title: "点击按执行时间排序", style: { background: "none", border: "none", padding: 0, font: "inherit", color: "inherit", cursor: "pointer" }, onclick: () => { state.runSort = state.runSort === "time_desc" ? "time_asc" : "time_desc"; load(1); } }, `执行时间${state.runSort === "time_asc" ? " ↑" : state.runSort === "time_desc" ? " ↓" : ""}`)),
            el("th", {}, "操作")])),
            el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "10", class: "empty" }, hasFilters() ? "暂无匹配任务" : "暂无任务"))]))),
          pagerBar({ page, limit, total: detail.task_total,
            onPage: next => load(next),
            onLimit: next => { limit = next; page = 1; load(1); } }));
      } catch (err) { content.replaceChildren(errorBox(err)); }
    };
    void load(1);
  }

  function retestTaskResult(task) {
    if (task.status === "pending") return ["待执行", "gray"];
    if (task.status === "leased") return ["执行中", "info"];
    if (task.status === "cancelled") return ["已取消", "gray"];
    if (task.result === "pass") return ["成功", "ok"];
    if (task.result === "fail") return ["失败", "warn"];
    if (task.result === "skip") return ["跳过", "gray"];
    if (task.result === "invalid" || task.status === "invalid") return ["无效", "warn"];
    return [task.result || task.status || "—", "gray"];
  }

  function openRetestRecordDetail(record, back) {
    const isRound = record.kind === "issue";
    const content = el("div");
    let page = 1, limit = 20;
    const title = isRound ? `${record.issue_id} · 第 ${record.round_no} 轮` : `复测批次 ${record.batch}`;
    openDrawer(
      el("div", { class: "bar" }, el("button", { type: "button", onclick: back }, "← 返回复测记录")),
      el("h2", {}, "复测详情"),
      el("p", { class: "muted small" }, `${title} · ${time(record.created_at)}`),
      content);
    const load = async (nextPage = 1) => {
      content.replaceChildren(el("div", { class: "muted" }, "加载中…"));
      try {
        const data = isRound
          ? await api(`/api/issues/${encodeURIComponent(record.issue_id)}/rounds/${record.round_no}/tasks?page=${nextPage}&limit=${limit}`)
          : await api(`/api/retests/batch/${encodeURIComponent(record.batch)}?page=${nextPage}&limit=${limit}&requested_by=${encodeURIComponent(record.requested_by || "")}`);
        page = data.page || nextPage;
        const tasks = isRound ? data.tasks : data.items;
        const total = isRound ? data.total : data.tasks;
        const pages = isRound ? data.total_pages : data.pages;
        const rows = (tasks || []).map(task => {
          const [text, cls] = retestTaskResult(task);
          return el("tr", {},
            el("td", { class: "mono small", title: task.case_key }, task.case_key || task.external_ref || "—"),
            el("td", {}, task.backend || "—"),
            el("td", {}, task.npu_arch || "—"),
            el("td", {}, el("span", { class: "chip " + cls }, text)),
            el("td", { class: "small" }, task.detail || "—"),
            el("td", { class: "small" }, task.assigned_user || "—"));
        });
        content.replaceChildren(
          el("div", { class: "table-wrap" }, el("table", { class: "grid" },
            el("thead", {}, el("tr", {}, ["用例", "后端", "芯片", "结果", "详情", "执行用户"].map(t => el("th", {}, t)))),
            el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "6", class: "empty" }, "暂无任务"))]))),
          pagerBar({ page, limit, total: total || 0,
            onPage: next => load(next),
            onLimit: next => { limit = next; page = 1; load(1); } }));
      } catch (err) { content.replaceChildren(errorBox(err)); }
    };
    load(1);
  }

  async function loadCaseExecutionList() {
    view.replaceChildren(el("div", {}, el("div", { class: "muted" }, "加载中…")));
    try {
      const data = await api(`/api/testdev/task-records?scope=${state.scope}&page=${state.casePage}&limit=${state.caseLimit}${state.caseSort ? "&sort=" + encodeURIComponent(state.caseSort) : ""}`);
      const rows = data.cases.map(task => el("tr", {},
        el("td", { title: task.case_path }, caseSourceButton(task, () => draw())),
        el("td", {},
          el("button", { class: "run-link", type: "button", onclick: () => openRunDetail(task.run_id) }, task.run_label || `批次 ${task.run_id}`),
          ),
        el("td", {}, frameworkChip(task.framework)),
        el("td", {}, el("span", { class: "chip " + testdevTaskStatus(task)[1] }, testdevTaskStatus(task)[0])),
        el("td", {}, task.result === "pass" ? "—" : failureTypeChip(task.failure_type)),
        el("td", {}, task.issue_id ? issueLink(task.issue_id) : "—"),
        executionTimeCell(task),
        el("td", {}, task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadText(`${task.run_id}-${task.task_id}.log`, task.log || "") }, "下载日志") : null,
          task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadPlog(task.task_id, `${task.run_id}-${task.task_id}`) }, "下载Plog") : null),
        el("td", { class: "small" }, time(task.run_created_at)),
      ));
      view.replaceChildren(el("div", {},
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, [...["用例 / 快照", "批跑执行名称 / 编号", "框架", "执行结果", "失败类型", "关联问题"].map(t => el("th", {}, t)),
            el("th", {}, el("button", { type: "button", title: "点击按执行时间排序", style: { background: "none", border: "none", padding: 0, font: "inherit", color: "inherit", cursor: "pointer" }, onclick: () => { state.caseSort = state.caseSort === "time_desc" ? "time_asc" : "time_desc"; state.casePage = 1; draw(); } }, `执行时间${state.caseSort === "time_asc" ? " ↑" : state.caseSort === "time_desc" ? " ↓" : ""}`)),
            ...["操作", "批跑时间"].map(t => el("th", {}, t))])),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "9", class: "empty" }, "暂无用例执行记录"))]))),
        pagerBar({ page: data.page, limit: state.caseLimit, total: data.total,
          onPage: next => { state.casePage = next; draw(); },
          onLimit: next => { state.caseLimit = next; state.casePage = 1; draw(); } }),
      ));
    } catch (err) { view.replaceChildren(el("div", {}, errorBox(err))); }
  }

  renderTabs();
  renderToolbar();
  draw();
};
