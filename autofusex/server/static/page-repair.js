"use strict";
// 修复闭环: issue list with a subway-style status track, and the issue detail drawer.
import { el, api, qs, rkey, time, label, fmt, archLabel, STATUS_LABEL, errorBox } from "./core.js";
import { select, paginatedList, statusChip } from "./widgets.js";
import { PAGES, go } from "./router.js";
import { sourceFilterQuery, DEFAULT_BACKENDS, TREATMENTS, REPAIR_DEFAULT_RESULTS, REPAIR_DEFAULT_STATUSES } from "./result-filter.js";
import { isAdmin, me, requireLogin } from "./auth.js";
import { openDrawer, closeDrawer } from "./ui.js";
import { retestDrawer } from "./page-discovery.js";

import { reportPanel, assignmentEditor, membershipHistory, operationHistory, retryableMutation, eventHistory, mergeEditor } from "./issue-actions.js";

import {issueClassification, accuracyReason, treatmentChip, issueSummary} from "./issue-summary.js";
import { caseTable, roundTaskStatus, roundTaskDetail } from "./round-tasks.js";
import { openCaseDrawer } from "./page-case.js";

const STATIONS = [["claimed", "领取"], ["verifying", "验证"], ["regressing", "回归"], ["summarizing", "总结"], ["resolved", "关闭"]];
let issueDrawerStack = [];
let issueDrawerCurrent = null;
function openRelatedIssue(issueId) {
  return issueDrawer(issueId, { push: true });
}
function similarLink(issue) {
  return issue.similar_to ? el("a", { href: "#", class: "chip warn", onclick: e => {
    e.preventDefault(); openRelatedIssue(issue.similar_to);
  } }, "与问题 " + issue.similar_to + " 相似") : null;
}

let issueRootCausePopover = null;
let issueRootCauseHideTimer = null;
let issueRootCauseTrigger = null;

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); return true; }
  } catch {}
  const area = document.createElement("textarea");
  area.value = text; area.style.position = "fixed"; area.style.opacity = "0";
  document.body.append(area); area.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch {}
  area.remove();
  return ok;
}

function hideIssueRootCausePopover() {
  clearTimeout(issueRootCauseHideTimer);
  issueRootCauseHideTimer = null;
  if (issueRootCauseTrigger) issueRootCauseTrigger.removeAttribute("aria-describedby");
  issueRootCauseTrigger = null;
  if (issueRootCausePopover) issueRootCausePopover.hidden = true;
}

function scheduleHideIssueRootCausePopover() {
  clearTimeout(issueRootCauseHideTimer);
  issueRootCauseHideTimer = setTimeout(hideIssueRootCausePopover, 120);
}

function showIssueRootCausePopover(trigger, title, rootCause, category) {
  clearTimeout(issueRootCauseHideTimer);
  issueRootCauseHideTimer = null;
  if (!issueRootCausePopover) {
    issueRootCausePopover = el("div", { class: "issue-root-cause-popover", id: "issue-root-cause-tooltip", role: "tooltip" });
    issueRootCausePopover.addEventListener("pointerenter", () => {
      clearTimeout(issueRootCauseHideTimer);
      issueRootCauseHideTimer = null;
    });
    issueRootCausePopover.addEventListener("pointerleave", scheduleHideIssueRootCausePopover);
    window.addEventListener("scroll", event => {
      if (!issueRootCausePopover || issueRootCausePopover.hidden) return;
      if (event.target && issueRootCausePopover.contains?.(event.target)) return;
      hideIssueRootCausePopover();
    }, true);
    document.body.append(issueRootCausePopover);
  }
  const copy = el("button", { class: "mini-btn", type: "button", "aria-label": "复制问题根因",
    onclick: async event => {
      event?.stopPropagation?.();
      const ok = await copyText(rootCause);
      copy.textContent = ok ? "已复制" : "复制失败";
      setTimeout(() => { copy.textContent = "复制"; }, 1200);
    } }, "复制");
  issueRootCausePopover.replaceChildren(
    title && title !== rootCause ? el("div", { class: "issue-root-cause-popover-title" }, title) : null,
    category ? el("div", { class: "small muted" }, category) : null,
    el("div", { class: "issue-root-cause-popover-text" }, rootCause),
    el("div", { class: "issue-root-cause-popover-actions" }, copy));
  issueRootCausePopover.hidden = false;
  issueRootCauseTrigger = trigger;
  trigger.setAttribute("aria-describedby", "issue-root-cause-tooltip");
  const bounds = trigger.getBoundingClientRect();
  const tip = issueRootCausePopover.getBoundingClientRect();
  const left = Math.max(8, Math.min(bounds.left, innerWidth - tip.width - 8));
  let top = bounds.bottom + 8;
  if (top + tip.height > innerHeight - 8) top = Math.max(8, bounds.top - tip.height - 8);
  issueRootCausePopover.style.left = left + "px";
  issueRootCausePopover.style.top = top + "px";
}

function issueRootCauseCell(issue) {
  const title = String(issue.title || "").trim();
  const detail = String(issue.log_summary || "").trim();
  const rootCause = detail || title;
  if (!title && !rootCause) return "—";
  const rootCauseLink = el("a", {
    href: "#", class: "run-link issue-root-cause-link",
    onclick: event => {
      event.preventDefault();
      hideIssueRootCausePopover();
      issueDrawer(issue.issue_id);
    },
  }, title || rootCause);
  const trigger = el("div", { class: "issue-root-cause", tabindex: "0", "aria-label": `问题根因：${rootCause || title}` },
    rootCauseLink,
    issue.primary_category ? el("div", { class: "muted small" }, issue.primary_category) : null);
  if (rootCause) {
    trigger.addEventListener("pointerenter", () => showIssueRootCausePopover(trigger, title, rootCause, issue.primary_category));
    trigger.addEventListener("pointerleave", scheduleHideIssueRootCausePopover);
    trigger.addEventListener("focus", () => showIssueRootCausePopover(trigger, title, rootCause, issue.primary_category));
    trigger.addEventListener("blur", scheduleHideIssueRootCausePopover);
  }
  return trigger;
}
function issueCell(issue) {
  return el("td", { class: "issue-cell" },
    el("a", { href: "#", class: "issue-summary-link", "aria-label": `查看问题 ${issue.issue_id} 详情`,
      onclick: e => { e.preventDefault(); issueDrawer(issue.issue_id); } },
      issueSummary(issue)));
}
function subway(issue) {
  const index = { open: -1, claimed: 0, verifying: 1, regressing: 2, summarizing: 3, resolved: 4, closed: 4 }[issue.status];
  const lastRound = (issue.rounds || [])[issue.rounds ? issue.rounds.length - 1 : 0];
  const bounced = issue.status === "claimed" && issue.round_no > 0;
  const box = el("div", { class: "subway", title: STATUS_LABEL[issue.status] + (bounced ? `（第 ${issue.round_no} 轮未通过，退回修复）` : "") });
  STATIONS.forEach(([key, text], i) => {
    if (i) box.append(el("div", { class: "line" + (i <= index ? " done" : "") }));
    let cls = i < index ? "done" : i === index ? (issue.status === "resolved" || issue.status === "closed" ? "done" : "now") : "";
    if (bounced && i === 1) cls = "back";
    box.append(el("div", { class: "st " + cls }, el("div", { class: "dot" }), text));
  });
  void lastRound;
  return box;
}
const REPAIR_TYPE_LABEL = { function: "功能失败", accuracy: "精度失败", performance: "性能失败", case_issue: "用例问题", framework: "框架问题" };

function openFullRegressionFlow(selectedIssues = []) {
  const body = el("div");
  const error = el("div", { role: "alert" });
  const status = el("p", { class: "muted small", role: "status" });
  openDrawer(el("h2", {}, "全量回归"), body, status, error);
  body.replaceChildren(el("p", { class: "muted" }, "加载执行环境…"));
  api("/api/ops/summary?scope=all").then(data => {
    const clients = (data.clients || []).filter(c => c.online);
    if (!clients.length) { body.replaceChildren(el("div", { class: "muted" }, "暂无在线执行环境，无法进行全量回归。")); return; }
    const checks = clients.map(c => {
      const input = el("input", { type: "checkbox", value: String(c.client_id) });
      return { client: c, input };
    });
    const envBox = el("div", {}, checks.map(({ client: c, input }) => el("label", { style: { display: "block", margin: "6px 0" } },
      input, " ", el("strong", {}, c.display_name || c.machine_id || ("环境 " + c.client_id)),
      el("span", { class: "muted small" }, ` · ${c.machine_id || "—"} · ${c.npu_arch || "—"} · AFX ${c.afx_version || "—"}`))));
    const next = el("button", { class: "primary", type: "button" }, "下一步");
    next.addEventListener("click", () => {
      error.replaceChildren();
      const selected = checks.filter(x => x.input.checked).map(x => x.client);
      if (!selected.length) { error.replaceChildren(el("span", { class: "dialog-error" }, "请至少选择一个回归环境")); return; }
      showConfirm(selected);
    });
    body.replaceChildren(
      el("p", { class: "muted small" }, selectedIssues.length ? `已选择 ${selectedIssues.length} 个问题，将复测所选问题关联的用例。` : "未勾选问题，将复测全部未关闭问题关联的用例。"),
      el("p", { class: "muted small" }, "选择用于全量回归的执行环境（可多选）。"),
      envBox,
      el("div", { class: "toolbar", style: { marginTop: "12px" } }, next));
  }).catch(err => body.replaceChildren(errorBox(err)));

  function showConfirm(selected) {
    error.replaceChildren();
    const existing = el("input", { type: "radio", name: "full-regression-package-mode", value: "existing", checked: "" });
    const latest = el("input", { type: "radio", name: "full-regression-package-mode", value: "latest" });
    const mode = () => latest.checked ? "latest" : "existing";
    const back = el("button", { type: "button" }, "返回");
    const confirm = el("button", { class: "primary", type: "button" }, "确认回归");
    back.addEventListener("click", () => openFullRegressionFlow(selectedIssues));
    confirm.addEventListener("click", async () => {
      confirm.disabled = true; back.disabled = true; error.replaceChildren();
      const ids = selected.map(c => c.client_id);
      const names = selected.map(c => c.display_name || c.machine_id || ("环境 " + c.client_id)).join("、");
      const issue_ids = selectedIssues.length ? selectedIssues : null;
      try {
        if (mode() === "latest") {
          status.textContent = "正在提交主线回归任务…";
          const result = await api("/api/regression/full", { method: "POST", body: {
            request_key: rkey(), client_ids: ids, issue_ids, update_packages: true } });
          status.textContent = "";
          body.replaceChildren(
            el("p", {}, `已提交主线回归任务（${(result.mainline_runs || []).length} 个环境）。`),
            el("p", { class: "muted small" }, "环境将安装最新 ops、toolkit、torch_npu 包，完成后自动执行问题关联用例并更新最新主线验证情况。"),
            el("p", { class: "muted small" }, "环境：" + names),
            el("div", { class: "toolbar" }, el("button", { class: "primary", type: "button", onclick: () => { closeDrawer(); go("repair", { scope: "all" }); } }, "查看问题处理")));
          return;
        }
        status.textContent = "正在提交用例复测…";
        const result = await api("/api/regression/full", { method: "POST", body: {
          request_key: rkey(), client_ids: ids, issue_ids, update_packages: false } });
        status.textContent = "";
        body.replaceChildren(
          el("p", {}, `已使用环境现有包提交全量回归（${names}）。`),
          el("p", { class: "muted small" }, `回归用例 ${fmt(result.cases)} 个，首批复测任务 ${fmt(result.tasks)} 个。`),
          el("div", { class: "toolbar" },
            result.testdev_run_id ? el("button", { class: "primary", type: "button", onclick: () => { closeDrawer(); go("runs", { run: result.testdev_run_id }); } }, "查看批跑记录") : null,
            el("button", { class: "primary", type: "button", onclick: () => { closeDrawer(); go("discovery", { sub: "retests" }); } }, "查看复测记录")));
      } catch (err) {
        status.textContent = "";
        error.replaceChildren(errorBox(err));
        confirm.disabled = false; back.disabled = false;
      }
    });
    body.replaceChildren(
      el("p", {}, "选择回归使用的包版本："),
      el("label", { class: "login-field" }, existing, " 使用当前环境现有包"),
      el("label", { class: "login-field" }, latest, " 安装最新包（ops、toolkit、torch_npu）"),
      el("p", { class: "muted small" }, "环境：" + selected.map(c => c.display_name || c.machine_id || ("环境 " + c.client_id)).join("、")),
      el("p", { class: "muted small" }, selectedIssues.length ? `回归范围：所选 ${selectedIssues.length} 个问题关联的用例` : "回归范围：全部未关闭问题关联的用例"),
      el("div", { class: "toolbar", style: { marginTop: "12px" } }, confirm, back));
  }
}

function openLatestRetestDetail(issue) {
  const r = issue.latest_retest;
  if (!r) return;
  const rows = [
    ["问题编号", issue.issue_id],
    ["用例", r.case_key],
    ["结果", r.result === "pass" ? "通过" : "未通过"],
    ["执行后端", label(r.backend)],
    ["芯片", archLabel(r.npu_arch)],
    ["功能状态", r.function_status || "—"],
    ["失败阶段", r.fail_stage || "—"],
    ["精度状态", r.accuracy_status || "—"],
    ["执行时间", time(r.created_at)],
  ];
  openDrawer(
    el("h2", {}, "最新复测结果"),
    el("div", { class: "table-wrap" }, el("table", { class: "grid" },
      el("tbody", {}, rows.map(([k, v]) => el("tr", {}, el("th", {}, k), el("td", {}, v)))))),
    el("h3", { class: "section-label" }, "日志摘要"),
    el("pre", { class: "log" }, r.log_summary || "—"),
    el("div", { class: "toolbar" }, el("button", { class: "primary", type: "button", onclick: () => openCaseDrawer(r.case_key, () => issueDrawer(issue.issue_id)) }, "查看用例详情")),
  );
}

function renderMainlineSummary(container, data) {
  const run = data && data.run;
  if (!run) { container.replaceChildren(); return; }
  const statusText = { pending_update: "等待更新环境", updating: "正在更新环境", dispatching: "正在下发用例",
    running: "回归中", done: "已完成", failed: "执行失败" }[run.status] || run.status;
  const cls = run.status === "failed" ? "bad" : run.status === "done" ? (run.failed_issues ? "warn" : "ok") : "info";
  const head = el("div", { class: "mainline-summary-head" },
    el("span", { class: "chip " + cls }, "最近主线回归：" + statusText),
    run.label ? el("span", { class: "small muted" }, run.label) : null,
    run.started_at ? el("span", { class: "small muted" }, time(run.started_at)) : null);
  if (run.status === "done") {
    head.append(
      el("span", { class: "small" }, `问题通过 ${fmt(run.passed_issues)} / 未通过 ${fmt(run.failed_issues)} / 共 ${fmt(run.total_issues)}`),
      el("span", { class: "small" }, `用例通过 ${fmt(run.passed_cases)} / 未通过 ${fmt(run.failed_cases)} / 共 ${fmt(run.total_cases)}`));
  } else if (run.error || run.message) {
    head.append(el("span", { class: "small muted" }, run.error || run.message));
  }
  const failures = (data.failures || []);
  const detail = failures.length ? el("div", { class: "mainline-summary-failures small" },
    failures.slice(0, 10).map(item => el("div", {},
      el("a", { href: "#", onclick: e => { e.preventDefault(); issueDrawer(item.issue_id); } }, `${item.issue_id} ${item.title || ""}`),
      `：通过 ${fmt(item.mainline_passed_cases)} / 未通过 ${fmt(item.mainline_failed_cases)}`,
      item.mainline_failure_reason ? ` · ${item.mainline_failure_reason}` : ""))) : null;
  container.replaceChildren(el("div", { class: "panel mainline-summary" }, head, detail));
}

PAGES.repair = async (root, params) => {
  const tokens = value => (value || "").split(",").map(v => v.trim()).filter(Boolean);
  const state = {
    scope: params.get("scope") === "all" ? "all" : "mine",
    page: Math.max(1, Number(params.get("page") || 1)),
    limit: [20, 50, 100, 200].includes(Number(params.get("limit"))) ? Number(params.get("limit")) : 20,
    filters: {
      issue_id: params.get("q") || "",
      case: params.get("current_case") || "",
      status: tokens(params.get("status")),
      mainline: tokens(params.get("mainline_status")),
      type: tokens(params.get("dimension")),
    },
    selectedIssues: new Set(),
  };
  let assignUsers = [];
  const userLabel = id => {
    if (!id) return "—";
    const user = assignUsers.find(item => item.user_id === id);
    return user?.display_name ? `${user.display_name}（${id}）` : id;
  };
  const FILTER_FIELDS = [
    { key: "issue_id", label: "问题编号", type: "text", placeholder: "输入问题编号，如 F24", maxlength: 128 },
    { key: "case", label: "当前失败用例", type: "text", placeholder: "输入用例名或 case key", maxlength: 256 },
    { key: "status", label: "问题状态", type: "enum", options: [
      { value: ["open"], label: "待修复" }, { value: ["claimed"], label: "修复中" },
      { value: ["verifying"], label: "验证中" }, { value: ["regressing"], label: "回归中" },
      { value: ["summarizing"], label: "总结中" }, { value: ["resolved", "closed"], label: "已关闭" },
    ] },
    { key: "mainline", label: "最新主线验证情况", type: "enum", options: [
      { value: ["unverified"], label: "未验证" }, { value: ["pass"], label: "通过" }, { value: ["fail"], label: "未通过" },
    ] },
    { key: "type", label: "问题类型", type: "enum", options: [
      { value: ["function"], label: "功能失败" }, { value: ["accuracy"], label: "精度失败" }, { value: ["performance"], label: "性能失败" },
      { value: ["case_issue"], label: "用例问题" }, { value: ["framework"], label: "框架问题" },
    ] },
  ];
  const syncUrl = () => {
    const query = new URLSearchParams({ scope: state.scope, page: String(state.page), limit: String(state.limit) });
    const f = state.filters;
    if (f.issue_id) query.set("q", f.issue_id);
    if (f.case) query.set("current_case", f.case);
    if (f.status.length) query.set("status", f.status.join(","));
    if (f.mainline.length) query.set("mainline_status", f.mainline.join(","));
    if (f.type.length) query.set("dimension", f.type.join(","));
    history.replaceState(null, "", "#repair?" + query.toString());
  };
  const tabs = el("nav", { class: "subtabs", role: "tablist", "aria-label": "问题处理视图" });
  const status = el("div", { class: "muted small", role: "status" });
  const filterSearch = el("input", { type: "search", readonly: true, placeholder: "点击选择筛选条件（可多选）", "aria-label": "筛选问题", autocomplete: "off", "aria-expanded": "false" });
  const filterPanel = el("div", { class: "issue-filter-panel hidden", role: "listbox" });
  const filterChips = el("div", { class: "issue-filter-chips" });
  const filterBackdrop = el("div", { class: "issue-filter-backdrop hidden", onclick: closeFilterPanel });
  const filterBox = el("div", { class: "issue-filter-box" }, filterSearch, filterBackdrop, filterPanel);
  const clearAllBtn = el("button", { type: "button", class: "mini-btn hidden", onclick: () => clearFilters() }, "清空全部");
  const filterBar = el("div", { class: "toolbar td-filter" }, filterBox, filterChips, clearAllBtn);
  let openField = null;
  function renderFilterChips() {
    const chips = [];
    const chip = (text, remove) => el("span", { class: "issue-filter-chip" }, text,
      el("button", { type: "button", class: "issue-filter-chip-x", "aria-label": "移除 " + text,
        onclick: event => { event.stopPropagation(); remove(); } }, "×"));
    const change = () => { state.page = 1; syncUrl(); load(); renderFilterChips(); };
    const removeTokens = (key, values) => { state.filters[key] = state.filters[key].filter(v => !values.includes(v)); change(); };
    if (state.filters.issue_id) chips.push(chip("问题编号：" + state.filters.issue_id, () => { state.filters.issue_id = ""; change(); }));
    if (state.filters.case) chips.push(chip("当前失败用例：" + state.filters.case, () => { state.filters.case = ""; change(); }));
    for (const field of FILTER_FIELDS) {
      if (field.type !== "enum") continue;
      const covered = new Set();
      for (const option of field.options) {
        if (option.value.every(v => state.filters[field.key].includes(v))) {
          option.value.forEach(v => covered.add(v));
          chips.push(chip(field.label + "：" + option.label, () => removeTokens(field.key, option.value)));
        }
      }
      for (const value of state.filters[field.key]) {
        if (!covered.has(value)) chips.push(chip(field.label + "：" + value, () => removeTokens(field.key, [value])));
      }
    }
    filterChips.replaceChildren(...chips);
    clearAllBtn.classList.toggle("hidden", !chips.length);
  }
  function clearFilters() {
    state.filters = { issue_id: "", case: "", status: [], mainline: [], type: [] };
    state.page = 1; syncUrl(); load(); renderFilterChips(); closeFilterPanel();
  }
  function fieldCount(field) {
    if (field.type === "text") return state.filters[field.key] ? 1 : 0;
    return FILTER_FIELDS.find(f => f.key === field.key).options.filter(option =>
      option.value.every(v => state.filters[field.key].includes(v))).length;
  }
  function renderFilterPanel() {
    filterPanel.replaceChildren();
    if (openField === null) {
      filterPanel.append(el("div", { class: "issue-filter-title" }, "选择筛选条件", el("span", { class: "issue-filter-title-spacer" }),
        el("button", { type: "button", class: "issue-filter-close", "aria-label": "关闭筛选",
          onclick: event => { event.stopPropagation(); closeFilterPanel(); } }, "×")));
      for (const field of FILTER_FIELDS) {
        const count = fieldCount(field);
        filterPanel.append(el("button", { type: "button", class: "issue-filter-option", role: "option",
          onclick: event => { event.stopPropagation(); openField = field.key; renderFilterPanel(); } },
          el("span", {}, field.label), count ? el("span", { class: "muted small" }, "已选 " + count) : null));
      }
      return;
    }
    const field = FILTER_FIELDS.find(f => f.key === openField);
    filterPanel.append(el("div", { class: "issue-filter-title" },
      el("button", { type: "button", class: "issue-filter-back", "aria-label": "返回筛选条件",
        onclick: event => { event.stopPropagation(); openField = null; renderFilterPanel(); } }, "‹"),
      el("span", {}, field.label), el("span", { class: "issue-filter-title-spacer" }),
      el("button", { type: "button", class: "issue-filter-close", "aria-label": "关闭筛选",
        onclick: event => { event.stopPropagation(); closeFilterPanel(); } }, "×")));
    if (field.type === "text") {
      const input = el("input", { type: "text", value: state.filters[field.key] || "", placeholder: field.placeholder, maxlength: field.maxlength, "aria-label": field.label });
      const apply = () => {
        state.filters[field.key] = input.value.trim();
        state.page = 1; syncUrl(); load(); renderFilterChips(); openField = null; renderFilterPanel();
      };
      input.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); apply(); } });
      filterPanel.append(el("div", { class: "issue-filter-input-row" }, input,
        el("button", { type: "button", class: "primary", onclick: event => { event.stopPropagation(); apply(); } }, "确定")));
      setTimeout(() => input.focus(), 0);
      return;
    }
    for (const option of field.options) {
      const selected = option.value.every(v => state.filters[field.key].includes(v));
      filterPanel.append(el("button", { type: "button", class: "issue-filter-option" + (selected ? " selected" : ""),
        role: "option", "aria-selected": String(selected),
        onclick: event => {
          event.stopPropagation();
          if (selected) state.filters[field.key] = state.filters[field.key].filter(v => !option.value.includes(v));
          else state.filters[field.key] = [...new Set([...state.filters[field.key], ...option.value])];
          state.page = 1; syncUrl(); load(); renderFilterChips(); openField = null; renderFilterPanel();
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
  const mainlineSummary = el("div");
  const tableBox = el("div");
  let batchBtn, claimSelectedBtn, assignBtn, transferBtn;
  let pageData = { issues: [], total: 0, page: 1 };
  let caseData = [];

  async function issueCaseKeys(issueId) {
    const keys = [];
    for (let page = 1; ; page += 1) {
      const data = await api(`/api/issues/${issueId}/cases?role=affected&limit=200&page=${page}`);
      keys.push(...(data.cases || []).map(c => c.case_key).filter(Boolean));
      if (!data.total_pages || page >= data.total_pages) break;
    }
    return [...new Set(keys)];
  }

  function showMessageDialog(message) {
    const dlg = el("dialog", { class: "testdev-dialog message-dialog" });
    const ok = el("button", { class: "primary", type: "button", onclick: () => dlg.close() }, "知道了");
    dlg.append(el("h2", {}, "提示"), el("p", {}, message),
      el("div", { class: "toolbar component-update-actions" }, ok));
    dlg.addEventListener("close", () => dlg.remove());
    document.body.append(dlg);
    dlg.showModal();
  }

  async function batchRetest() {
    if (!requireLogin("请先登录后再操作")) return;
    if (!state.selectedIssues.size) {
      showMessageDialog("请先勾选要复测的问题");
      return;
    }
    try {
      const lists = await Promise.all([...state.selectedIssues].map(issueCaseKeys));
      const keys = [...new Set(lists.flat())];
      if (!keys.length) { showMessageDialog("所选问题暂无关联用例"); return; }
      status.textContent = "";
      retestDrawer(keys, []);
    } catch (err) { status.replaceChildren(errorBox(err)); }
  }

  function renderTabs() {
    tabs.replaceChildren(
      el("button", { type: "button", role: "tab", "aria-selected": String(state.scope === "mine"), onclick: () => { if (state.scope === "mine") return; state.scope = "mine"; state.page = 1; syncUrl(); renderTabs(); load(); } }, "我负责的"),
      el("button", { type: "button", role: "tab", "aria-selected": String(state.scope === "all"), onclick: () => { if (state.scope === "all") return; state.scope = "all"; state.page = 1; syncUrl(); renderTabs(); load(); } }, "全部问题"),
    );
    filterBar.classList.remove("hidden");
    syncActionButtons();
  }

  async function claimIssue(issue, button) {
    if (!requireLogin("请先登录后再操作")) return;
    if (button.disabled) return;
    button.disabled = true;
    status.replaceChildren();
    try {
      await api("/api/issues/claim", { method: "POST", body: {
        request_key: rkey(), agent_id: "web-" + issue.issue_id.toLowerCase(), issue_id: issue.issue_id,
      } });
      await load();
      status.textContent = `已认领 ${issue.issue_id}`;
    } catch (err) {
      status.replaceChildren(errorBox(err));
      button.disabled = false;
    }
  }

  async function claimSelected() {
    if (!requireLogin("请先登录后再操作")) return;
    if (!state.selectedIssues.size) { showMessageDialog("请先勾选要认领的问题"); return; }
    status.textContent = "";
    try {
      const result = await api("/api/issues/claim-many", { method: "POST", body: {
        request_key: rkey(), issue_ids: [...state.selectedIssues],
      } });
      state.selectedIssues.clear();
      await load();
      status.textContent = `已认领 ${fmt(result.count)} 个问题` +
        (result.skipped_issue_ids?.length ? `，跳过 ${fmt(result.skipped_issue_ids.length)} 个不可认领问题` : "");
    } catch (err) { status.replaceChildren(errorBox(err)); }
  }

  function openOwnerDialog(issueIds, mode) {
    if (!requireLogin("请先登录后再操作")) return;
    if (!issueIds.length) { showMessageDialog(mode === "assign" ? "请先勾选要分配的问题" : "请先勾选要转发的问题"); return; }
    const title = mode === "assign" ? "分配问题" : "转发问题";
    const choices = mode === "transfer" ? assignUsers.filter(user => user.user_id !== me?.user_id) : assignUsers;
    if (!choices.length) { showMessageDialog(mode === "assign" ? "暂无可分配的用户" : "暂无可转发的用户"); return; }
    let selected = choices[0].user_id;
    const search = el("input", { type: "search", placeholder: "搜索责任人（用户名 / 显示名）", "aria-label": "搜索责任人", autocomplete: "off" });
    const list = el("div", { class: "owner-picker-list", role: "listbox", "aria-label": "责任人列表" });
    const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
    const confirm = el("button", { class: "primary", type: "button" }, mode === "assign" ? "确认分配" : "确认转发");
    const cancel = el("button", { type: "button", onclick: closeDrawer }, "取消");
    const renderChoices = () => {
      const query = search.value.trim().toLowerCase();
      const filtered = choices.filter(user => !query
        || user.user_id.toLowerCase().includes(query)
        || (user.display_name || "").toLowerCase().includes(query));
      if (!filtered.some(user => user.user_id === selected)) selected = filtered[0]?.user_id || "";
      list.replaceChildren(...(filtered.length ? filtered.map(user => el("button", {
        type: "button", class: "owner-picker-option" + (user.user_id === selected ? " selected" : ""),
        role: "option", "aria-selected": String(user.user_id === selected),
        onclick: () => { selected = user.user_id; renderChoices(); },
      }, el("strong", {}, user.display_name || user.user_id),
        el("span", { class: "muted small mono" }, user.user_id),
        el("span", { class: "chip gray" }, user.role === "admin" ? "管理员" : "开发"))) : [el("div", { class: "muted small" }, "未找到匹配的责任人")]));
      confirm.disabled = !selected;
    };
    search.addEventListener("input", renderChoices);
    confirm.addEventListener("click", async () => {
      if (!selected) return;
      confirm.disabled = true; error.hidden = true; error.textContent = "";
      try {
        const endpoint = mode === "assign" ? "/api/issues/assign" : "/api/issues/transfer";
        const result = await api(endpoint, { method: "POST", body: {
          request_key: rkey(), issue_ids: issueIds, user_id: selected,
        } });
        closeDrawer();
        state.selectedIssues.clear();
        await load();
        status.textContent = mode === "assign"
          ? `已分配 ${fmt(result.count)} 个问题给 ${userLabel(result.user_id)}`
          : `已转发 ${fmt(result.count)} 个问题给 ${userLabel(result.user_id)}`;
      } catch (err) {
        error.replaceChildren(errorBox(err)); error.hidden = false;
        confirm.disabled = false;
      }
    });
    renderChoices();
    openDrawer(
      el("h2", {}, title),
      el("p", { class: "muted small" }, `将 ${fmt(issueIds.length)} 个问题${mode === "assign" ? "分配给" : "转发给"}：`),
      el("label", { class: "login-field" }, "搜索责任人", search),
      list, error,
      el("div", { class: "toolbar" }, confirm, cancel));
  }

  function syncActionButtons() {
    const selectedCount = state.selectedIssues.size;
    if (batchBtn) batchBtn.textContent = selectedCount ? `批量复测（${selectedCount}）` : "批量复测";
    if (claimSelectedBtn) {
      claimSelectedBtn.classList.toggle("hidden", state.scope !== "all");
      claimSelectedBtn.textContent = selectedCount ? `批量认领（${selectedCount}）` : "批量认领";
      claimSelectedBtn.disabled = selectedCount === 0;
    }
    if (assignBtn) {
      assignBtn.classList.toggle("hidden", !(state.scope === "all" && isAdmin()));
      assignBtn.textContent = selectedCount ? `批量分配（${selectedCount}）` : "批量分配";
      assignBtn.disabled = selectedCount === 0;
    }
    if (transferBtn) {
      transferBtn.classList.toggle("hidden", state.scope !== "mine");
      transferBtn.textContent = selectedCount ? `批量转发（${selectedCount}）` : "批量转发";
      transferBtn.disabled = selectedCount === 0;
    }
  }

  function hasFilters() {
    const f = state.filters;
    return Boolean(f.issue_id || f.case || f.status.length || f.mainline.length || f.type.length);
  }

  function redraw() {
    const rows = pageData.issues.map((issue, index) => {
      const data = caseData[index] || { cases: [], total: 0 };
      const caseItems = (data.cases || []).map(item => {
        const ref = item.external_ref || "";
        const name = ref ? ref.split("/").pop() : item.case_key;
        return { key: item.case_key, label: name || item.case_key, title: ref || item.case_key };
      }).filter(item => item.key);
      const currentCount = issue.current_case_count ?? data.total ?? 0;
      const historicalCount = issue.case_count ?? 0;
      const emptyCases = currentCount === 0 && historicalCount > 0
        ? el("span", { class: "muted small", title: "最新执行已重新归类，可在问题详情查看历史关联用例" }, `当前无关联用例（历史 ${fmt(historicalCount)} 个）`)
        : el("span", { class: "muted small" }, currentCount === 0 && historicalCount === 0 ? "无" : `${fmt(currentCount)} / ${fmt(historicalCount)}`);
      const caseCell = el("td", {}, caseItems.length
        ? el("div", {}, caseItems.map(item => el("div", { class: "mono small", title: item.title }, item.label.length > 32 ? item.label.slice(0, 32) + "…" : item.label)),
          (data.total || caseItems.length) > caseItems.length ? el("div", { class: "muted small" }, `等 ${fmt(data.total)} 个用例`) : null)
        : emptyCases);
      const issueBox = el("input", { type: "checkbox", "aria-label": "选择问题 " + issue.issue_id });
      issueBox.checked = state.selectedIssues.has(issue.issue_id);
      issueBox.addEventListener("change", () => {
        if (issueBox.checked) state.selectedIssues.add(issue.issue_id); else state.selectedIssues.delete(issue.issue_id);
        redraw();
      });
      const canAssign = isAdmin() && !["closed", "resolved"].includes(issue.status) && !issue.duplicate_of;
      const canClaim = me && !issue.owner_user && issue.status === "open" && issue.treatment !== "ignore";
      const handlerCell = el("td", { title: issue.owner_user || "" }, issue.owner_user ? userLabel(issue.owner_user) : "待修复");
      const operationButtons = [];
      if (canClaim) operationButtons.push(el("button", { class: "primary claim-btn", type: "button", onclick: event => claimIssue(issue, event.currentTarget) }, "认领"));
      if (canAssign) operationButtons.push(el("button", { class: "mini-btn", type: "button", onclick: () => openOwnerDialog([issue.issue_id], "assign") }, "分配"));
      const allActionsCell = el("td", {}, operationButtons.length ? el("div", { class: "issue-row-actions" }, ...operationButtons) : "—");
      return el("tr", {},
        el("td", {}, issueBox),
        el("td", {}, el("button", { class: "run-link mono", type: "button", onclick: () => issueDrawer(issue.issue_id) }, issue.issue_id)),
        el("td", {}, el("span", { class: "chip warn" }, REPAIR_TYPE_LABEL[issue.dimension] || issue.dimension || "—")),
        el("td", {}, issueRootCauseCell(issue)),
        ...(state.scope === "mine" ? [el("td", { title: issue.previous_owner || "" }, userLabel(issue.previous_owner))] : []),
        caseCell,
        state.scope === "all" ? handlerCell : null,
        state.scope === "all" ? allActionsCell : null,
        el("td", {}, el("span", { class: "chip " + (issue.status === "open" ? "warn" : issue.status === "closed" || issue.status === "resolved" ? "ok" : "info") }, STATUS_LABEL[issue.status] || issue.status)),
        el("td", { class: "small" }, time(issue.resolved_at)),
        ...(state.scope === "mine" ? [el("td", {}, el("button", { class: "mini-btn", type: "button",
          disabled: ["closed", "resolved"].includes(issue.status) || issue.duplicate_of ? "" : null,
          onclick: () => openOwnerDialog([issue.issue_id], "transfer") }, "转发"))] : []),
        issue.latest_retest
          ? el("td", {}, el("span", { class: "chip " + (issue.latest_retest.result === "pass" ? "ok" : "warn") }, issue.latest_retest.result === "pass" ? "通过" : "未通过"),
            el("div", { class: "muted small" }, time(issue.latest_retest.created_at)),
            el("button", { class: "mini-btn", type: "button", onclick: () => openLatestRetestDetail(issue) }, "查看详情"))
          : el("td", {}, el("span", { class: "chip gray" }, "未复测")),
        (() => {
          if (issue.mainline_status === "pass") return el("td", {}, el("span", { class: "chip ok" }, "通过"), el("div", { class: "muted small" }, "验证时间：" + time(issue.mainline_at)));
          if (issue.mainline_status === "fail") {
            const reason = issue.mainline_failure_reason || "";
            return el("td", {}, el("span", { class: "chip bad" }, "未通过"),
              el("div", { class: "muted small" }, `通过 ${fmt(issue.mainline_passed_cases)} / 未通过 ${fmt(issue.mainline_failed_cases)}`),
              reason ? el("div", { class: "muted small", title: reason }, reason.length > 48 ? reason.slice(0, 48) + "…" : reason) : null,
              el("div", { class: "muted small" }, "验证时间：" + time(issue.mainline_at)));
          }
          return el("td", {}, el("span", { class: "chip warn" }, "未验证"), el("div", { class: "muted small" }, "主线包：—"), el("div", { class: "muted small" }, "验证时间：—"));
        })(),
        el("td", {}, issue.pr_url ? el("a", { href: issue.pr_url, target: "_blank", rel: "noopener noreferrer", class: "run-link" }, "查看 PR") : el("span", { class: "muted" }, "—")),
        el("td", {}, prVerificationLabel(issue.pr_verification) ? el("span", { class: "chip ok" }, prVerificationLabel(issue.pr_verification)) : el("span", { class: "muted" }, "—")),
      );
    });
    const totalPages = Math.max(1, Math.ceil(pageData.total / state.limit));
    const sizeSelect = el("select", { "aria-label": "每页条数" }, ...[20, 50, 100, 200].map(n => el("option", { value: String(n) }, `每页 ${n} 条`)));
    sizeSelect.value = String(state.limit);
    sizeSelect.addEventListener("change", () => { state.limit = Number(sizeSelect.value); state.page = 1; syncUrl(); load(); });
    const allSelected = pageData.issues.length > 0 && pageData.issues.every(issue => state.selectedIssues.has(issue.issue_id));
    const someSelected = pageData.issues.some(issue => state.selectedIssues.has(issue.issue_id));
    const selectAllBox = el("input", { type: "checkbox", "aria-label": "全选当前页问题" });
    selectAllBox.checked = allSelected;
    selectAllBox.indeterminate = someSelected && !allSelected;
    selectAllBox.addEventListener("change", () => {
      for (const issue of pageData.issues) {
        if (selectAllBox.checked) state.selectedIssues.add(issue.issue_id); else state.selectedIssues.delete(issue.issue_id);
      }
      redraw();
    });
    syncActionButtons();
    tableBox.replaceChildren(
      el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, [
          el("th", {}, selectAllBox),
          ...[ "问题编号", "问题类型", "问题根因", ...(state.scope === "mine" ? ["上一处理人"] : []), "失败用例", ...(state.scope === "all" ? ["当前处理人", "操作"] : []), "修复状态", "完成时间", ...(state.scope === "mine" ? ["操作"] : [])].map(t => el("th", { title: t === "失败用例" ? "显示当前关联用例；当前为空时显示历史累计数量" : null }, t)),
          el("th", {}, "最新复测结果"),
          el("th", { "data-tooltip": "每天会有定时任务拉取最新的主线包，对问题进行回归验证。" },
            "最新主线验证情况", el("span", { class: "th-help", "data-tooltip": "每天会有定时任务拉取最新的主线包，对问题进行回归验证。", "aria-label": "最新主线验证情况说明" }, "?")),
          el("th", {}, "关联 PR"),
          el("th", {}, "PR 验证结果"),
        ])),
        el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "13", class: "empty" }, hasFilters() ? "没有匹配的问题" : "暂无问题"))]))),
      (() => {
        const jumpInput = el("input", { type: "number", min: "1", max: String(totalPages), value: String(pageData.page), "aria-label": "跳转页码", style: { width: "64px" } });
        const jumpPage = () => { state.page = Math.min(totalPages, Math.max(1, parseInt(jumpInput.value, 10) || 1)); syncUrl(); load(); };
        jumpInput.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); jumpPage(); } });
        return el("div", { class: "toolbar td-pager" },
          el("span", { class: "muted small" }, `共 ${fmt(pageData.total)} 条，每页 ${state.limit} 条，第 ${pageData.page} / ${totalPages} 页`),
          el("span", { class: "td-spacer" }),
          sizeSelect,
          el("button", { class: "mini-btn", type: "button", disabled: pageData.page <= 1 ? "" : null, onclick: () => { state.page = Math.max(1, state.page - 1); syncUrl(); load(); } }, "上一页"),
          el("button", { class: "mini-btn", type: "button", disabled: pageData.page >= totalPages ? "" : null, onclick: () => { state.page += 1; syncUrl(); load(); } }, "下一页"),
          el("span", { class: "muted small" }, "跳至"), jumpInput, el("span", { class: "muted small" }, "页"),
          el("button", { class: "mini-btn", type: "button", onclick: jumpPage }, "跳转"));
      })(),
    );
  }

  async function load() {
    tableBox.replaceChildren(el("div", { class: "muted" }, "加载中…"));
    status.textContent = "";
    try {
      const query = { view: "rows", page: state.page, limit: state.limit, scope: "all" };
      if (state.scope === "mine" && me) query.owner = me.user_id;
      if (state.filters.issue_id) query.q = state.filters.issue_id;
      if (state.filters.case) query.current_case = state.filters.case;
      if (state.filters.status.length) query.status = state.filters.status.join(",");
      if (state.filters.mainline.length) query.mainline_status = state.filters.mainline.join(",");
      if (state.filters.type.length) query.dimension = state.filters.type.join(",");
      const countQuery = { ...query, view: "count" };
      const [issueData, countData, mainlineData, userData] = await Promise.all([
        api("/api/issues" + qs(query)),
        api("/api/issues" + qs(countQuery)),
        api("/api/issues/mainline/latest").catch(() => ({ run: null, failures: [] })),
        api("/api/retest-users").catch(() => ({ users: [] })),
      ]);
      assignUsers = userData.users || [];
      pageData = { ...issueData, total: countData.total, total_pages: countData.total_pages };
      renderMainlineSummary(mainlineSummary, mainlineData);
      caseData = await Promise.all(pageData.issues.map(issue =>
        api(`/api/issues/${issue.issue_id}/cases?role=affected&limit=3&scope=current`).catch(() => ({ cases: [], total: 0 }))));
      redraw();
    } catch (err) { tableBox.replaceChildren(errorBox(err)); }
  }

  const tabsActions = el("div", { class: "td-head-actions" },
    claimSelectedBtn = el("button", { class: "primary hidden", type: "button", disabled: "", onclick: claimSelected }, "批量认领"),
    assignBtn = el("button", { class: "primary hidden", type: "button", disabled: "", onclick: () => openOwnerDialog([...state.selectedIssues], "assign") }, "批量分配"),
    transferBtn = el("button", { class: "primary hidden", type: "button", disabled: "", onclick: () => openOwnerDialog([...state.selectedIssues], "transfer") }, "批量转发"),
    batchBtn = el("button", { class: "primary", type: "button", onclick: batchRetest }, "批量复测"));
  const tabsRow = el("div", { class: "td-tabs-row" }, tabs, tabsActions);
  root.append(
    el("div", { class: "section-head td-head td-testdev-head" },
      el("div", {}, el("h2", {}, "问题处理"))),
    mainlineSummary,
    el("div", { class: "panel td-toolbar-panel" }, tabsRow, filterBar, status, tableBox),
  );
  renderTabs();
  await load();
  const requestedIssue = params.get("issue");
  if (requestedIssue) await issueDrawer(requestedIssue);
};
function prVerificationLabel(raw) {
    if (!raw) return "";
    try {
      const v = typeof raw === "string" ? JSON.parse(raw) : raw;
      if (!v || typeof v !== "object") return "";
      if (v.all_passed && Number.isFinite(Number(v.total)) && Number(v.total) > 0) return `验证通过 ${v.passed}/${v.total}`;
      if (v.total != null) return `验证 ${v.passed ?? 0}/${v.total}`;
    } catch {}
    return "";
  }


function agentText(value) {
  if (value == null || value === "") return "";
  if (Array.isArray(value)) return value.map((item, index) => `${index + 1}. ${typeof item === "string" ? item : JSON.stringify(item)}`).join("\n");
  if (typeof value === "object") return JSON.stringify(value, null, 2);
  return String(value);
}
function agentEvidenceText(evidence) {
  return (evidence || []).map((item, index) => {
    if (typeof item === "string") return `${index + 1}. ${item}`;
    const location = item.file ? `${item.file}${item.line != null ? ":" + item.line : ""}` : "—";
    return `${index + 1}. [${item.kind || "证据"}] ${location}${item.excerpt ? "\n   " + item.excerpt : ""}${item.role ? "\n   " + item.role : ""}`;
  }).join("\n");
}
function agentClusterPanel(clusters) {
  const usable = (clusters || []).filter(cluster => cluster?.representative_finding);
  if (!usable.length) return null;
  const section = (title, text) => text ? el("div", { style: { marginTop: "8px" } },
    el("strong", { class: "small" }, title),
    el("div", { class: "small", style: { whiteSpace: "pre-wrap", marginTop: "2px" } }, text)) : null;
  const dimLabel = { function: "功能", accuracy: "精度", performance: "性能", case_issue: "用例问题", framework: "框架问题" };
  return el("div", {}, ...usable.map(cluster => {
    const finding = cluster.representative_finding;
    return el("details", { open: true, class: "agent-cluster-panel", style: { marginTop: "10px" } },
      el("summary", {}, `Agent 聚类：${cluster.title || cluster.cluster_id || "未命名"}`),
      el("p", { class: "muted small" }, `维度：${dimLabel[cluster.dimension] || cluster.dimension || "—"} · 根因家族：${cluster.root_cause_family || "—"} · 成员 ${fmt(cluster.member_count || 0)} · 置信度 ${Number(cluster.confidence || 0).toFixed(2)}`),
      section("主要算子/模块", finding.primary_op),
      section("根因链", agentText(finding.root_cause_chain)),
      section("证据", agentEvidenceText(finding.evidence)),
      section("已排除", agentText(finding.ruled_out)),
      section("缺失证据", agentText(finding.missing_evidence)),
      section("修复建议", agentText(finding.suggested_fix)),
      section("验证步骤", agentText(finding.verification_steps)));
  }));
}

export async function issueDrawer(issueId, options = {}) {
  const { push = false, back = false } = options;
  if (!back) {
    if (push) {
      if (issueDrawerCurrent && issueDrawerCurrent !== issueId) issueDrawerStack.push(issueDrawerCurrent);
    } else if (issueDrawerCurrent !== issueId) {
      issueDrawerStack = [];
    }
  }
  issueDrawerCurrent = issueId;
  const pending = el("div", { class: "empty" }, "加载中…");
  openDrawer(pending);
  const active = () => pending.isConnected && !pending.closest("#drawer").classList.contains("hidden");
  let issue;
  try {
    issue = await api("/api/issues/" + issueId + "?view=basic");
    Object.assign(issue, {rounds:[], events:[], arches:[], classifications:[], current_case_count:null});
  } catch (err) {
    if (active()) openDrawer(errorBox(err), el("button", { onclick: () => issueDrawer(issueId) }, "重试"));
    return;
  }
  if (!active()) return;
  const rounds = el("div", {class:"muted"}, "验证进度加载中…");
  const pastRounds = el("div");
  const roundHistory = el("details", {}, el("summary", {}, "历史验证与回归"), pastRounds);
  const related = el("div", {class:"kv issue-metadata-grid"}, el("div", {}, "关联信息"), el("div", {class:"muted"}, "加载中…"));
  const metadata = el("details", {class:"issue-metadata", open:true}, el("summary", {}, "问题元信息"),
    el("div", {class:"kv issue-metadata-grid"}, [
      ["类型", issue.issue_type], ["维度", {function:"功能", accuracy:"精度", performance:"性能", case_issue:"用例问题", framework:"框架问题"}[issue.dimension]],
      ["领取", issue.owner_user ? [issue.owner_user, issue.agent_id].filter(Boolean).join(" / ") : "未领取"],
      ["候选版本", issue.fix_version || "—"], ["首次后端", label(issue.backend)],
      ["主算子类别", issue.primary_category || "—"], ["处理标签", treatmentChip(issue)],
      ["代码链接", issue.fix_ref ? el("a", {href:issue.fix_ref, target:"_blank", rel:"noopener noreferrer"}, issue.fix_ref) : "—"],
      ["关联 PR", issue.pr_url ? el("a", {href:issue.pr_url, target:"_blank", rel:"noopener noreferrer"}, issue.pr_url) : "—"],
      ["PR 验证", prVerificationLabel(issue.pr_verification) || "—"],
      ["范围", issue.comparison_scope === "mlir" ? "AF-AscIR 精度通过的 AF-MLIR 问题" : "其他失败"],
      ["首次出现", time(issue.first_seen_at)],
    ].flat().map(value => el("div", {}, value))), related);
  const loadRelated = async () => {
    try {
      const full = await api("/api/issues/" + issueId + "?view=related");
      if (!related.isConnected) return;
      related.replaceChildren(...[
        ["当前 / 历史用例", fmt(full.current_case_count) + " / " + fmt(full.case_count)],
        ["失败分类", issueClassification(full)], ["涉及后端", full.backends.map(label).join(" · ") || "—"],
        ["芯片", full.arches.map(archLabel).join(", ") || "—"],
        ...(full.paired_issue_id ? [["配对问题", el("a", {href:"#", onclick:e => {e.preventDefault(); openRelatedIssue(full.paired_issue_id);}}, full.paired_issue_id)]] : []),
      ].flat().map(value => el("div", {}, value)));
      const ordered = [...full.rounds].sort((a,b) => b.round_no - a.round_no);
      rounds.replaceChildren(...(ordered.length ? [roundPanel(issueId, ordered[0], full)] : [el("p", {}, "尚未提交验证")]));
      let historyBuilt = false;
      roundHistory.addEventListener("toggle", () => {
        if (!roundHistory.open || historyBuilt) return;
        historyBuilt = true;
        pastRounds.replaceChildren(...(ordered.length > 1 ? ordered.slice(1).map(r => roundPanel(issueId, r, full)) : [el("p", {}, "暂无更早轮次")]));
      });
    } catch (err) {
      if (related.isConnected && err.name !== "AbortError") {
        related.replaceChildren(el("div", {}, "关联信息"), el("div", {}, errorBox(err), el("button", {onclick:loadRelated}, "重试")));
        rounds.replaceChildren(el("p", {}, "验证进度加载失败，请重试关联信息"));
      }
    }
  };
  const relatedNav = issueDrawerStack.length ? el("div", {class:"bar issue-related-nav"},
    el("button", {type:"button", onclick:() => { const previous = issueDrawerStack.pop(); issueDrawer(previous, {back: true}); }}, `← 返回 ${issueDrawerStack[issueDrawerStack.length - 1]}`),
    el("span", {class:"muted small"}, [...issueDrawerStack, issueId].join(" → "))) : null;
  openDrawer(relatedNav,
    el("h2", {class:"issue-detail-heading"}, issue.issue_id, " ", el("span", { class: "chip info" }, STATUS_LABEL[issue.status]), " ", similarLink(issue)), subway(issue),
    metadata,
    issue.duplicate_of ? el("p", {}, "已合并至 ", el("a", {href:"#", onclick:e => { e.preventDefault(); openRelatedIssue(issue.duplicate_of); }}, issue.duplicate_of)) : null,
    issue.dimension === "accuracy" ? el("p", {class:"small"}, accuracyReason(issue)) : null,
    issue.auto_repair_note ? el("div", { class: "small", style: { marginTop: "8px", padding: "8px 10px", border: "1px solid #efd4a8", borderRadius: "8px", background: "#fffaf1" } },
      el("strong", {}, "无法自动修复："), issue.auto_repair_note) : null,
    agentClusterPanel(issue.agent_clusters),
    issue.log_summary && !(issue.agent_clusters || []).some(cluster => cluster?.representative_finding)
      ? el("pre", { class: "log issue-error-summary" }, issue.log_summary) : null,
    isAdmin() ? el("div", {class:"toolbar"}, "处理标签", select(TREATMENTS, issue.treatment, async treatment => {
      try { await api('/api/admin/issues/' + issueId + '/treatment', {method:"POST",body:{request_key:rkey(),treatment}}); await issueDrawer(issueId); }
      catch(err) { alert(err.message); }
    })) : null, isAdmin() ? el("details", {}, el("summary", {}, "修改问题状态"), adminStatusEditor(issue)) : null,
    el("h3", {}, "当前验证与回归"), rounds,
    lazyCaseSection(issueId, "current", "当前关联用例", true, issue.pr_url),
    el("p", {class:"muted small"}, "最新执行结果包含普通执行、复测、验证和回归，按同一构图版本、后端与芯片的执行时间排序。历史记录保留当时的结果。"),
    reportPanel(issueId),
    el("h3", {}, "历史与更多信息"), roundHistory,
    membershipHistory(issueId), operationHistory(issueId),
    me ? mergeEditor(issueId, openRelatedIssue) : null,
    lazyCaseSection(issueId, "history", "历史关联用例"),
    lazyCaseSection(issueId, "regression", "回归证据"),
    eventHistory(issueId));
  void loadRelated();
}
function roundPanel(issueId, round, issue) {
  const taskPageSize = 20;
  const canOperate = () => !!issue && (isAdmin() || me?.role === 'developer') &&
    round.round_no === issue.round_no && round.outcome !== 'passed' &&
    !['closed','resolved','summarizing'].includes(issue.status);
  let canMark = canOperate();
  let currentPage = 1;
  let taskRequest = 0;
  const taskBody = el("div");
  let taskPager;
  const tasks = el("div", {class:"round-tasks", hidden:true});
  let loaded = false;
  const loadTasks = async ({refresh = false, page = currentPage} = {}) => {
    const requestNo = ++taskRequest;
    toggle.disabled = true; toggle.textContent = "加载中…";
    try {
      const request = api("/api/issues/" + issueId + "/rounds/" + round.round_no + "/tasks" +
        qs({page, limit: taskPageSize}));
      const [list, latest] = await Promise.all([request, refresh ? api("/api/issues/" + issueId + "?view=related") : null]);
      if (requestNo !== taskRequest) return;
      if (latest) {
        round = latest.rounds.find(r => r.round_no === round.round_no) || round;
        issue = latest;
        canMark = canOperate();
        heading.replaceChildren(...roundHeading());
        meta.replaceChildren(...roundMeta());
      }
      currentPage = list.page;
      const rows = list.tasks;
      const canReassign = task => (isAdmin() || me?.role === 'developer') &&
        !['closed','resolved'].includes(issue?.status) && task.detail === 'pending_issue_assignment' && task.target_issue_id;
      const actionable = task => canReassign(task) || canMark && ['done','invalid','cancelled'].includes(task.status) && (!['pass','skip'].includes(task.result) || (task.detail === 'verification_error_changed' && !task.target_issue_id));
      const extra = rows.some(task => task.case_id && actionable(task)) ? [
        ['操作', task => task.case_id && actionable(task) ? assignmentEditor(task.case_id, refreshTasks, {...task, reassign:!!canReassign(task)}) : null, 'issue-case-actions'],
      ] : [];
      taskBody.replaceChildren(rows.length ? el('div', {class:'table-wrap'}, caseTable(rows, {openCase: key => openCaseDrawer(key, () => issueDrawer(issueId)), openIssue:openRelatedIssue, extra}))
        : el('div', {class:'empty'}, '暂无任务'));
      if (rows.length) {
        tasks.replaceChildren(taskPager.element);
        taskPager.update(list.page, list.total_pages, list.total);
      } else {
        tasks.replaceChildren(taskBody);
      }
      loaded = true; tasks.hidden = false;
      toggle.textContent = "收起任务"; toggle.setAttribute("aria-expanded", "true");
    } catch (err) {
      if (requestNo !== taskRequest) return;
      loaded = false;
      tasks.hidden = false; tasks.replaceChildren(el("div", {class:"error-box", role:"alert"}, err.message));
      toggle.textContent = "重试加载"; toggle.setAttribute("aria-expanded", "true");
    } finally { toggle.disabled = false; }
  };
  taskPager = paginatedList(taskBody, page => loadTasks({page}), "任务");
  let needsRefresh = false;
  const refreshTasks = async () => {
    needsRefresh = true;
    await loadTasks({refresh:true, page:currentPage});
    if (loaded) needsRefresh = false;
  };
  const toggle = el("button", {class:"round-toggle", "aria-expanded":"false", onclick:async () => {
    if (loaded && !tasks.hidden) {
      tasks.hidden = true; toggle.textContent = "查看任务"; toggle.setAttribute("aria-expanded", "false"); return;
    }
    await (needsRefresh ? refreshTasks() : loadTasks());
  }}, "查看任务");
  const roundHeading = () => [el("strong", {}, "第 " + round.round_no + " 轮"),
        el("span", {class:"muted small"}, round.kind === "verify" ? "验证" : "回归"),
        el("span", {class:"chip " + ({passed:"ok", failed:"bad", invalid:"warn"}[round.outcome] || "info")},
          {passed:"通过", failed:"失败", invalid:"无效"}[round.outcome] || "进行中")];
  const roundMeta = () => [el("span", {}, "版本 " + (round.fix_version || "—")),
      el("span", {}, " · 任务 " + fmt(round.task_count ?? ((round.pass_count || 0) + (round.fail_count || 0) + (round.invalid_count || 0))) +
        " · 通过 " + fmt(round.pass_count) + " · 失败 " + fmt(round.fail_count) + " · 无效 " + fmt(round.invalid_count),
        " · ", el("span", {class:"round-no-autofuse"}, "无AF融合 " + fmt(round.no_autofuse_count || 0)),
        round.waiting_environment ? [" · ", el("span", {class:"chip warn", "data-tooltip": "这些补跑任务要求在原环境执行，但当前没有能提供该环境的在线客户端；展开任务列表查看差异，可在复测记录中取消。"}, "等待原环境 " + fmt(round.waiting_environment))] : null)];
  const heading = el("div", {class:"round-heading"}, ...roundHeading());
  const meta = el("div", {class:"round-meta small muted"}, ...roundMeta());
  return el("section", {class:"round-card"}, el("div", {class:"round-header"}, heading, toggle), meta, tasks);
}
function evidenceVerdict(c) {
  const verdicts = {pass:["ok", "通过"], fail:["bad", "失败"], skip:["gray", "跳过"], invalid:["warn", "无效"]};
  const [cls, text] = verdicts[c.result] || ["gray", "未记录"];
  return el("span", {class:"chip " + cls}, text);
}
function caseList(cases, mode = "evidence", issueId = issueDrawerCurrent, issuePrUrl = null) {
  const current = mode === "current";
  const currentStatus = c => {
    if (c.regression_exclusion) return el('span', {class:'chip gray'}, '跳过');
    if (c.result === 'skip') return roundTaskStatus(c);
    if (!c.head_function_status) return "暂无结果";
    return roundTaskStatus({backend:c.backend, function_status:c.head_function_status,
      fail_stage:c.head_fail_stage, accuracy_status:c.head_accuracy_status, accuracy_ref:c.head_accuracy_ref,
      invalid_reason:c.head_invalid_reason});
  };
  const source = c => ({verify:"候选包验证", regress:"候选包回归", fuzz:"普通执行", retest:"普通复测", import:"导入执行"}[c.run_kind] || "历史证据");
  const detail = c => current ? null : el('details', {}, el('summary', {}, '查看历史'),
    el('div', {class:'muted small issue-case-meta'}, source(c)),
    el('div', {class:'issue-case-status'}, c.function_status ? statusChip(c) : '暂无结果'),
    el('div', {class:'issue-case-meta small'}, '当时对本问题的结论：', evidenceVerdict(c)),
    c.current_issue_id ? el('a', {href:'#', onclick:e => {e.preventDefault(); openRelatedIssue(c.current_issue_id);}}, '当前问题 ' + c.current_issue_id) : null,
    c.stale ? el('div', {class:'muted small'}, '旧图') : null,
    c.pick_reason ? el('div', {class:'muted small'}, c.pick_reason) : null);
  const pending = row => {
    if (!row.pending_task_id) return roundTaskDetail(row, openRelatedIssue);
    const dest = roundTaskDetail({result:'skip', detail:'pending_issue_assignment',
      target_issue_id:row.pending_target_issue_id}, openRelatedIssue);
    const edit = (isAdmin() || me?.role === 'developer')
      ? assignmentEditor(row.case_id, () => openRelatedIssue(row.current_issue_id),
        {npu_arch:row.npu_arch, task_id:row.pending_task_id, reassign:true}) : null;
    return el('span', {}, dest, edit ? [' ', edit] : null);
  };
  const repairChip = row => {
    const status = row.repair_status;
    if (!status) return "未验证";
    const labels = { pending: ["待验证", "gray"], running: ["验证中", "info"], passed: ["通过", "ok"],
      failed: ["失败", "bad"], performance_failed: ["性能失败", "warn"], unresolvable: ["无法修复", "warn"], skipped: ["跳过", "gray"] };
    const [text, cls] = labels[status] || [status, "gray"];
    return el("span", { class: "chip " + cls, "data-tooltip": row.repair_reason || "" }, text);
  };
  const repairReason = row => {
    if (row.repair_status !== "unresolvable" || !row.repair_reason) return "—";
    return el("span", {class: "small", "data-tooltip": row.repair_reason}, row.repair_reason);
  };
  const repairPr = row => {
    if (!issuePrUrl || ["failed", "unresolvable"].includes(row.repair_status)) return "—";
    return el("a", {href: issuePrUrl, target: "_blank", rel: "noopener noreferrer", title: issuePrUrl, "data-tooltip": issuePrUrl}, "PR");
  };
  return caseTable(cases, {openCase: key => openCaseDrawer(key, () => issueDrawer(issueId)), openIssue:openRelatedIssue, result:currentStatus,
    detail: row => detail(row) || pending(row), showResult: !current,
    extra: current ? [["Agent修复验证", repairChip, "repair-progress"], ["不能修复原因", repairReason, "repair-reason"], ["修复PR", repairPr, "repair-pr"]] : []});
}
function lazyCaseSection(issueId, scope, title, immediate = false, issuePrUrl = null) {
  const content = el("div");
  const pager = paginatedList(content, page => load(page), "用例");
  const section = immediate ? el("section", {class:"issue-current-cases"}, el("h3", {}, title), pager.element)
    : el("details", {}, el("summary", {}, title), pager.element);
  let currentPage = 1, loaded = false, requestNo = 0;
  const load = async (page = currentPage) => {
    if (!immediate && !section.open) return;
    const request = ++requestNo;
    content.replaceChildren(el("div", {class:"muted", role:"status"}, "加载中…"));
    try {
      const result = await api("/api/issues/" + issueId + "/cases" + qs({scope: scope === "regression" ? undefined : scope,
        role: scope === "regression" ? "regression" : undefined, page, limit:20}));
      if (!section.isConnected || request !== requestNo) return;
      currentPage = result.page;
      content.replaceChildren(result.cases.length
        ? el("div", {class:"table-wrap"}, caseList(result.cases, scope === "current" ? "current" : "evidence", issueId, issuePrUrl))
        : el("div", {class:"muted"}, scope === "current" ? "当前无关联用例（最新执行可能已重新归类，见下方历史关联用例）" : "无"));
      if (result.total) pager.update(result.page, result.total_pages, result.total);
      loaded = true;
    } catch (err) {
      if (section.isConnected && request === requestNo) content.replaceChildren(errorBox(err), el("button", {onclick:() => load(page)}, "重试"));
    }
  };
  section.addEventListener("toggle", () => {
    if (section.open && !loaded) return load();
  });
  if (immediate) queueMicrotask(load);
  return section;
}

function adminStatusEditor(issue) {
  let target = issue.status === 'resolved' ? 'closed' : issue.status;
  const reason = el('input', {placeholder:'状态修改原因', maxlength:500, 'aria-label':'状态修改原因'});
  const picker = select(Object.entries(STATUS_LABEL).filter(([key]) => key !== 'resolved'), target, value => {
    target = value;
  }, {'aria-label':'问题状态'});
  const save = el('button', {onclick: async () => {
    if (!reason.value.trim()) { alert('请填写状态修改原因'); return; }
    save.disabled = true;
    try {
      await api('/api/admin/issues/' + issue.issue_id + '/status', {method:'POST', body:{request_key:rkey(), status:target, expected_status:issue.status, reason:reason.value.trim()}});
      await issueDrawer(issue.issue_id);
    } catch (err) { alert(err.message); save.disabled = false; }
  }}, '修改状态');
  return el('div', {class:'panel'}, el('div', {class:'toolbar'}, '问题状态', picker, reason, save));
}
