"use strict";
// 修复闭环: issue list with a subway-style status track, and the issue detail drawer.
import { el, api, qs, rkey, time, label, fmt, archLabel, STATUS_LABEL, errorBox } from "./core.js";
import { select, paginatedList, statusChip } from "./widgets.js";
import { PAGES, go, openCase } from "./router.js";
import { sourceFilterQuery, DEFAULT_BACKENDS, TREATMENTS, REPAIR_DEFAULT_RESULTS, REPAIR_DEFAULT_STATUSES } from "./result-filter.js";
import { isAdmin, me } from "./auth.js";
import { openDrawer, closeDrawer } from "./ui.js";
import { knowledgeDrawer } from "./page-knowledge.js";
import { retestDrawer } from "./page-discovery.js";

import { reportPanel, assignmentEditor, membershipHistory, operationHistory, retryableMutation, eventHistory, mergeEditor } from "./issue-actions.js";

import {issueClassification, accuracyReason, treatmentChip, issueSummary} from "./issue-summary.js";
import { caseTable, roundTaskStatus, roundTaskDetail } from "./round-tasks.js";

const STATIONS = [["claimed", "领取"], ["verifying", "验证"], ["regressing", "回归"], ["summarizing", "总结"], ["resolved", "关闭"]];
function similarLink(issue) {
  return issue.similar_to ? el("a", { href: "#", class: "chip warn", onclick: e => {
    e.preventDefault(); issueDrawer(issue.similar_to);
  } }, "与问题 " + issue.similar_to + " 相似") : null;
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
const REPAIR_TYPE_LABEL = { function: "功能失败", accuracy: "精度失败", performance: "性能失败" };

function openFullRegressionFlow() {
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
      el("p", { class: "muted small" }, "选择用于全量回归的执行环境（可多选）。"),
      envBox,
      el("div", { class: "toolbar", style: { marginTop: "12px" } }, next));
  }).catch(err => body.replaceChildren(errorBox(err)));

  function showConfirm(selected) {
    error.replaceChildren();
    const back = el("button", { type: "button" }, "返回");
    const confirm = el("button", { class: "primary", type: "button" }, "确认替换并回归");
    back.addEventListener("click", () => openFullRegressionFlow());
    confirm.addEventListener("click", async () => {
      confirm.disabled = true; back.disabled = true; error.replaceChildren();
      const ids = selected.map(c => c.client_id);
      const names = selected.map(c => c.display_name || c.machine_id || ("环境 " + c.client_id)).join("、");
      try {
        status.textContent = "正在将环境替换为最新版本的包…";
        const update = await api("/api/admin/clients/update", { method: "POST", body: { request_key: rkey(), client_ids: ids } });
        const version = update.version;
        await waitForUpdate(ids, version);
        status.textContent = "环境替换完成，正在提交用例复测…";
        const result = await api("/api/regression/full", { method: "POST", body: { request_key: rkey(), client_ids: ids } });
        status.textContent = "";
        body.replaceChildren(
          el("p", {}, `已将 ${names} 替换为最新版本的包${version ? `（${version}）` : ""}，并提交用例复测。`),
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
      el("p", {}, "所选环境将被替换成最新版本的包，替换完成后进行用例复测。"),
      el("p", { class: "muted small" }, "环境：" + selected.map(c => c.display_name || c.machine_id || ("环境 " + c.client_id)).join("、")),
      el("div", { class: "toolbar", style: { marginTop: "12px" } }, confirm, back));
  }

  async function waitForUpdate(ids, version) {
    const deadline = Date.now() + 300000;
    while (Date.now() < deadline) {
      const data = await api("/api/ops/summary?scope=all");
      const selected = (data.clients || []).filter(c => ids.includes(c.client_id));
      if (selected.length === ids.length) {
        const failed = selected.find(c => c.update_status?.state === "failed" || c.update_status?.phase === "stop_timeout" || c.update_status?.phase === "upgrade_timeout");
        if (failed) throw new Error(`环境 ${failed.display_name || failed.machine_id || failed.client_id} 替换失败`);
        const done = selected.every(c => !c.target_afx_version && c.update_status?.state !== "running" && c.update_status?.phase !== "upgrading" && (!version || c.afx_version === version));
        if (done) return;
      }
      await new Promise(resolve => setTimeout(resolve, 2000));
    }
    throw new Error("环境替换超时，请稍后在环境管理页面查看升级状态");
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
    el("div", { class: "toolbar" }, el("button", { class: "primary", type: "button", onclick: () => { closeDrawer(); openCase(r.case_key, r.exec_uuid); } }, "查看用例详情")),
  );
}

PAGES.repair = async (root, params) => {
  const state = {
    scope: params.get("scope") === "all" ? "all" : "mine",
    page: Math.max(1, Number(params.get("page") || 1)),
    limit: [20, 50, 100, 200].includes(Number(params.get("limit"))) ? Number(params.get("limit")) : 20,
    selectedIssues: new Set(),
  };
  const syncUrl = () => {
    const query = new URLSearchParams({ scope: state.scope, page: String(state.page), limit: String(state.limit) }).toString();
    history.replaceState(null, "", "#repair?" + query);
  };
  const tabs = el("nav", { class: "subtabs", role: "tablist", "aria-label": "问题处理视图" });
  const status = el("div", { class: "muted small", role: "status" });
  const tableBox = el("div");
  let batchBtn;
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

  async function batchRetest() {
    if (!state.selectedIssues.size) {
      status.replaceChildren(el("span", { class: "dialog-error" }, "请先勾选要复测的问题"));
      return;
    }
    try {
      const lists = await Promise.all([...state.selectedIssues].map(issueCaseKeys));
      const keys = [...new Set(lists.flat())];
      if (!keys.length) { status.replaceChildren(el("span", { class: "dialog-error" }, "所选问题暂无关联用例")); return; }
      status.textContent = "";
      retestDrawer(keys, []);
    } catch (err) { status.replaceChildren(errorBox(err)); }
  }

  async function retestIssue(issue) {
    try {
      const keys = await issueCaseKeys(issue.issue_id);
      if (!keys.length) { status.replaceChildren(el("span", { class: "dialog-error" }, "该问题暂无关联用例")); return; }
      status.textContent = "";
      retestDrawer(keys, []);
    } catch (err) { status.replaceChildren(errorBox(err)); }
  }

  function renderTabs() {
    tabs.replaceChildren(
      el("button", { type: "button", role: "tab", "aria-selected": String(state.scope === "mine"), onclick: () => { if (state.scope === "mine") return; state.scope = "mine"; state.page = 1; syncUrl(); renderTabs(); load(); } }, "我负责的"),
      el("button", { type: "button", role: "tab", "aria-selected": String(state.scope === "all"), onclick: () => { if (state.scope === "all") return; state.scope = "all"; state.page = 1; syncUrl(); renderTabs(); load(); } }, "全部问题"),
    );
  }

  function redraw() {
    const rows = pageData.issues.map((issue, index) => {
      const data = caseData[index] || { cases: [], total: 0 };
      const caseItems = (data.cases || []).map(item => {
        const ref = item.external_ref || "";
        const name = ref ? ref.split("/").pop() : item.case_key;
        return { key: item.case_key, label: name || item.case_key, title: ref || item.case_key };
      }).filter(item => item.key);
      const caseCell = el("td", {}, caseItems.length
        ? el("div", {}, caseItems.map(item => el("div", { class: "mono small", title: item.title }, item.label.length > 32 ? item.label.slice(0, 32) + "…" : item.label)),
          (data.total || caseItems.length) > caseItems.length ? el("div", { class: "muted small" }, `等 ${fmt(data.total)} 个用例`) : null)
        : el("span", { class: "muted small" }, `${fmt(issue.current_case_count ?? 0)} / ${fmt(issue.case_count)}`));
      const issueBox = el("input", { type: "checkbox", "aria-label": "选择问题 " + issue.issue_id });
      issueBox.checked = state.selectedIssues.has(issue.issue_id);
      issueBox.addEventListener("change", () => {
        if (issueBox.checked) state.selectedIssues.add(issue.issue_id); else state.selectedIssues.delete(issue.issue_id);
        redraw();
      });
      return el("tr", {},
        el("td", {}, issueBox),
        el("td", {}, el("button", { class: "run-link mono", type: "button", onclick: () => issueDrawer(issue.issue_id) }, issue.issue_id),
          state.scope === "all" || issue.issue_id === "F23" ? null : [" ", el("button", { class: "mini-btn", type: "button", onclick: () => retestIssue(issue) }, "复测")]),
        el("td", {}, el("span", { class: "chip warn" }, REPAIR_TYPE_LABEL[issue.dimension] || issue.dimension || "—")),
        el("td", {}, el("strong", {}, issue.title || issue.log_summary || "—"), el("div", { class: "muted small" }, issue.primary_category || "")),
        caseCell,
        state.scope === "all" ? el("td", {}, issue.owner_user || "待认领") : null,
        el("td", {}, el("span", { class: "chip " + (issue.status === "open" ? "warn" : issue.status === "closed" || issue.status === "resolved" ? "ok" : "info") }, STATUS_LABEL[issue.status] || issue.status)),
        el("td", { class: "small" }, time(issue.resolved_at)),
        issue.latest_retest
          ? el("td", {}, el("span", { class: "chip " + (issue.latest_retest.result === "pass" ? "ok" : "warn") }, issue.latest_retest.result === "pass" ? "通过" : "未通过"),
            el("div", { class: "muted small" }, time(issue.latest_retest.created_at)),
            el("button", { class: "mini-btn", type: "button", onclick: () => openLatestRetestDetail(issue) }, "查看详情"))
          : el("td", {}, el("span", { class: "chip gray" }, "未复测")),
        el("td", {}, el("span", { class: "chip warn" }, "未验证"), el("div", { class: "muted small" }, "主线包：—"), el("div", { class: "muted small" }, "验证时间：—")),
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
    if (batchBtn) batchBtn.textContent = state.selectedIssues.size ? `批量复测（${state.selectedIssues.size}）` : "批量复测";
    tableBox.replaceChildren(
      el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, [
          el("th", {}, selectAllBox),
          ...[ "问题编号", "问题类型", "问题根因", "失败用例", ...(state.scope === "all" ? ["当前处理人"] : []), "问题状态", "完成时间"].map(t => el("th", {}, t)),
          el("th", {}, "最新复测结果"),
          el("th", { "data-tooltip": "每天会有定时任务拉取最新的主线包，对问题进行回归验证。" },
            "最新主线验证情况", el("span", { class: "th-help", "data-tooltip": "每天会有定时任务拉取最新的主线包，对问题进行回归验证。", "aria-label": "最新主线验证情况说明" }, "?")),
        ])),
        el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: state.scope === "all" ? "10" : "9", class: "empty" }, "暂无问题"))]))),
      el("div", { class: "toolbar td-pager" },
        el("span", { class: "muted small" }, `共 ${fmt(pageData.total)} 条，每页 ${state.limit} 条，第 ${pageData.page} / ${totalPages} 页`),
        el("span", { class: "td-spacer" }),
        sizeSelect,
        el("button", { class: "mini-btn", type: "button", disabled: pageData.page <= 1 ? "" : null, onclick: () => { state.page = Math.max(1, state.page - 1); syncUrl(); load(); } }, "上一页"),
        el("button", { class: "mini-btn", type: "button", disabled: pageData.page >= totalPages ? "" : null, onclick: () => { state.page += 1; syncUrl(); load(); } }, "下一页")),
    );
  }

  async function load() {
    tableBox.replaceChildren(el("div", { class: "muted" }, "加载中…"));
    status.textContent = "";
    try {
      const query = { view: "rows", page: state.page, limit: state.limit, scope: "all" };
      if (state.scope === "mine" && me) query.owner = me.user_id;
      pageData = await api("/api/issues" + qs(query));
      caseData = await Promise.all(pageData.issues.map(issue =>
        api(`/api/issues/${issue.issue_id}/cases?role=affected&limit=3`).catch(() => ({ cases: [], total: 0 }))));
      redraw();
    } catch (err) { tableBox.replaceChildren(errorBox(err)); }
  }

  root.append(
    el("div", { class: "section-head td-head" },
      el("div", {}, el("h2", {}, "问题处理")),
      el("div", { class: "td-head-actions" },
        batchBtn = el("button", { class: "primary", type: "button", onclick: batchRetest }, "批量复测"),
        isAdmin() ? el("button", { class: "primary", type: "button", onclick: openFullRegressionFlow }, "全量回归") : null)),
    el("div", { class: "panel td-toolbar-panel" }, tabs, status, tableBox),
  );
  renderTabs();
  await load();
};
export async function issueDrawer(issueId) {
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
      ["类型", issue.issue_type], ["维度", {function:"功能", accuracy:"精度", performance:"性能"}[issue.dimension]],
      ["领取", issue.owner_user ? [issue.owner_user, issue.agent_id].filter(Boolean).join(" / ") : "未领取"],
      ["候选版本", issue.fix_version || "—"], ["首次后端", label(issue.backend)],
      ["主算子类别", issue.primary_category || "—"], ["处理标签", treatmentChip(issue)],
      ["代码链接", issue.fix_ref ? el("a", {href:issue.fix_ref, target:"_blank", rel:"noopener noreferrer"}, issue.fix_ref) : "—"],
      ["知识", issue.knowledge_id ? el("a", {href:"#", onclick:e => {e.preventDefault(); knowledgeDrawer(issue.knowledge_id);}}, issue.knowledge_id) : "—"],
      ["范围", issue.comparison_scope === "mlir" ? "AF-AscIR 精度通过的 AF-MLIR 问题" : "其他失败"],
      ["首次出现", time(issue.first_seen_at)],
    ].flat().map(value => el("div", {}, value))), related);
  const loadRelated = async () => {
    try {
      const full = await api("/api/issues/" + issueId + "?view=related");
      if (!related.isConnected) return;
      related.replaceChildren(...[
        ["当前 / 累计用例", fmt(full.current_case_count) + " / " + fmt(full.case_count)],
        ["失败分类", issueClassification(full)], ["涉及后端", full.backends.map(label).join(" · ") || "—"],
        ["芯片", full.arches.map(archLabel).join(", ") || "—"],
        ...(full.paired_issue_id ? [["配对问题", el("a", {href:"#", onclick:e => {e.preventDefault(); issueDrawer(full.paired_issue_id);}}, full.paired_issue_id)]] : []),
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
  openDrawer(el("h2", {class:"issue-detail-heading"}, issue.issue_id, " ", el("span", { class: "chip info" }, STATUS_LABEL[issue.status]), " ", similarLink(issue)), subway(issue),
    metadata,
    issue.duplicate_of ? el("p", {}, "已合并至 ", el("a", {href:"#", onclick:e => { e.preventDefault(); issueDrawer(issue.duplicate_of); }}, issue.duplicate_of)) : null,
    issue.dimension === "accuracy" ? el("p", {class:"small"}, accuracyReason(issue)) : null,
    issue.log_summary ? el("pre", { class: "log issue-error-summary" }, issue.log_summary) : null,
    isAdmin() ? el("div", {class:"toolbar"}, "处理标签", select(TREATMENTS, issue.treatment, async treatment => {
      try { await api('/api/admin/issues/' + issueId + '/treatment', {method:"POST",body:{request_key:rkey(),treatment}}); await issueDrawer(issueId); }
      catch(err) { alert(err.message); }
    })) : null, isAdmin() ? el("details", {}, el("summary", {}, "修改问题状态"), adminStatusEditor(issue)) : null,
    el("h3", {}, "当前验证与回归"), rounds,
    lazyCaseSection(issueId, "current", "当前关联用例", true),
    el("p", {class:"muted small"}, "最新执行结果包含普通执行、复测、验证和回归，按同一构图版本、后端与芯片的执行时间排序。历史记录保留当时的结果。"),
    reportPanel(issueId),
    el("h3", {}, "历史与更多信息"), roundHistory,
    membershipHistory(issueId), operationHistory(issueId),
    me ? mergeEditor(issueId, issueDrawer) : null,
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
      taskBody.replaceChildren(rows.length ? el('div', {class:'table-wrap'}, caseTable(rows, {openCase, openIssue:issueDrawer, extra}))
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
function caseList(cases, mode = "evidence") {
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
    c.current_issue_id ? el('a', {href:'#', onclick:e => {e.preventDefault(); issueDrawer(c.current_issue_id);}}, '当前问题 ' + c.current_issue_id) : null,
    c.stale ? el('div', {class:'muted small'}, '旧图') : null,
    c.pick_reason ? el('div', {class:'muted small'}, c.pick_reason) : null);
  const pending = row => {
    if (!row.pending_task_id) return roundTaskDetail(row, issueDrawer);
    const dest = roundTaskDetail({result:'skip', detail:'pending_issue_assignment',
      target_issue_id:row.pending_target_issue_id}, issueDrawer);
    const edit = (isAdmin() || me?.role === 'developer')
      ? assignmentEditor(row.case_id, () => issueDrawer(row.current_issue_id),
        {npu_arch:row.npu_arch, task_id:row.pending_task_id, reassign:true}) : null;
    return el('span', {}, dest, edit ? [' ', edit] : null);
  };
  return caseTable(cases, {openCase, openIssue:issueDrawer, result:currentStatus,
    detail: row => detail(row) || pending(row)});
}
function lazyCaseSection(issueId, scope, title, immediate = false) {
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
        ? el("div", {class:"table-wrap"}, caseList(result.cases, scope === "current" ? "current" : "evidence"))
        : el("div", {class:"muted"}, "无"));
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
  const hints = {open:'取消未完成任务并释放领取；保留封存集合及历史记录。', claimed:'取消未完成任务并撤销旧租约；保留原领取人，无人领取时归当前管理员。', verifying:'使用已有候选包创建验证任务；相同包可复用已通过的回归。', regressing:'最近验证通过后创建回归任务；封存问题沿用原回归集合。', summarizing:'需要最近轮次通过，已有回归集合需要回归通过。', closed:'取消未完成任务、撤销租约并封存集合，保留领取人。'};
  const hint = el('div', {class:'muted small'}, hints[target]);
  const picker = select(Object.entries(STATUS_LABEL).filter(([key]) => key !== 'resolved'), target, value => {
    target = value; hint.textContent = hints[value];
  }, {'aria-label':'问题状态'});
  const userInputs = [];
  const userPanel = el('div', {class:'toolbar'}, '正在加载复跑用户…');
  api('/api/admin/users').then(data => {
    userPanel.replaceChildren('复跑用户（验证及回归）', ...data.users.filter(u => u.status === 'active' && ['admin','developer'].includes(u.role)).map(u => {
      const input = el('input', {type:'checkbox', value:u.user_id, checked:u.user_id === (issue.owner_user || me?.user_id)});
      userInputs.push(input); return el('label', {}, input, ' ' + u.user_id);
    }));
  }).catch(err => userPanel.replaceChildren(errorBox(err)));
  const save = el('button', {onclick: async () => {
    if (!reason.value.trim()) { alert('请填写状态修改原因'); return; }
    const userIds = userInputs.filter(i => i.checked).map(i => i.value);
    if (['verifying','regressing'].includes(target) && !userIds.length) { alert('至少选择一个复跑用户'); return; }
    save.disabled = true;
    try {
      await api('/api/admin/issues/' + issue.issue_id + '/status', {method:'POST', body:{request_key:rkey(), status:target, expected_status:issue.status, reason:reason.value.trim(), ...(['verifying','regressing'].includes(target) ? {user_ids:userIds} : {})}});
      await issueDrawer(issue.issue_id);
    } catch (err) { alert(err.message); save.disabled = false; }
  }}, '修改状态');
  return el('div', {class:'panel'}, el('div', {class:'toolbar'}, '问题状态', picker, reason, save), hint, userPanel);
}
