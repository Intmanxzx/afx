"use strict";
// 修复闭环: issue list with a subway-style status track, and the issue detail drawer.
import { el, api, qs, rkey, time, label, fmt, archLabel, STATUS_LABEL, errorBox } from "./core.js";
import { select, paginatedList, statusChip } from "./widgets.js";
import { PAGES, go, openCase } from "./router.js";
import { sourceFilterQuery, DEFAULT_BACKENDS, TREATMENTS, REPAIR_DEFAULT_RESULTS, REPAIR_DEFAULT_STATUSES } from "./result-filter.js";
import { isAdmin, me } from "./auth.js";
import { openDrawer } from "./ui.js";
import { knowledgeDrawer } from "./page-knowledge.js";

import { reportPanel, assignmentEditor, membershipHistory, operationHistory, retryableMutation, eventHistory, mergeEditor } from "./issue-actions.js";

const STATIONS = [["claimed", "领取"], ["verifying", "验证"], ["regressing", "回归"], ["summarizing", "总结"], ["resolved", "关闭"]];
function issueClassification(issue) {
  if (issue.dimension === "accuracy") return el("span", { class: "chip warn" }, "精度失败");
  if (issue.dimension === "performance") return el("span", { class: "chip bad" }, "性能问题");
  if (issue.classifications === undefined) return el("span", {class:"muted small"}, "分类加载中…");
  const classifications = issue.classifications || [];
  return classifications.length ? el("span", {}, classifications.map(statusChip))
    : el("span", { class: "chip gray" }, issue.current_case_count === 0 ? "无当前关联" : "未知");
}
function accuracyReason(issue) {
  const raw = issue.category || issue.primary_category || "";
  const parts = raw.split("·").map(value => value.trim());
  if (parts.length < 5) return raw;
  const [primary, anomaly, severity, ratio, pattern] = parts;
  const anomalies = {finite:"有限值", nan:"NaN", inf:"Inf", "nan+inf":"NaN+Inf", unknown:"未知数值"};
  const patterns = {none:"无", all:"全量", contiguous:"连续", periodic:"周期", scattered:"离散"};
  const compact = value => ({nonfinite:"非有限值", unknown:"未知"}[value] || value.replaceAll("<=", "≤").replaceAll("-", "–"));
  return [primary, anomalies[anomaly] || anomaly, `超容差:${compact(severity)}`,
    `错误比例:${compact(ratio)}`, `错误形态:${patterns[pattern] || pattern}`].filter(Boolean).join("/");
}
function treatmentChip(issue) {
  return el("span", { class: "chip priority-" + issue.treatment }, new Map(TREATMENTS).get(issue.treatment));
}
function similarLink(issue) {
  return issue.similar_to ? el("a", { href: "#", class: "chip warn", onclick: e => {
    e.preventDefault(); issueDrawer(issue.similar_to);
  } }, "与问题 " + issue.similar_to + " 相似") : null;
}
function issueCell(issue) {
  const reason = issue.dimension === "function" ? issue.log_summary || "" : issue.dimension === "accuracy" ? accuracyReason(issue) : issue.category || "";
  return el("td", { class: "issue-cell" },
    el("a", { href: "#", class: "issue-summary-link", "aria-label": `查看问题 ${issue.issue_id} 详情`,
      onclick: e => { e.preventDefault(); issueDrawer(issue.issue_id); } },
      el("span", { class: "issue-summary" },
        el("span", { class: "issue-number" + (issue.similar_to ? " similar" : "") }, issue.issue_id),
        treatmentChip(issue),
        issueClassification(issue),
        el("span", { class: "issue-reason", title: reason }, reason.slice(0, 110)))));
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
PAGES.repair = async (root, params) => {
  const dimension = params.get("dimension") || "function";
  const status = params.get("status") || REPAIR_DEFAULT_STATUSES.join(",");
  const navigate = patch => go("repair", {...Object.fromEntries(params), ...patch});
  const searchText = params.get("q") || "";
  const sourcePattern = /(?:^|[ ])-?source:[^ ]+/g;
  const caseQuery = (searchText.match(sourcePattern) || []).map(term => term.trim()).join(" ") || null;
  const q = searchText.replace(sourcePattern, " ").trim();
  const requestedPage = Number(params.get("page") || 1);
  const pageNumber = Number.isSafeInteger(requestedPage) && requestedPage > 0 ? requestedPage : 1;
  const requestedLimit = Number(params.get("limit") || 20);
  const pageSize = [20, 50, 100].includes(requestedLimit) ? requestedLimit : 20;


  const tabs = el("div", { class: "tabs" }, [["function", "功能问题"], ["accuracy", "精度问题"], ["performance", "性能问题"], ["hard", "疑难问题"]].map(([k, t]) =>
    el("button", { class: k === dimension ? "active" : "", onclick: () => navigate({ dimension: k, results: null, page: null }) }, t)));
  const issueSearch = el("input", { class: "issue-search", placeholder: "搜索问题 ID、标题或日志", value: q, maxlength: 128 });
  issueSearch.addEventListener("keydown", e => { if (e.key === "Enter") navigate({ q: issueSearch.value.trim() || null, page: null }); });
  const panel = el("section", { class: "panel" }, el("h2", {}, "问题列表", el("span", { class: "spacer" }), issueSearch), tabs);
  root.append(panel);
  panel.append(el("div", {class:"toolbar"}, "每页", select([[20,"20"],[50,"50"],[100,"100"]], pageSize,
    limit => go("repair", {...Object.fromEntries(params), limit, page:null}))));
  const body = el("tbody");
  const table = el("table", { class: "grid" }, el("thead", {}, el("tr", {}, ["问题", "涉及后端", "匹配 / 总用例", "状态", "领取人", "更新时间"].map(t => el("th", {}, t)))), body);
  const list = paginatedList(el("div", { class: "table-wrap" }, table), page => navigate({ page }), "问题");
  panel.append(list.element);
  const load = async () => {
    const query = { dimension:dimension === "hard" ? null : dimension, issue_type:dimension === "hard" ? "HF,HA,HP" : params.get("issue_type"), membership_status:params.get("membership_status") || "active", status, q, case_q:caseQuery, page: pageNumber, limit: pageSize, selected_backends:params.get("backends") ?? DEFAULT_BACKENDS.join(","), chips:params.get("chips"), results:dimension === "function" ? params.get("results") || REPAIR_DEFAULT_RESULTS.join(",") : null, categories:params.get("categories"), treatment:params.get("treatment") || "low,normal,high", scope:params.get("scope") || "all" };
    const page = await api("/api/issues" + qs({...query, view:"rows", associations:false}));
    const rowNodes = new Map();
    for (const issue of page.issues) {
      const summary = issueCell(issue), backends = el("td", {}, "加载中…");
      rowNodes.set(issue.issue_id, {issue, summary, backends});
      body.append(el("tr", {}, summary, backends,
        el("td", {}, fmt(issue.matched_case_count) + " / " + fmt(issue.case_count)), el("td", {}, subway(issue)),
        el("td", {class:"small"}, issue.owner_user ? issue.owner_user + " / " + issue.agent_id : "—"),
        el("td", {class:"small"}, time(issue.updated_at))));
    }
    const associationStatus = el("div");
    panel.append(associationStatus);
    const loadAssociations = async () => {
      if (!page.issues.length) return;
      try {
        const data = await api("/api/issues/associations" + qs({ids:page.issues.map(i => i.issue_id).join(",")}));
        if (!panel.isConnected) return;
        for (const item of data.issues) {
          const row = rowNodes.get(item.issue_id);
          if (!row) continue;
          Object.assign(row.issue, item);
          const fresh = issueCell(row.issue);
          row.summary.replaceWith(fresh); row.summary = fresh;
          row.backends.replaceChildren((item.backends || []).map(label).join(" · ") || "—");
        }
        associationStatus.replaceChildren();
      } catch (err) {
        if (panel.isConnected && err.name !== "AbortError") associationStatus.replaceChildren(errorBox(err),
          el("button", {onclick:loadAssociations}, "重试关联信息"));
      }
    };
    void loadAssociations();
    if (!body.children.length) body.append(el("tr", {}, el("td", { colspan: 6, class: "empty" }, "暂无问题")));
    list.update(page.page, page.total_pages, page.total, page.has_next);
    const countStatus = el("div");
    panel.append(countStatus);
    const loadCount = async () => {
      try {
        const count = await api("/api/issues" + qs({...query, view:"count"}));
        if (!panel.isConnected) return;
        countStatus.replaceChildren();
        if (JSON.stringify(page.data_version) === JSON.stringify(count.data_version))
          list.update(page.page, count.total_pages, count.total);
        else list.update(page.page, null, null, page.has_next, "数据已更新，刷新后查看总数");
      } catch (err) {
        if (panel.isConnected && err.name !== "AbortError") countStatus.replaceChildren(errorBox(err),
          el("button", {onclick:loadCount}, "重试总数"));
      }
    };
    void loadCount();
  };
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
  const related = el("div", {class:"issue-summary-meta muted"}, "关联信息加载中…");
  const loadRelated = async () => {
    try {
      const full = await api("/api/issues/" + issueId + "?view=related");
      if (!related.isConnected) return;
      related.replaceChildren(el("p", {}, "当前 / 累计用例：" + fmt(full.current_case_count) + " / " + fmt(full.case_count)),
        issueClassification(full), el("p", {}, "涉及后端：" + full.backends.map(label).join(" · ")),
        el("p", {}, "芯片：" + full.arches.map(archLabel).join(", ")),
        full.paired_issue_id ? el("a", {href:"#", onclick:e => {e.preventDefault(); issueDrawer(full.paired_issue_id);}}, "配对问题 " + full.paired_issue_id) : "");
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
        related.replaceChildren(errorBox(err), el("button", {onclick:loadRelated}, "重试"));
        rounds.replaceChildren(el("p", {}, "验证进度加载失败，请重试关联信息"));
      }
    }
  };
  const adminBox = isAdmin() && !["resolved", "closed"].includes(issue.status) ? el("div", { class: "toolbar" },
    el("button", { class: "danger", onclick: async () => { const reason = prompt("关闭原因（不修复/误报/重复）："); if (!reason) return; try { await api(`/api/admin/issues/${issueId}/close`, { method: "POST", body: { request_key: rkey(), reason } }); issueDrawer(issueId); } catch (err) { alert(err.message); } } }, "关闭问题")) : null;
  openDrawer(el("h2", {class:"issue-detail-heading"}, issue.issue_id, " ", el("span", { class: "chip info" }, STATUS_LABEL[issue.status]), " ", similarLink(issue)), subway(issue),
    el("div", {class:"issue-summary-meta"},
      el("span", {}, "类型 · " + issue.issue_type),
      el("span", {}, "领取人 · " + (issue.owner_user || "未领取")),
      el("span", {}, "候选版本 · " + (issue.fix_version || "—"))),
    issue.duplicate_of ? el("p", {}, "已合并至 ", el("a", {href:"#", onclick:e => { e.preventDefault(); issueDrawer(issue.duplicate_of); }}, issue.duplicate_of)) : null,
    issue.dimension === "accuracy" ? el("p", {class:"small"}, accuracyReason(issue)) : null,
    issue.log_summary ? el("pre", { class: "log issue-error-summary" }, issue.log_summary) : null,
    isAdmin() ? el("div", {class:"toolbar"}, "处理标签", select(TREATMENTS, issue.treatment, async treatment => {
      try { await api('/api/admin/issues/' + issueId + '/treatment', {method:"POST",body:{request_key:rkey(),treatment}}); await issueDrawer(issueId); }
      catch(err) { alert(err.message); }
    })) : null, adminBox, isAdmin() ? el("details", {}, el("summary", {}, "修改问题状态"), adminStatusEditor(issue)) : null,
    related, el("h3", {}, "当前验证与回归"), rounds,
    lazyCaseSection(issueId, "current", "当前关联用例", true),
    el("p", {class:"muted small"}, "最新执行结果包含普通执行、复测、验证和回归，按同一构图版本、后端与芯片的执行时间排序。历史记录保留当时的结果。"),
    reportPanel(issueId),
    el("h3", {}, "历史与更多信息"), roundHistory,
    membershipHistory(issueId), operationHistory(issueId),
    me ? mergeEditor(issueId, issueDrawer) : null,
    lazyCaseSection(issueId, "history", "历史关联用例"),
    lazyCaseSection(issueId, "regression", "回归证据"),
    eventHistory(issueId), el("details", {}, el("summary", {}, "问题元信息"), el("div", { class: "kv", style: { marginTop: "12px" } }, [["维度", { function: "功能", accuracy: "精度", performance: "性能" }[issue.dimension]], ["首次后端", label(issue.backend)], ["主算子类别", issue.primary_category], ["处理标签", treatmentChip(issue)],
      ["累计用例", fmt(issue.case_count)], ["领取", issue.owner_user ? `${issue.owner_user} / ${issue.agent_id}` : "—"],
      ["修复版本", issue.fix_version || "—"], ["代码链接", issue.fix_ref ? el("a", { href: issue.fix_ref, target: "_blank", rel: "noopener noreferrer" }, issue.fix_ref) : "—"],
      ["知识", issue.knowledge_id ? el("a", { href: "#", onclick: e => { e.preventDefault(); knowledgeDrawer(issue.knowledge_id); } }, issue.knowledge_id) : "—"],
      ["范围", issue.comparison_scope === "mlir" ? "Legacy 精度通过的 MLIR 问题" : "其他失败"],

      ["首次出现", time(issue.first_seen_at)]].flat().map(v => el("div", {}, v)))));
  void loadRelated();
}
function roundTaskStatus(task) {
  const states = {unknown:["gray", "未知"], pass:["ok", "通过"], fail:["bad", "失败"], invalid:["warn", "无效"],
    skip:["gray", "跳过"], pending:["gray", "待执行"], leased:["info", "执行中"],
    done:["gray", "已完成"], cancelled:["gray", "已取消"]};
  const [tone, text] = states[task.result || task.status] || ["gray", task.result || task.status || "未知"];
  return el("span", {class:"chip " + tone}, text);
}
function roundTaskDetail(task) {
  const detail = task.detail === "reference_worker_failed" ? "CPU参考异常" : task.detail || "";
  const destination = /^→ *([A-Z][0-9]+)$/.exec(detail);
  if (destination) return el("a", {href:"#", onclick:e => {
    e.preventDefault(); issueDrawer(destination[1]);
  }}, "转至问题 " + destination[1]);
  if (task.function_status) return statusChip(task);
  const [status, accuracy] = detail.split("/");
  if (["gen_fail", "ascgraph_fail", "build_fail", "compile_fail", "runtime_fail", "timeout", "unsupported", "pass"].includes(status)) {
    return statusChip({backend:task.backend, function_status:status, accuracy_status:accuracy === "fail" ? "fail" : null});
  }
  return el("span", {class:"muted", title:detail || null}, detail || "—");
}
function roundPanel(issueId, round, issue) {
  const canRetry = !!issue && (isAdmin() || me?.role === 'developer') &&
    round.round_no === issue.round_no && round.outcome !== 'passed' &&
    !['closed','resolved','summarizing'].includes(issue.status);
  const tasks = el("div", {class:"round-tasks", hidden:true});
  const selected = new Set();
  const userInputs = [];
  const userPanel = el('div', {class:'toolbar', hidden:!canRetry || !isAdmin()});
  if (canRetry && isAdmin()) api('/api/admin/users').then(data => {
    userPanel.replaceChildren('执行用户', ...data.users.filter(u => u.status === 'active' && ['admin','developer'].includes(u.role)).map(u => {
      const input = el('input', {type:'checkbox', value:u.user_id, checked:u.user_id === me?.user_id});
      userInputs.push(input); return el('label', {}, input, ' ' + u.user_id);
    }));
  }).catch(err => userPanel.replaceChildren(errorBox(err)));
  const retry = el("button", {hidden:!canRetry, onclick:async () => {
    if (!selected.size) { alert("请选择需要补跑的异常任务"); return; }
    const userIds = userInputs.filter(i => i.checked).map(i => i.value);
    if (isAdmin() && !userIds.length) { alert('至少选择一个执行用户'); return; }
    retry.disabled = true;
    try {
      await api('/api/issues/' + issueId + '/verify', {method:'POST', body:{request_key:rkey(), round_no:round.round_no, task_ids:[...selected], ...(isAdmin() ? {user_ids:userIds} : {})}});
      issueDrawer(issueId);
    } catch (err) { alert(err.message); }
    finally { retry.disabled = false; }
  }}, "补跑选中异常（原环境）");
  let loaded = false;
  const toggle = el("button", {class:"round-toggle", "aria-expanded":"false", onclick:async () => {
    if (loaded && !tasks.hidden) {
      tasks.hidden = true; toggle.textContent = "查看任务"; toggle.setAttribute("aria-expanded", "false"); return;
    }
    toggle.disabled = true; toggle.textContent = "加载中…";
    try {
      const list = await api("/api/issues/" + issueId + "/rounds/" + round.round_no + "/tasks");
      tasks.replaceChildren(list.length ? el("div", {class:"table-wrap"},
        el("table", {class:"grid round-task-table"},
          el("thead", {}, el("tr", {}, ["补跑", "用例", "芯片", "状态", "结果说明"].map(text => el("th", {scope:"col"}, text)))),
          el("tbody", {}, list.map(task => el("tr", {},
            el("td", {}, canRetry && ['done','invalid','cancelled'].includes(task.status) && !['pass','skip'].includes(task.result)
              ? el("input", {type:"checkbox", "aria-label":"补跑 " + task.case_key, onchange:e => {if(e.target.checked) selected.add(task.task_id); else selected.delete(task.task_id);}}) : "—"),
            el("td", {}, el("a", {href:"#", class:"mono small", onclick:e => {e.preventDefault(); openCase(task.case_key);}}, task.case_key)),
            el("td", {class:"small"}, archLabel(task.npu_arch)),
            el("td", {}, roundTaskStatus(task)), el("td", {class:"small round-task-detail"}, roundTaskDetail(task)))))))
        : el("div", {class:"empty"}, "暂无任务"));
      loaded = true; tasks.hidden = false;
      toggle.textContent = "收起任务"; toggle.setAttribute("aria-expanded", "true");
    } catch (err) {
      tasks.hidden = false; tasks.replaceChildren(el("div", {class:"error-box", role:"alert"}, err.message));
      toggle.textContent = "重试加载"; toggle.setAttribute("aria-expanded", "true");
    } finally { toggle.disabled = false; }
  }}, "查看任务");
  return el("section", {class:"round-card"},
    el("div", {class:"round-header"},
      el("div", {class:"round-heading"}, el("strong", {}, "第 " + round.round_no + " 轮"),
        el("span", {class:"muted small"}, round.kind === "verify" ? "验证" : "回归"),
        el("span", {class:"chip " + ({passed:"ok", failed:"bad", invalid:"warn"}[round.outcome] || "info")},
          {passed:"通过", failed:"失败", invalid:"无效"}[round.outcome] || "进行中")), toggle, retry),
    el("div", {class:"round-meta small muted"}, el("span", {}, "版本 " + (round.fix_version || "—")),
      el("span", {}, "通过 " + fmt(round.pass_count) + " · 失败 " + fmt(round.fail_count) + " · 无效 " + fmt(round.invalid_count),
        " · ", el("span", {class:"round-no-autofuse"}, "无AF融合 " + fmt(round.no_autofuse_count || 0)))), userPanel, tasks);
}
function evidenceVerdict(c) {
  const verdicts = {pass:["ok", "通过"], fail:["bad", "失败"], skip:["gray", "跳过"], invalid:["warn", "无效"]};
  const [cls, text] = verdicts[c.result] || ["gray", "未记录"];
  return el("span", {class:"chip " + cls}, text);
}
function caseList(cases, mode = "evidence") {
  const current = mode === "current";
  const headers = current ? ["用例", "芯片", "后端", "最新执行结果"]
    : ["用例", "芯片", "后端", "最新执行结果", "历史记录（当时）"];
  const currentStatus = c => c.head_function_status ? statusChip({backend:c.backend, function_status:c.head_function_status,
    fail_stage:c.head_fail_stage, accuracy_status:c.head_accuracy_status, accuracy_ref:c.head_accuracy_ref,
    invalid_reason:c.head_invalid_reason}) : "暂无结果";
  const source = c => ({verify:"候选包验证", regress:"候选包回归", fuzz:"普通执行", retest:"普通复测", import:"导入执行"}[c.run_kind] || "历史证据");
  return el("table", { class: "grid issue-cases" },
    el("thead", {}, el("tr", {}, headers.map(t => el("th", {}, t)))),
    el("tbody", {}, cases.map(c => el("tr", {},
      el("td", {}, el("a", { href: "#", class: "mono small", onclick: e => { e.preventDefault(); openCase(c.case_key); } }, c.case_key), me && current ? assignmentEditor(c.case_id, issueDrawer) : null),
      el("td", {}, archLabel(c.npu_arch)), el("td", {}, label(c.backend)),
      el("td", {}, el("div", {class:"issue-case-status"}, currentStatus(c)), !current && c.current_issue_id ?
        el("div", {class:"muted small issue-case-meta"}, el("a", {href:"#", onclick:e => {
          e.preventDefault(); issueDrawer(c.current_issue_id); }}, "当前问题 " + c.current_issue_id)) : null),
      ...(current ? [] : [el("td", {}, el("details", {},
        el("summary", {}, "查看历史"),
        el("div", {class:"muted small issue-case-meta"}, source(c)),
        el("div", {class:"issue-case-status"}, c.function_status ? statusChip(c) : "暂无结果"),
        el("div", {class:"issue-case-meta small"}, "当时对本问题的结论：", evidenceVerdict(c)),
        c.stale ? el("div", {class:"muted small"}, "旧图") : null,
        c.pick_reason ? el("div", {class:"muted small"}, c.pick_reason) : null))])))));
}
function lazyCaseSection(issueId, scope, title, immediate = false) {
  const content = el("div");
  const section = immediate ? el("section", {class:"issue-current-cases"}, content)
    : el("details", {}, el("summary", {}, title), content);
  let loading = false, loaded = false;
  const load = async () => {
    if (loading || loaded || (!immediate && !section.open)) return;
    loading = true;
    content.replaceChildren(el("div", {class:"muted", role:"status"}, "加载中…"));
    try {
      const query = scope === "regression" ? "role=regression" : "scope=" + scope;
      const page = await api("/api/issues/" + issueId + "/cases?" + query + "&limit=20");
      if (!section.isConnected) return;
      content.replaceChildren(caseSection(issueId, page, scope, title));
      loaded = true;
    } catch (err) {
      if (section.isConnected) content.replaceChildren(errorBox(err), el("button", {onclick:load}, "重试"));
    } finally { loading = false; }
  };
  section.addEventListener("toggle", load);
  if (immediate) queueMicrotask(load);
  return section;
}

function caseSection(issueId, page, scope, title) {
  const content = el("div", {class:"table-wrap"}, page.cases.length ? caseList(page.cases, scope === "current" ? "current" : "evidence")
    : el("div", {class:"muted"}, "无"));
  const next = el("button", {class:"icon-btn", onclick:async () => {
    const query = scope === "regression" ? "role=regression" : "scope=" + scope;
    const more = await api("/api/issues/" + issueId + "/cases?" + query + "&limit=20&after=" + page.next_cursor);
    content.append(caseList(more.cases, scope === "current" ? "current" : "evidence"));
    page = more; next.hidden = !page.next_cursor;
  }}, "加载更多");
  next.hidden = !page.next_cursor;
  return el("section", {}, el("h3", {}, title), content, next);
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
