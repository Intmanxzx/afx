"use strict";
// 问题发现: execution records grouped by case (expanded/pivot views) + manual retests.
import { el, store, BACKEND_LABEL, VIEW_KEY, COLS_KEY, api, qs, rkey, errorBox, label, archLabel, time, ns, clientUnavailableReason } from "./core.js";
import { resultFilterParams, RESULT_ITEMS } from "./result-filter.js";
import { select, stackBar, statusChip, pagination, paginatedList, operatorSummary, caseLabel } from "./widgets.js";
import { PAGES, go, render, caseDrawer, openCase } from "./router.js";
import { isAdmin, me, requireLogin } from "./auth.js";
import { showActionBar, hideActionBar, popMenu, openDrawer } from "./ui.js";

// Keep copied commands tied to the backend represented by the row.
export function replayCommand(caseKey, executions = []) {
  const target = executions.find(e => e.backend !== "cpu" &&
    (e.function_status === "fail" || e.accuracy_status === "fail" || e.status === "error"))
    || executions.find(e => e.backend !== "cpu") || executions[0];
  return target && target.backend ? "afx replay " + caseKey + " --backend " + target.backend
    : "afx replay " + caseKey;
}

export const COLUMNS = [
  ["user_id", "用户"], ["client", "节点"], ["backend", "后端"], ["npu_arch", "芯片"], ["status", "结果"], ["log_summary", "日志摘要"],
  ["compile_ns", "编译"], ["kernel_ns", "Kernel"], ["e2e_ns", "E2E"], ["run", "批次"], ["created_at", "时间"],
];
import { selectionStore, selectionControls } from './list-selection.js';
import { caseTable } from "./round-tasks.js";
const discoverySelection = selectionStore();
PAGES.discovery = async (root, params) => {
  const tabs = el("div", { class: "tabs" },
    el("button", { class: params.get("sub") !== "retests" ? "active" : "", onclick: () => go("discovery", {}) }, "执行记录"),
    el("button", { class: params.get("sub") === "retests" ? "active" : "", onclick: () => go("discovery", { sub: "retests" }) }, "复测记录"));
  root.append(tabs);
  if (params.get("sub") === "retests") return renderRetests(root, params);
  const filters = resultFilterParams(params, { comparison: false });
  const view = store.get(VIEW_KEY, "expanded");
  const visible = new Set(store.get(COLS_KEY, COLUMNS.map(c => c[0]).filter(k => k !== "client" && k !== "run")));
  const panel = el("section", { class: "panel" });
  root.append(panel);
  const filterKey = JSON.stringify([me?.user_id, filters]);
  const selected = discoverySelection.forFilter(filterKey);
  const table = el("div", { class: "table-wrap" });
  const list = paginatedList(table, page => go("discovery", { ...Object.fromEntries(params), page }), "用例");
  const colpick = el("div", { class: "colpick hidden" }, COLUMNS.map(([k, t]) => el("label", {},
    el("input", { type: "checkbox", checked: visible.has(k), onchange: e => { e.target.checked ? visible.add(k) : visible.delete(k); store.set(COLS_KEY, [...visible]); redraw(); } }), t)));
  const viewControls = el("div", { style: { marginLeft: "auto", display: "flex", gap: "8px", alignItems: "center" } },
    select([["expanded", "展开视图"], ["pivot", "后端透视"]], view, v => { store.set(VIEW_KEY, v); render(); }),
    el("button", { onclick: () => { colpick.classList.toggle("hidden"); if (colpick.classList.contains("hidden")) delete panel.dataset.custom; else panel.dataset.custom = "1"; } }, "显示列"));
  let groups = [];
  const selection = selectionControls({selected, panel, pageKeys:()=>groups.map(g=>g.case.case_key),
    allSelection:()=>api('/api/retest-plans', {method:'POST', body:{filters}}),
    onchange:()=>{redraw();updateBar();}});
  const clearSelection = selection.clear;
  selection.toolbar.append(viewControls);
  panel.append(el("p", {class:"muted small"}, "按数据筛选和搜索条件选择用例；选择全部包含所有分页，选中后点击复测 / 全量回归。"),
    selection.status, selection.toolbar, colpick, list.element);
  const requestedPage = Number(params.get("page") || 1);
  const pageNumber = Number.isSafeInteger(requestedPage) && requestedPage > 0 ? requestedPage : 1;
  const requestedLimit = Number(params.get("limit") || 20);
  const pageSize = [20, 50, 100].includes(requestedLimit) ? requestedLimit : 20;
  panel.append(el("div", {class:"toolbar"}, "每页", select([[20,"20"],[50,"50"],[100,"100"]], pageSize,
    limit => go("discovery", {...Object.fromEntries(params), limit, page:null}))));

  const load = async () => {
    const query = { ...filters, page: pageNumber, limit: pageSize };
    const page = await api("/api/cases" + qs({...query, view:"rows"}));
    groups = page.groups;
    redraw();
    list.update(page.page, page.total_pages, page.total, page.has_next);
    const countStatus = el("div");
    panel.append(countStatus);
    const loadCount = async () => {
      try {
        const count = await api("/api/cases" + qs({...query, view:"count"}));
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
  const updateBar = () => {
    const count = selection.count;
    if (count || selection.busy) panel.dataset.custom = "1"; else delete panel.dataset.custom;  // keep the selection through auto refresh
    if (!count) return hideActionBar();
    showActionBar(el("span", {}, `已选 ${count.toLocaleString()} 个用例`),
      el("button", { onclick: () => retestDrawer([...selected], groups, {plan: selection.plan, count}) }, "复测 / 全量回归"),
      isAdmin() ? el("button", { onclick: () => pinGlobal([...selected], selection.plan, count) }, "加入回归集") : null,
      el("button", { onclick: clearSelection }, "取消"));
  };
  const redraw = () => {
    table.replaceChildren(groups.length ? (view === "pivot" ? pivotTable(groups, selected, updateBar) : expandedTable(groups, visible, selected, updateBar))
      : el("div", { class: "empty" }, "没有匹配的用例"));
  };
  await load();
  updateBar();
};

function caseCell(group, selected, updateBar, rowSpan) {
  const c = group.case;
  const box = el("input", { type: "checkbox", checked: selected.plan ? !selected.has(c.case_key) : selected.has(c.case_key), "aria-label": "选择用例",
    onchange: e => { e.target.checked !== !!selected.plan ? selected.add(c.case_key) : selected.delete(c.case_key); updateBar(); } });
  const copyBtn = el("button", { class: "mini-btn" }, "复现命令");
  copyBtn.addEventListener("click", () => { if (!navigator.clipboard) return; navigator.clipboard.writeText(replayCommand(c.case_key, group.executions)); copyBtn.textContent = "已复制"; setTimeout(() => { copyBtn.textContent = "复现命令"; }, 1200); });
  const menuBtn = isAdmin() ? el("button", { class: "icon-btn", title: "更多操作", onclick: e => popMenu(e.currentTarget, [
    ["加入回归集", () => pinGlobal([c.case_key])],
  ]) }, "⋯") : null;
  return el("td", { class: "case-cell", rowspan: rowSpan },
    el("div", {}, box, " ", el("a", { href: "#", class: "mono", title: c.external_ref || c.case_key, onclick: e => { e.preventDefault(); caseDrawer(group); } }, caseLabel(c)), menuBtn),
    el("div", { class: "muted small" }, `${c.case_source} · ${c.is_dynamic ? "动态" : "静态"} · ${c.node_count ?? "?"} 节点 · ${c.dtypes || ""}`),
    operatorSummary(c.op_display, c.op_types),
    el("div", { class: "mini-actions" },
      el("button", { class: "mini-btn", onclick: () => retestDrawer([c.case_key], [group]) }, "复测"),
      copyBtn,
      el("button", { class: "mini-btn", onclick: () => caseDrawer(group) }, "查看详情")));
}
export function batchClasses(executions) {
  const order = [];
  for (const e of executions) if (!order.includes(e.run_id)) order.push(e.run_id);
  return id => "bt" + (order.indexOf(id) % 6);
}
export function latestByBackend(executions) {
  const latest = new Map();
  for (const execution of executions) {
    if (!latest.has(execution.backend)) latest.set(execution.backend, execution);
  }
  return [...latest.values()];
}
function expandedTable(groups, visible, selected, updateBar) {
  const cols = COLUMNS.filter(([k]) => visible.has(k));
  const body = el("tbody");
  for (const group of groups) {
    // Discovery shows one current record per backend; complete history remains
    // available from the case detail page.
    const rows = latestByBackend(group.executions);
    if (!rows.length) rows.push(null);
    const batchOf = batchClasses(group.executions);
    rows.forEach((e, i) => {
      const tr = el("tr", { class: i === 0 ? "group-start" : "" });
      if (i === 0) tr.append(caseCell(group, selected, updateBar, rows.length));
      if (!e) { tr.append(el("td", { colspan: cols.length, class: "muted" }, "暂无执行")); body.append(tr); return; }
      const cls = batchOf(e.run_id);
      for (const [k] of cols) tr.append(el("td", { class: cls + (k === cols[0][0] ? " batch" : "") }, execValue(e, k, group.case.case_key)));
      body.append(tr);
    });
  }
  return el("table", { class: "grid" }, el("thead", {}, el("tr", {}, el("th", {}, "用例"), cols.map(([, t]) => el("th", {}, t)))), body);
}
function executionLink(e, caseKey) {
  return el("a", { class: "execution-link", href: "#case?key=" + encodeURIComponent(caseKey) + "&exec=" + encodeURIComponent(e.exec_uuid),
    title: "查看执行详情", "aria-label": "查看执行详情" }, statusChip(e));
}
export function execValue(e, k, caseKey = e.case_key) {
  switch (k) {
    case "backend": return el("span", {}, label(e.backend), e.is_head ? null : el("span", { class: "muted small", title: "非当前结果（历史/复测/验证）" }, " ·历史"), e.stale_graph ? el("span", { class: "chip gray" }, "旧图") : null);
    case "status": return executionLink(e, caseKey);
    case "log_summary":
      if (e.function_status === "pass") return "";
      return el("span", { class: "small mono", title: e.log_summary || "" }, (e.log_summary || "未采集到错误日志").slice(0, 80));
    case "compile_ns": case "kernel_ns": case "e2e_ns": return ns(e[k]);
    case "run": return el("span", {}, `#${e.run_id}`, e.run_kind !== "fuzz" ? el("span", { class: "chip info", style: { marginLeft: "4px" } }, { retest: "复测", verify: "验证", regress: "回归", import: "导入" }[e.run_kind] || e.run_kind) : null);
    case "created_at": return el("span", { class: "small" }, time(e.created_at));
    case "npu_arch": return archLabel(e.npu_arch);
    case "user_id": return el("span", { "data-tooltip": e.user_id }, e.user_name || e.user_id);
    case "client": return e.client_name || "—";
    default: return e[k] ?? "—";
  }
}
function pivotTable(groups, selected, updateBar) {
  const backends = [...new Set(groups.flatMap(g => g.executions.map(e => e.backend)))].sort();
  const body = el("tbody");
  for (const group of groups) {
    const byRun = new Map();
    for (const e of latestByBackend(group.executions)) { const k = e.run_id; if (!byRun.has(k)) byRun.set(k, {}); byRun.get(k)[e.backend] = byRun.get(k)[e.backend] || e; }
    const runs = [...byRun.entries()];
    const batchOf = batchClasses(group.executions);
    (runs.length ? runs : [[null, {}]]).forEach(([run, cells], i) => {
      const tr = el("tr", { class: i === 0 ? "group-start" : "" });
      if (i === 0) tr.append(caseCell(group, selected, updateBar, Math.max(1, runs.length)));
      const any = Object.values(cells)[0];
      tr.append(el("td", { class: run ? batchOf(run) + " batch" : "" }, run ? `#${run}` : "—", any ? el("div", { class: "muted small" }, `${any.user_name || any.user_id} · ${any.client_name || ""} · ${time(any.created_at)}`) : null));
      for (const b of backends) { const e = cells[b]; tr.append(el("td", { class: run ? batchOf(run) : "" }, e ? el("div", {}, executionLink(e, group.case.case_key), el("div", { class: "muted small" }, e.kernel_ns ? "kernel " + ns(e.kernel_ns) : "")) : "—")); }
      body.append(tr);
    });
  }
  return el("table", { class: "grid" }, el("thead", {}, el("tr", {}, el("th", {}, "用例"), el("th", {}, "批次"), backends.map(b => el("th", {}, label(b))))), body);
}

export async function retestDrawer(keys, groups, options = {}) {
  if (!requireLogin("请先登录后操作")) return;
  let plan = options.plan;
  const known = new Set(groups.flatMap(g => g.executions.map(e => e.backend)).filter(b => b !== "cpu"));
  const chosenBackends = options.selectedBackends
    ? [...new Set(options.selectedBackends)]
    : options.backends ? [...options.backends] : (known.size ? [...known] : ["af-legacy"]);
  const reps = el("input", { type: "number", min: 1, max: 5, value: 1, style: { width: "80px" } });
  const choice = (name, text) => {
    const no = el("input", { type: "radio", name, value: "no", checked: "" });
    const yes = el("input", { type: "radio", name, value: "yes" });
    return {
      yes, no,
      get value() { return yes.checked ? "yes" : "no"; },
      element: el("div", { class: "toolbar", style: { gap: "12px" } },
        el("span", {}, text),
        el("label", {}, no, " 否"),
        el("label", {}, yes, " 是")),
    };
  };
  const updateCann = choice("retest-update-cann", "是否安装最新 CANN 包（toolkit + ops）");
  const updateTorch = choice("retest-update-torch-npu", "是否安装最新 torch_npu 包");
  const out = el("div");
  const envPanel = el("div");
  const envChecks = [];
  let usersReady = false;
  let submitted = false;
  const requestKey = rkey();
  const submit = async () => {
    if (submitted || !usersReady) return;
    const selectedEnvs = envChecks.filter(x => x.input.checked).map(x => x.client);
    if (!selectedEnvs.length) { out.replaceChildren(errorBox("至少选择一个复跑环境")); return; }
    const blocked = selectedEnvs.find(client => clientUnavailableReason(client));
    if (blocked) { out.replaceChildren(errorBox(clientUnavailableReason(blocked))); return; }
    if (new Set(selectedEnvs.map(c => c.npu_arch || "").filter(Boolean)).size > 1) {
      out.replaceChildren(errorBox("不能同时选择不同芯片版本的环境")); return;
    }
    const users = [...new Set(selectedEnvs.map(c => c.user_id))];
    const clientIds = selectedEnvs.map(c => c.client_id);
    submitted = true; submitButton.disabled = true;
    try {
      const components = [];
      if (updateCann.value === "yes") components.push("cann_toolkit", "cann_ops");
      if (updateTorch.value === "yes") components.push("torch_npu");
      if (components.length) {
        for (const client of selectedEnvs) {
          for (const component of components) {
            await api(`/api/admin/clients/${client.client_id}/component-update`, { method: "POST", body: {
              request_key: rkey(), component, mode: "latest" } });
          }
        }
        out.replaceChildren(el("div", { class: "muted small" }, "正在更新所选环境包，完成后再提交复测…"));
        const deadline = Date.now() + 30 * 60 * 1000;
        while (Date.now() < deadline) {
          const summary = await api("/api/ops/summary?scope=all");
          const byId = new Map((summary.clients || []).map(c => [c.client_id, c]));
          let allDone = true;
          for (const client of selectedEnvs) {
            const current = byId.get(client.client_id);
            if (!current) throw new Error("所选环境不存在");
            for (const component of components) {
              const target = current.component_targets?.[component];
              if (!target) { allDone = false; continue; }
              if (target.status === "failed") {
                throw new Error(`${current.display_name || current.machine_id || current.client_id} 更新 ${component} 失败：${target.message || "未知原因"}`);
              }
              if (target.status !== "success" && target.status !== "cancelled") allDone = false;
            }
          }
          if (allDone) break;
          await new Promise(resolve => setTimeout(resolve, 2000));
        }
        if (Date.now() >= deadline) throw new Error("环境更新超时，请稍后在环境管理页面查看");
        out.replaceChildren(el("div", { class: "muted small" }, "环境更新完成，正在提交复测…"));
      }
      const modelIds = [];
      const otherKeys = [];
      for (const key of keys) {
        const match = /^M:testdev:(\d+)$/.exec(key || "");
        if (match) modelIds.push(Number(match[1])); else otherKeys.push(key);
      }
      const results = [];
      let modelRunId = null;
      if (modelIds.length) {
        const run = await api('/api/testdev/runs', {method:'POST', body:{
          case_ids: [...new Set(modelIds)],
          environments: selectedEnvs.map(c => c.machine_id),
          label: `baize_复测_${new Date().toISOString().slice(0, 10)}`,
          run_kind: "retest",
        }});
        modelRunId = run.run?.run_id ?? null;
        results.push(el('div', {class:'chip ok'}, `已创建 Baize 复测批次 #${modelRunId ?? ""}，共 ${run.task_total ?? modelIds.length} 个任务`));
      }
      if (otherKeys.length) {
        if (!plan) {
          const source = options.previousBatch ? {previous_batch:options.previousBatch} : {cases:otherKeys};
          plan = (await api('/api/retest-plans', {method:'POST', body:source})).plan_id;
        }
        const res = await api('/api/retests', {method:'POST', body:{request_key:requestKey, plan_id:plan,
          ...(options.plan && otherKeys.length ? {exclude:otherKeys} : {}), user_ids:users, client_ids:clientIds, backends:chosenBackends,
          force:false, update_latest_result:false, repetitions:Number(reps.value) || 1}});
        results.push(el('div', {class:'chip ok'}, '已提交复测批次，首批已生成 ' + res.tasks + ' 个任务'));
      }
      out.replaceChildren(...results,
        el('div', {class:'toolbar'},
          modelRunId ? el('button', {onclick:()=>go('runs', {run: modelRunId})}, '查看复测详情') : null,
          otherKeys.length ? el('button', {onclick:()=>go('discovery', {sub:'retests'})}, '查看复测记录') : null));
    } catch (err) { submitted = false; submitButton.disabled = false; out.replaceChildren(errorBox(err)); }
  };
  const submitButton = el("button", { class: "primary", onclick: submit, disabled: !usersReady }, "提交复测");
  openDrawer(el("h2", {}, options.previousBatch ? "重新设置复测批次" : options.plan ? "复测选中的 " + options.count + " 个用例" : `复测 ${keys.length} 个用例`),
    el("div", { class: "muted small" }, options.plan ? "任务派发给对应芯片上在线的客户端，服务端将按当前筛选条件读取全部用例。复测结果会作为新批次出现在原用例下。" : "任务派发给对应芯片上在线的客户端，复测结果会作为新批次出现在原用例下。可选择是否更新相关用例最新结果。"),
    el("div", { class: "form-grid", style: { marginTop: "12px" } }, el("div", {}, "重复次数"), reps),
    el("div", { class: "muted small" }, "重复次数：同一用例在同一后端重复执行多次，用于确认失败是否稳定复现；普通复测保持 1 次即可。"),
    el("div", { class: "config-grid", style: { marginTop: "12px" } }, updateCann.element, updateTorch.element),
    envPanel, el("div", { class: "toolbar", style: { marginTop: "12px" } }, submitButton), out);
  envPanel.textContent = "正在加载复跑环境…";
  try {
    const data = await api("/api/ops/summary?scope=all");
    const clients = data.clients || [];
    const updateEnvAvailability = () => {
      const selected = envChecks.filter(x => x.input.checked);
      const arch = selected[0]?.client.npu_arch || "";
      for (const item of envChecks) {
        const mismatch = !item.input.checked && !!arch && !!item.client.npu_arch && item.client.npu_arch !== arch;
        item.input.disabled = Boolean(item.blocked || mismatch);
      }
    };
    const rows = clients.map(c => {
      const versions = c.backend_versions || {};
      const afVersion = versions.autofuse || versions.af || "未上报";
      const tfVersion = versions.tensorflow || versions.tf || "未上报";
      const torchNpuVersion = versions["torch-npu"] || versions.torch_npu || "未上报";
      const defaultChecked = options.clientIds ? options.clientIds.includes(c.client_id)
        : options.userIds ? options.userIds.includes(c.user_id) : c.user_id === me?.user_id;
      const reason = clientUnavailableReason(c);
      const input = el("input", { type: "checkbox", value: String(c.client_id), checked: reason ? null : defaultChecked, disabled: reason ? "" : null, "aria-label": "选择环境 " + (c.display_name || c.machine_id || c.client_id) });
      envChecks.push({ client: c, input, blocked: Boolean(reason) });
      input.addEventListener("change", updateEnvAvailability);
      return el("tr", {},
        el("td", {}, input),
        el("td", {}, el("strong", {}, c.display_name || c.hostname || c.machine_id || `环境 ${c.client_id}`),
          el("div", { class: "muted small mono" }, c.machine_id || "—")),
        el("td", { class: "small" }, afVersion),
        el("td", { class: "small" }, tfVersion),
        el("td", { class: "small" }, torchNpuVersion),
        el("td", {}, archLabel(c.npu_arch)),
        el("td", {}, reason ? el("span", { class: "chip gray" }, reason) : el("span", { class: "chip ok" }, "在线")));
    });
    updateEnvAvailability();
    envPanel.replaceChildren(el("h3", {}, "复跑环境"),
      el("div", { class: "muted small" }, "所选环境是允许领取的范围，不提前均分任务；不能同时选择不同芯片版本的环境。"),
      el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, ["选择", "环境名称", "AF版本", "TF版本", "Torch_npu版本", "架构", "状态"].map(t => el("th", {}, t)))),
        el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "7", class: "empty" }, "暂无可用环境"))]))));
    usersReady = true; submitButton.disabled = false;
  } catch (err) { envPanel.replaceChildren(errorBox(err)); }
}
export async function pinGlobal(keys, plan, count = keys.length) {
  const reason = prompt(`把 ${count} 个用例加入全局必选回归集，原因：`);
  if (reason === null) return;
  try { const r = await api("/api/regression/pins", { method: "POST", body: { request_key: rkey(), scope: "global", ...(plan ? {plan_id:plan,exclude:keys} : {case_keys:keys}), reason } }); alert(`已加入 ${r.pinned} 个用例`); }
  catch (err) { alert(err.message); }
}
const expandedRetestBatches = new Set();
const RETEST_PAGE_SIZE = 20;

function retestTaskTable(items) {
  return caseTable(items || [], {openCase, extra:[
    ['执行用户', task => task.assigned_user],
    ['执行记录', task => task.executions.map(x => el('a', {href:'#case?key=' + encodeURIComponent(task.case_key) + '&exec=' + encodeURIComponent(x.exec_uuid), class:'small'}, label(x.backend) + '详情')), 'case-executions'],
  ]});
}

function loadRetestBatch(container, batch, requestedBy) {
  let requestNo = 0;
  const load = async (page = 1) => {
    const request = ++requestNo;
    container.replaceChildren(el("div", { class: "muted small" }, "正在加载任务列表…"));
    try {
      const detail = await api("/api/retests/batch/" + encodeURIComponent(batch) + qs({ page, limit: RETEST_PAGE_SIZE, requested_by: requestedBy }));
      if (!container.isConnected || request !== requestNo) return;
      container.replaceChildren(
        el("div", { class: "muted small" }, (detail.assignments || []).map(a => a.user_id + ": " + a.tasks + " 个任务").join(" · ")),
        retestTaskTable(detail.items),
        pagination(detail.page, detail.pages, detail.tasks, targetPage => load(targetPage), "任务"));
    } catch (err) {
      if (!container.isConnected || request !== requestNo) return;
      container.replaceChildren(errorBox(err), el("button", { class: "mini-btn", onclick: () => load(page) }, "重试"));
    }
  };
  return load;
}

function loadIssueRoundTasks(container, r, done) {
  let requestNo = 0;
  const load = async (page = 1) => {
    const request = ++requestNo;
    container.replaceChildren(el("div", { class: "muted small" }, "正在加载任务列表…"));
    try {
      const detail = await api(`/api/issues/${encodeURIComponent(r.issue_id)}/rounds/${r.round_no}/tasks?page=${page}&limit=20`);
      const tasks = detail.tasks;
      if (!container.isConnected || request !== requestNo) return;
      const selected = new Set();
      const queued = tasks.filter(t => ["pending", "leased"].includes(t.status));
      const canRetest = !r.running && queued.length === 0 && tasks.length > 0;
      const actionable = canRetest ? tasks : queued;
      const submit = el("button", { class: "primary", disabled: true, onclick: async () => {
        if (!selected.size) return;
        if (canRetest) {
          const chosen = tasks.filter(t => selected.has(t.task_id));
          retestDrawer([...new Set(chosen.map(t => t.case_key))], [], {
            selectedBackends: [...new Set(chosen.map(t => t.backend).filter(Boolean))],
            userIds: r.participants || [],
          });
          return;
        }
        const retried = tasks.filter(t => selected.has(t.task_id) && t.retry_environment_key).length;
        const message = retried && retried === selected.size
          ? `撤销 ${selected.size} 个补跑任务并恢复补跑前的结论？`
          : `取消选中的 ${selected.size} 个排队任务？${retried ? `其中 ${retried} 个补跑任务会恢复补跑前的结论；` : ""}未执行的任务取消后本轮不会判定为通过。`;
        if (!confirm(message)) return;
        submit.disabled = true;
        try {
          const result = await api(`/api/issues/${encodeURIComponent(r.issue_id)}/rounds/${r.round_no}/cancel`,
            { method: "POST", body: { request_key: rkey(), round_no: r.round_no, task_ids: [...selected] } });
          container.prepend(el("div", { class: "chip ok" }, `已撤销补跑 ${result.reverted}，取消 ${result.cancelled}`));
          await done();
        } catch (err) { container.replaceChildren(errorBox(err), el("button", { class: "mini-btn", onclick: () => load(page) }, "重试")); }
        finally { submit.disabled = !selected.size; }
      } }, canRetest ? "批量复测选中用例" : "取消选中任务");
      container.replaceChildren(
        el("div", { class: "muted small" }, queued.length
          ? "勾选排队中的任务后取消。补跑产生的任务会恢复补跑前的结论；从未执行的任务取消后本轮记为无效，不会判定为通过。"
          : canRetest ? "勾选本轮用例后批量复测，查看它们在当前主线环境中的结果。复测会创建普通复测任务并作为新批次保留。"
          : "本轮没有任务。"),
        actionable.length ? submit : null,
        tasks.length ? el('div', {class:'table-wrap'}, caseTable(tasks, {
          openCase, openIssue: id => import('./page-repair.js').then(m => m.issueDrawer(id)),
          extra:[['执行用户', task => task.assigned_user],
            ...(actionable.length ? [[canRetest ? '批量复测' : '取消', task => actionable.includes(task) ? el('input', {type:'checkbox', 'aria-label':(canRetest ? '复测 ' : '取消 ') + task.case_key,
              onchange:event => {if (event.target.checked) selected.add(task.task_id); else selected.delete(task.task_id); submit.disabled = !selected.size;}}) : null, 'case-select']] : [])],
        }))
          : el("div", { class: "empty" }, "暂无任务"),
        pagination(detail.page, detail.total_pages, detail.total, load, "任务"));
    } catch (err) {
      if (!container.isConnected || request !== requestNo) return;
      container.replaceChildren(errorBox(err), el("button", { class: "mini-btn", onclick: () => load(page) }, "重试"));
    }
  };
  return load;
}

async function addRetestParticipants(batch, participants, updated) {
  const content = el('div', {}, '正在加载用户…');
  openDrawer(el('h2', {}, '添加参与用户'),
    el('p', { class: 'muted small' }, '新增用户的客户端可领取此批次待执行的任务。正在执行的任务和已有结果会保留。'), content);
  try {
    const data = await api('/api/retest-users');
    const existing = new Set(participants || []);
    const users = data.users.filter(u => u.status === 'active' && ['admin', 'developer'].includes(u.role));
    const checks = users.filter(u => !existing.has(u.user_id)).map(u =>
      el('input', { type: 'checkbox', value: u.user_id }));
    const out = el('div', { role: 'status' });
    const requestKey = rkey();
    const submit = el('button', { class: 'primary', disabled: !checks.length, onclick: async () => {
      const userIds = checks.filter(i => i.checked).map(i => i.value);
      if (!userIds.length) { out.replaceChildren(errorBox('至少选择一个参与用户')); return; }
      submit.disabled = true;
      try {
        const result = await api('/api/retests/batch/' + encodeURIComponent(batch) + '/participants',
          { method: 'POST', body: { request_key: requestKey, user_ids: userIds } });
        content.replaceChildren(el('div', { class: 'chip ok' }, `已添加 ${result.added} 个参与用户`));
        updated(result.participants);
      } catch (err) { submit.disabled = false; out.replaceChildren(errorBox(err)); }
    } }, '添加参与用户');
    content.replaceChildren(
      el('p', {}, '当前参与用户：' + ([...existing].join('、') || '无')),
      el('div', { class: 'toolbar' }, checks.map(input => el('label', {}, input, ' ', input.value))),
      checks.length ? submit : el('p', { class: 'muted small' }, '所有可用用户均已参与此批次。'), out);
  } catch (err) { content.replaceChildren(errorBox(err)); }
}

async function renderRetests(root, params) {
  const before = params.get('before');
  const records = await api('/api/retests' + qs({before,limit:21}));
  const rows = records.slice(0,20);
  const body = el("tbody");
  for (const r of rows) {
    const isRound = r.kind === "issue";
    const detailId = "retest-details-" + encodeURIComponent(JSON.stringify(isRound ? [r.issue_id, r.round_no] : [r.requested_by, r.batch]));
    const batchDetails = el("div", { class: "retest-details-inner" });
    const detail = el("tr", { class: "retest-details", id: detailId }, el("td", { colspan: 10 }, batchDetails));
    detail.hidden = !expandedRetestBatches.has(detailId);
    const loadBatch = isRound ? loadIssueRoundTasks(batchDetails, r, render) : loadRetestBatch(batchDetails, r.batch, r.requested_by);
    const canCancel = r.requested_by === me?.user_id || isAdmin();
    const participantLabel = el('div', { class: 'muted small' }, (isRound ? '执行用户：' : '参与用户：') + (r.participants || []).join('、'));
    const cancel = isRound
      ? (canCancel && r.running ? el('button', { class: 'mini-btn', onclick: async () => {
          detail.hidden = false; expandedRetestBatches.add(detailId); toggle.setAttribute("aria-expanded", "true");
          if (!loaded) { loaded = true; loadBatch(); }
        } }, '取消排队任务') : null)
      : el('button', { class: 'mini-btn', disabled: !r.running && r.state !== "active", onclick: async () => {
        if (!confirm('取消此批次所有待执行和执行中的任务？已完成结果会保留。客户端已开始的计算可能仍会运行至结束。')) return;
        cancel.disabled = true;
        try {
          await api('/api/retests/batch/' + encodeURIComponent(r.batch) + '/cancel',
            { method: 'POST', body: { request_key: rkey() } });
          render();
        } catch (err) { cancel.disabled = false; alert(err.message); }
      } }, '取消复测');
    const reset = !isRound && el('button', { class: 'mini-btn', disabled: !!r.running || r.state === "active", onclick: async () => {
      try {
        const config = await api('/api/retests/batch/' + encodeURIComponent(r.batch) + '/configuration');
        retestDrawer([], [], { previousBatch:config.previous_batch, selectedBackends: config.backends, userIds: config.user_ids, force: config.force });
      } catch (err) { alert(err.message); }
    } }, '重新设置');
    const participants = el('div', {}, participantLabel,
      r.requested_by === me?.user_id ? cancel : null, r.requested_by === me?.user_id ? reset : null,
      !isRound && r.requested_by === me?.user_id ? el('button', { class: 'mini-btn',
        onclick: () => addRetestParticipants(r.batch, r.participants, users => {
          r.participants = users; participantLabel.textContent = '参与用户：' + users.join('、');
        }) }, '添加参与用户') : null);
    let loaded = false;
    if (!detail.hidden) { loaded = true; loadBatch(); }
    const toggle = el("button", { class: "retest-batch-toggle mono small", "aria-controls": detailId,
      "aria-expanded": String(!detail.hidden), title: isRound ? r.title || r.issue_id : r.batch, onclick: () => {
        detail.hidden = !detail.hidden;
        if (detail.hidden) expandedRetestBatches.delete(detailId);
        else {
          expandedRetestBatches.add(detailId);
          if (!loaded) { loaded = true; loadBatch(); }
        }
        toggle.setAttribute("aria-expanded", String(!detail.hidden));
      } }, el("span", { class: "retest-chevron", "aria-hidden": "true" }, "▶"),
      isRound ? `${r.issue_id} · ${({verify: "验证", regress: "回归"})[r.round_kind] || "轮次"} 第 ${r.round_no} 轮` :
        (r.batch || "").replace(/^([\da-f]{8})(?:-[\da-f]{4}){3}-[\da-f]{12}$/i, "$1"));
    const waiting = r.waiting_environment ? el('div', { class: 'small' }, el('span', { class: 'chip warn',
      "data-tooltip": "补跑任务要求在原环境执行，但当前没有能提供该环境的在线客户端。展开列表查看差异，可取消或撤销这些任务。" }, '等待原环境 ' + r.waiting_environment)) : null;
    body.append(el("tr", {}, el("td", {}, toggle, el("div", { class: "muted small" }, (isRound ? "责任人：" : "提交人：") + r.requested_by),
        isRound && r.issue_status ? el("div", { class: "muted small" }, "问题状态：" + ({open:"待领取", claimed:"已领取", verifying:"验证中", regressing:"回归中", summarizing:"待总结", resolved:"已解决", closed:"已关闭"})[r.issue_status] || r.issue_status) : null,
        participants), el("td", {}, time(r.created_at)),
      el("td", {}, r.tasks, r.state === 'cancelled' ? el('span',{class:'chip'},'已取消') : null,
        r.skipped_without_arch ? el('div',{class:'small muted'},'无芯片记录 '+r.skipped_without_arch+' 项') : null, r.cases ? el("div", {class:"small muted"}, "已扫描 " + r.processed + "/" + r.cases + " 用例") : null), el("td", {}, r.running, waiting), el("td", {}, r.passed), el("td", {}, r.failed), el("td", {}, r.skipped || 0), el("td", {}, r.unknown || 0), el("td", {}, r.invalid),
      el("td", { style: { minWidth: "160px" } }, el("div", { class: "hbar", style: { gridTemplateColumns: "1fr" } },
        stackBar([["c-uns", r.cancelled || 0, "已取消"], ["c-uns", r.skipped || 0, "跳过"], ["c-uns", r.unknown || 0, "未知"], ["c-pass", r.passed, "通过"], ["c-func", r.failed, "失败"], ["c-uns", r.invalid, "无效"], ["c-acc", r.running, "进行中"]], r.tasks)))), detail);
  }
  root.append(el("section", { class: "panel" }, el("h2", {}, "全部复测"),
    el('div',{class:'toolbar'},
      before ? el('button',{onclick:()=>go('discovery',{sub:'retests'})},'最新批次') : null,
      records.length>20 ? el('button',{onclick:()=>go('discovery',{sub:'retests',before:rows.at(-1).record_id})},'较早批次') : null),
    rows.length ? el("table", { class: "grid" }, el("thead", {}, el("tr", {}, ["批次", "提交时间", "任务", "进行中", "通过", "失败", "跳过", "未知", "无效", "进度"].map(t => el("th", {}, t)))), body)
      : el("div", { class: "empty" }, "还没有复测记录。在执行记录中选中用例后点击“复测”。")));
}
