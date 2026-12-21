"use strict";
// 执行记录：按 baize-workbench.html 重构批跑记录 / 用例执行记录，默认仅看当前用户。
import { el, api, time, fmt, errorBox } from "./core.js";
import { PAGES, go } from "./router.js";
import { isAdmin, me } from "./auth.js";
import { openDrawer } from "./ui.js";

const FRAMEWORK_LABEL = { TF: "TF", PyTorch: "PyTorch" };

function frameworkChip(value) {
  const cls = value === "TF" ? "ok" : value === "PyTorch" ? "info" : "warn";
  return el("span", { class: "chip " + cls }, FRAMEWORK_LABEL[value] || value || "—");
}

function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const a = el("a", { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

PAGES.runs = async (root, params) => {
  const state = {
    sub: params.get("sub") === "cases" ? "cases" : "batch",
    scope: "mine",
    detailRun: params.get("run") ? Number(params.get("run")) : null,
    runPage: 1,
    casePage: Number(params.get("page") || 1),
  };
  const tabs = el("nav", { class: "subtabs", role: "tablist", "aria-label": "执行记录视图" });
  const toolbar = el("div", { class: "toolbar td-runs-toolbar" });
  const view = el("div");
  root.append(tabs, toolbar, view);

  function renderTabs() {
    tabs.replaceChildren(
      el("button", { type: "button", role: "tab", "aria-selected": String(state.sub === "batch"), onclick: () => { state.sub = "batch"; state.detailRun = null; renderTabs(); draw(); } }, "批跑记录"),
      el("button", { type: "button", role: "tab", "aria-selected": String(state.sub === "cases"), onclick: () => { state.sub = "cases"; state.detailRun = null; renderTabs(); draw(); } }, "用例执行记录"),
    );
  }
  function renderToolbar() {
    const scopeText = el("span", { class: "muted small" }, state.scope === "mine" ? `仅显示我的执行记录（${me?.user_id || ""}）` : "显示全部用户的执行记录");
    toolbar.replaceChildren(scopeText);
    if (isAdmin()) {
      const checkbox = el("input", { type: "checkbox", onchange: e => { state.scope = e.target.checked ? "all" : "mine"; state.detailRun = null; state.runPage = 1; state.casePage = 1; renderToolbar(); draw(); } });
      checkbox.checked = state.scope === "all";
      toolbar.append(el("label", { class: "td-scope-toggle" }, checkbox, " 查看全部用户"));
    }
  }
  function draw() {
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

  function openEnvDetail(run, clients) {
    const stats = run.environment_stats || [];
    const rows = stats.map(item => el("tr", {},
      el("td", {}, envLabel(item.environment, clients), el("div", { class: "muted small mono" }, item.environment)),
      el("td", {}, fmt(item.case_count)),
      el("td", {}, fmt(item.execution_count)),
    ));
    openDrawer(
      el("h2", {}, "执行环境详情"),
      el("p", { class: "muted" }, `批次：${run.label || `批次 ${run.run_id}`}`),
      el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, ["执行环境", "执行用例数", "执行数量"].map(t => el("th", {}, t)))),
        el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "3", class: "empty" }, "暂无环境执行记录"))]))),
    );
  }

  async function loadBatchList() {
    view.replaceChildren(el("div", { class: "panel" }, el("div", { class: "muted" }, "加载中…")));
    try {
      const [data, clients] = await Promise.all([
        api(`/api/testdev/runs?limit=200&scope=${state.scope}`),
        api("/api/clients").catch(() => []),
      ]);
      const rows = data.runs.map(run => {
        const envs = Array.isArray(run.environments) ? run.environments : [];
        return el("tr", {},
          el("td", {},
            el("button", { class: "run-link", type: "button", onclick: () => { state.detailRun = run.run_id; state.runPage = 1; draw(); } }, run.label || `批次 ${run.run_id}`)),
          el("td", {},
            envs.length ? el("div", {}, envs.map(id => el("div", { class: "small" }, envLabel(id, clients))),
              el("button", { class: "mini-btn", type: "button", style: { marginTop: "4px" }, onclick: () => openEnvDetail(run, clients) }, "查看详情")) : "—"),
          el("td", {}, fmt(run.task_total)),
          el("td", {}, fmt((run.passed || 0) + (run.failed || 0))),
          el("td", {}, fmt(run.passed)),
          el("td", {}, fmt(run.failed)),
          el("td", {}, fmt(run.pending)),
          el("td", {}, el("span", { class: "chip " + (run.status === "done" ? "ok" : run.status === "running" ? "info" : "gray") }, `${({ done: "已完成", running: "执行中", pending: "排队中" }[run.status] || run.status)} ${(run.passed || 0) + (run.failed || 0)}/${run.task_total}`)),
          el("td", {}, el("button", { class: "mini-btn primary", type: "button", onclick: () => { state.detailRun = run.run_id; state.runPage = 1; draw(); } }, "查看详情")),
          el("td", { class: "small" }, time(run.created_at)),
        );
      });
      view.replaceChildren(el("div", { class: "panel" },
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["批次", "执行环境", "执行数量", "已完成", "成功数量", "失败数量", "待执行", "状态", "操作", "批跑时间"].map(t => el("th", {}, t)))),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "10", class: "empty" }, "暂无批跑记录"))])))));
    } catch (err) { view.replaceChildren(el("div", { class: "panel" }, errorBox(err))); }
  }

  async function drawRunDetail(runId) {
    view.replaceChildren(el("div", { class: "panel" }, el("div", { class: "muted" }, "加载中…")));
    try {
      const detail = await api(`/api/testdev/runs/${runId}?page=${state.runPage}&limit=100`);
      const tasks = detail.tasks;
      const totalTasks = detail.task_total;
      const totalPages = Math.max(1, Math.ceil(totalTasks / 100));
      const cards = el("div", { class: "grid" }, ...[
        ["执行数量", detail.task_total], ["已完成", detail.completed], ["成功数量", detail.passed],
        ["失败数量", detail.failed], ["待执行", detail.pending],
      ].map(([label, value]) => el("div", { class: "card" }, el("small", {}, label), el("br"), el("strong", {}, value))));
      const rows = tasks.map(task => el("tr", {},
        el("td", { title: task.case_path }, el("strong", { class: "mono small" }, task.case_path.split("/").pop()), el("div", { class: "muted small" }, task.source_commit.slice(0, 12))),
        el("td", {}, frameworkChip(task.framework)),
        el("td", {}, el("span", { class: "chip " + (task.status === "done" ? (task.result === "pass" ? "ok" : "warn") : task.status === "claimed" ? "info" : "gray") },
          task.status === "done" ? (task.result === "pass" ? "成功" : "失败") : task.status === "claimed" ? "执行中" : "待执行")),
        el("td", {}, task.result || "—"),
        el("td", {}, task.claimed_by || "—"),
        el("td", {}, task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadText(`${runId}-${task.task_id}.log`, task.log || "") }, "下载日志") : "—"),
      ));
      const envs = Array.isArray(detail.run.environments) ? detail.run.environments : [];
      const envStats = detail.run.environment_stats || [];
      view.replaceChildren(el("div", { class: "panel" },
        el("div", { class: "bar" }, el("button", { type: "button", onclick: () => { state.detailRun = null; draw(); } }, "← 返回批跑记录")),
        el("p", { class: "muted" }, `批次：${detail.run.label || "未命名批次"}　批跑时间：${time(detail.run.created_at)}　完成时间：${time(detail.run.finished_at)}${envs.length ? "　环境：" + envs.join("、") : ""}`),
        cards,
        envStats.length ? el("div", {}, el("h3", { class: "section-label" }, "各环境执行情况"),
          el("div", { class: "table-wrap" }, el("table", { class: "grid" },
            el("thead", {}, el("tr", {}, ["执行环境", "执行用例数", "执行数量"].map(t => el("th", {}, t)))),
            el("tbody", {}, envStats.map(item => el("tr", {},
              el("td", { class: "mono small" }, item.environment),
              el("td", {}, fmt(item.case_count)),
              el("td", {}, fmt(item.execution_count)))))))) : null,
        el("h3", { class: "section-label" }, "逐用例执行记录"),
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["用例 / 快照", "框架", "批跑状态", "结果", "执行机器", "操作"].map(t => el("th", {}, t)))),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "6", class: "empty" }, "暂无任务"))]))),
        el("div", { class: "toolbar td-pager" },
          el("span", { class: "muted small" }, `共 ${fmt(totalTasks)} 个任务，第 ${detail.page} / ${totalPages} 页`),
          el("span", { class: "td-spacer" }),
          el("button", { class: "mini-btn", type: "button", disabled: detail.page <= 1 ? "" : null, onclick: () => { state.runPage = Math.max(1, state.runPage - 1); draw(); } }, "上一页"),
          el("button", { class: "mini-btn", type: "button", disabled: detail.page >= totalPages ? "" : null, onclick: () => { state.runPage += 1; draw(); } }, "下一页")),
      ));
    } catch (err) { view.replaceChildren(el("div", { class: "panel" }, errorBox(err))); }
  }

  async function loadCaseExecutionList() {
    view.replaceChildren(el("div", { class: "panel" }, el("div", { class: "muted" }, "加载中…")));
    try {
      const data = await api(`/api/testdev/task-records?scope=${state.scope}&page=${state.casePage}&limit=100`);
      const totalPages = Math.max(1, Math.ceil(data.total / 100));
      const rows = data.cases.map(task => el("tr", {},
        el("td", { title: task.case_path }, el("strong", { class: "mono small" }, task.case_path.split("/").pop()), el("div", { class: "muted small" }, task.case_path)),
        el("td", {},
          el("button", { class: "run-link", type: "button", onclick: () => go("runs", { run: task.run_id }) }, task.run_label || `批次 ${task.run_id}`),
          ),
        el("td", {}, frameworkChip(task.framework)),
        el("td", {}, el("span", { class: "chip " + (task.status === "done" ? (task.result === "pass" ? "ok" : "warn") : task.status === "claimed" ? "info" : "gray") },
          task.status === "done" ? (task.result === "pass" ? "成功" : "失败") : task.status === "claimed" ? "执行中" : "待执行")),
        el("td", {}, task.result || "—"),
        el("td", {}, task.status === "done" ? el("button", { class: "mini-btn", type: "button", onclick: () => downloadText(`${task.run_id}-${task.task_id}.log`, task.log || "") }, "下载日志") : "—"),
        el("td", { class: "small" }, time(task.run_created_at)),
      ));
      view.replaceChildren(el("div", { class: "panel" },
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["用例 / 快照", "批跑执行名称 / 编号", "框架", "批跑状态", "结果", "操作", "批跑时间"].map(t => el("th", {}, t)))),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "7", class: "empty" }, "暂无用例执行记录"))]))),
        el("div", { class: "toolbar td-pager" },
          el("span", { class: "muted small" }, `共 ${fmt(data.total)} 条，第 ${data.page} / ${totalPages} 页`),
          el("span", { class: "td-spacer" }),
          el("button", { class: "mini-btn", type: "button", disabled: data.page <= 1 ? "" : null, onclick: () => { state.casePage = Math.max(1, state.casePage - 1); draw(); } }, "上一页"),
          el("button", { class: "mini-btn", type: "button", disabled: data.page >= totalPages ? "" : null, onclick: () => { state.casePage += 1; draw(); } }, "下一页")),
      ));
    } catch (err) { view.replaceChildren(el("div", { class: "panel" }, errorBox(err))); }
  }

  renderTabs();
  renderToolbar();
  draw();
};
