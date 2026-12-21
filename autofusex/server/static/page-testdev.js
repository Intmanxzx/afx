"use strict";
// test-dev 用例执行：下载仓库、按 import 识别框架、未知框架人工选择、按框架创建执行任务。
import { el, api, time, fmt, errorBox } from "./core.js";
import { PAGES } from "./router.js";

const FRAMEWORK_LABEL = { TF: "TF", PyTorch: "PyTorch", UNKNOWN: "未知" };

function frameworkChip(value) {
  const cls = value === "TF" ? "ok" : value === "PyTorch" ? "info" : "warn";
  return el("span", { class: "chip " + cls }, FRAMEWORK_LABEL[value] || value || "未知");
}

PAGES.testdev = async (root, params) => {
  const state = {
    framework: params.get("framework") || "",
    q: params.get("q") || "",
    page: Number(params.get("page") || 1),
    selected: new Set(),
    choices: new Map(),
    runId: params.get("run") ? Number(params.get("run")) : null,
  };
  const notice = el("div", { class: "muted small", role: "status" });
  const error = el("div", { class: "muted small", role: "alert" });
  const listBox = el("div");
  const runsBox = el("div");
  const detailBox = el("div");

  const repo = el("input", { placeholder: "仓库地址（留空使用 test-dev 默认地址）", value: params.get("repo") || "" });
  const ref = el("input", { placeholder: "分支/commit，默认 master", value: params.get("ref") || "master" });
  const suite = el("input", { placeholder: "suite，默认 AutoFuse", value: params.get("suite") || "AutoFuse" });
  const limit = el("input", { type: "number", min: "0", max: "100000", value: params.get("limit") || "500", style: { width: "100px" } });
  const syncBtn = el("button", { class: "primary", type: "button", onclick: async () => {
    syncBtn.disabled = true; error.textContent = ""; notice.textContent = "同步中…";
    try {
      const body = { ref: ref.value.trim() || "master", suite: suite.value.trim() || "AutoFuse", limit: Number(limit.value || 0) };
      if (repo.value.trim()) body.repo = repo.value.trim();
      const result = await api("/api/testdev/sync", { method: "POST", body });
      notice.textContent = `已同步 commit ${result.commit.slice(0, 12)}，枚举 ${fmt(result.total)} 条，入库 ${fmt(result.synced)} 条`;
      await loadCases();
    } catch (err) { error.replaceChildren(errorBox(err)); }
    finally { syncBtn.disabled = false; }
  } }, "同步 test-dev");

  const frameworkSelect = el("select", {}, ...[["", "全部框架"], ["TF", "TF"], ["PyTorch", "PyTorch"], ["UNKNOWN", "未知"]].map(([v, t]) => el("option", { value: v, selected: state.framework === v ? "" : null }, t)));
  frameworkSelect.value = state.framework;
  frameworkSelect.addEventListener("change", () => { state.framework = frameworkSelect.value; state.page = 1; loadCases(); });
  const searchInput = el("input", { placeholder: "搜索路径或 case 名称", value: state.q });
  searchInput.addEventListener("keydown", e => { if (e.key === "Enter") { state.q = searchInput.value.trim(); state.page = 1; loadCases(); } });
  const searchBtn = el("button", { type: "button", onclick: () => { state.q = searchInput.value.trim(); state.page = 1; loadCases(); } }, "查询");

  async function loadCases() {
    listBox.replaceChildren(el("div", { class: "muted" }, "加载中…"));
    try {
      const query = new URLSearchParams({ page: String(state.page), limit: "100" });
      if (state.framework) query.set("framework", state.framework);
      if (state.q) query.set("q", state.q);
      const page = await api("/api/testdev/cases?" + query.toString());
      renderCases(page);
    } catch (err) { listBox.replaceChildren(errorBox(err)); }
  }

  function renderCases(page) {
    const rows = page.cases.map(c => {
      const checkbox = el("input", { type: "checkbox", "aria-label": "选择 " + c.case_name, onchange: e => {
        if (e.target.checked) state.selected.add(c.case_id); else state.selected.delete(c.case_id);
        updateRunButton();
      } });
      checkbox.checked = state.selected.has(c.case_id);
      let frameworkCell;
      if (c.framework === "UNKNOWN") {
        const select = el("select", {}, el("option", { value: "" }, "请选择"), el("option", { value: "TF" }, "TF"), el("option", { value: "PyTorch" }, "PyTorch"));
        select.value = state.choices.get(c.case_id) || "";
        select.addEventListener("change", () => state.choices.set(c.case_id, select.value));
        frameworkCell = el("div", {}, frameworkChip("UNKNOWN"), " ", select, " ",
          el("button", { class: "mini-btn", type: "button", onclick: async () => {
            const value = select.value;
            if (!value) { error.replaceChildren(el("span", { class: "dialog-error" }, "请先选择框架")); return; }
            try {
              await api(`/api/testdev/cases/${c.case_id}/framework`, { method: "POST", body: { framework: value } });
              state.choices.delete(c.case_id);
              notice.textContent = `已保存 ${c.case_name} 的框架为 ${value}`;
              await loadCases();
            } catch (err) { error.replaceChildren(errorBox(err)); }
          } }, "保存"));
      } else {
        frameworkCell = frameworkChip(c.framework);
      }
      return el("tr", {},
        el("td", {}, checkbox),
        el("td", {}, el("div", { class: "mono small" }, c.path), el("div", { class: "muted small" }, `${c.suite} / ${c.iter_name} / ${c.feature_name}`)),
        el("td", {}, frameworkCell),
        el("td", { class: "small" }, el("div", { class: "mono" }, c.source_commit.slice(0, 12)), el("div", { class: "muted" }, time(c.updated_at))),
      );
    });
    listBox.replaceChildren(
      el("div", { class: "toolbar" }, el("span", { class: "muted small" }, `共 ${fmt(page.total)} 条，第 ${page.page} 页`)),
      el("div", { class: "table-wrap" }, el("table", { class: "grid" },
        el("thead", {}, el("tr", {}, ["选择", "用例", "框架", "来源版本 / 更新时间"].map(t => el("th", {}, t)))),
        el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "4", class: "empty" }, "暂无 test-dev 用例，请先点击“同步 test-dev”。"))]))),
    );
    updateRunButton();
  }

  const runBtn = el("button", { class: "primary", type: "button", onclick: async () => {
    error.textContent = "";
    const caseIds = [...state.selected];
    if (!caseIds.length) { error.replaceChildren(el("span", { class: "dialog-error" }, "请先勾选用例")); return; }
    const frameworks = {};
    for (const id of caseIds) if (state.choices.get(id)) frameworks[String(id)] = state.choices.get(id);
    runBtn.disabled = true;
    try {
      const result = await api("/api/testdev/runs", { method: "POST", body: { case_ids: caseIds, frameworks } });
      state.selected.clear();
      state.choices.clear();
      state.runId = result.run.run_id;
      notice.textContent = `已创建批次 ${result.run.run_id}，共 ${result.tasks.length} 个任务`;
      await Promise.all([loadRuns(), loadRunDetail(result.run.run_id)]);
    } catch (err) { error.replaceChildren(errorBox(err)); }
    finally { runBtn.disabled = false; updateRunButton(); }
  } }, "执行选中");
  function updateRunButton() {
    runBtn.disabled = state.selected.size === 0;
    runBtn.textContent = state.selected.size ? `执行选中（${state.selected.size}）` : "执行选中";
  }

  async function loadRuns() {
    try {
      const data = await api("/api/testdev/runs");
      runsBox.replaceChildren(
        el("h3", {}, "执行批次"),
        data.runs.length ? el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["批次", "状态", "创建人", "创建时间", "操作"].map(t => el("th", {}, t)))),
          el("tbody", {}, data.runs.map(run => el("tr", {},
            el("td", { class: "mono" }, "#" + run.run_id),
            el("td", {}, el("span", { class: "chip " + (run.status === "done" ? "ok" : "info") }, run.status)),
            el("td", {}, run.created_by),
            el("td", { class: "small" }, time(run.created_at)),
            el("td", {}, el("button", { class: "mini-btn", type: "button", onclick: () => loadRunDetail(run.run_id) }, "查看任务")),
          )))
        )) : el("div", { class: "muted" }, "暂无执行批次"));
    } catch (err) { runsBox.replaceChildren(errorBox(err)); }
  }

  async function loadRunDetail(runId) {
    try {
      const detail = await api(`/api/testdev/runs/${runId}`);
      state.runId = runId;
      detailBox.replaceChildren(
        el("h3", {}, `批次 #${runId} 任务`),
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["任务", "用例", "下发框架", "状态", "结果", "领取机器"].map(t => el("th", {}, t)))),
          el("tbody", {}, detail.tasks.map(task => el("tr", {},
            el("td", { class: "mono" }, "#" + task.task_id),
            el("td", {}, el("div", { class: "mono small" }, task.case_path), el("div", { class: "muted small" }, task.source_commit.slice(0, 12))),
            el("td", {}, frameworkChip(task.framework)),
            el("td", {}, el("span", { class: "chip " + (task.status === "done" ? "ok" : task.status === "claimed" ? "info" : "gray") }, task.status)),
            el("td", {}, task.result || "—"),
            el("td", {}, task.claimed_by || "—"),
          )))
        ))
      );
    } catch (err) { detailBox.replaceChildren(errorBox(err)); }
  }

  root.append(
    el("section", { class: "panel" },
      el("h2", {}, "用例执行 · test-dev"),
      el("p", { class: "muted small" }, "从 gitcode 下载 test-dev 用例，按源码 import 识别框架：tensorflow → TF，torch → PyTorch；无法识别时请人工选择后再执行。执行任务会把框架下发给执行端。"),
      el("div", { class: "toolbar" }, el("label", {}, "仓库 ", repo), el("label", {}, "分支 ", ref), el("label", {}, "suite ", suite), el("label", {}, "同步条数 ", limit), syncBtn),
      notice, error,
    ),
    el("section", { class: "panel" },
      el("div", { class: "toolbar" }, el("label", {}, "框架 ", frameworkSelect), searchInput, searchBtn, el("span", { class: "spacer" }), runBtn),
      listBox,
    ),
    el("section", { class: "panel" }, runsBox, detailBox),
  );
  await Promise.all([loadCases(), loadRuns()]);
  if (state.runId) await loadRunDetail(state.runId);
};
