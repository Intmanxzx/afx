"use strict";
// 用例执行：参考 baize-workbench.html 的用例执行台，支持 Baize 用例同步、按 import 识别框架、
// 未知框架人工选择、编辑/重置/导入、操作记录以及按框架创建执行任务。
import { el, api, time, fmt, errorBox } from "./core.js";
import { PAGES, go } from "./router.js";
import { isAdmin } from "./auth.js";
import { openDrawer, closeDrawer } from "./ui.js";

const FRAMEWORK_LABEL = { TF: "TF", PyTorch: "PyTorch", UNKNOWN: "未知" };

function frameworkChip(value) {
  const cls = value === "TF" ? "ok" : value === "PyTorch" ? "info" : "warn";
  return el("span", { class: "chip " + cls }, FRAMEWORK_LABEL[value] || value || "未知");
}

function dialog(title, body, onConfirm, confirmLabel = "确认") {
  const dlg = el("dialog", { class: "testdev-dialog" });
  const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
  const close = el("button", { type: "button", onclick: () => dlg.close() }, "取消");
  const confirm = el("button", { class: "primary", type: "button", onclick: async () => {
    confirm.disabled = true; error.hidden = true; error.textContent = "";
    try { await onConfirm(); dlg.close(); }
    catch (err) { error.textContent = err.message || String(err); error.hidden = false; }
    finally { confirm.disabled = false; }
  } }, confirmLabel);
  dlg.append(el("h2", {}, title), body, error, el("div", { class: "toolbar" }, confirm, close));
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg);
  dlg.showModal();
  return dlg;
}

function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const a = el("a", { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

PAGES.testdev = async (root, params) => {
  const state = {
    tab: Number(params.get("tab") || 0),
    sub: params.get("sub") || "batch",
    framework: params.get("framework") || "",
    q: params.get("q") || "",
    page: Number(params.get("page") || 1),
    limit: Number(params.get("limit") || 100),
    selected: new Set(),
    choices: new Map(),
    detailRun: params.get("run") ? Number(params.get("run")) : null,
    runPage: 1,
    syncInfo: null,
  };
  const view = el("div");
  root.append(view);

  // ---------------- 用例执行 ----------------
  async function drawCases() {
    let clients = [];
    try { clients = await api("/api/clients"); } catch { /* ignore */ }
    const notice = el("div", { class: "muted small", role: "status" });
    const error = el("div", { class: "muted small", role: "alert" });
    const listBox = el("div");
    const syncBtn = !isAdmin() ? null : el("button", { class: "primary td-sync", type: "button", onclick: async () => {
      syncBtn.disabled = true; error.replaceChildren(); notice.textContent = "同步中…";
      try {
        const result = await api("/api/testdev/sync", { method: "POST", body: { ref: "master", suite: "", limit: 0 } });
        notice.textContent = `已同步 ${result.commit.slice(0, 12)}：枚举 ${fmt(result.total)} 条，入库 ${fmt(result.synced)} 条`;
        await loadCases();
      } catch (err) { error.replaceChildren(errorBox(err)); }
      finally { syncBtn.disabled = false; }
    } }, "同步最新用例");

    const searchInput = el("input", { value: state.q, placeholder: "搜索用例编号或文件名", "aria-label": "搜索用例" });
    searchInput.addEventListener("keydown", e => { if (e.key === "Enter") { state.q = searchInput.value.trim(); state.page = 1; applyFilter(); loadCases(); } });
    const frameworkChoices = [["", "全部框架"], ["TF", "TF"], ["PyTorch", "PyTorch"], ["UNKNOWN", "未知"]];
    const frameworkInputs = frameworkChoices.map(([value, text]) => el("label", {},
      el("input", { type: "radio", name: "td-framework-filter", value, checked: state.framework === value ? "" : null }), " ", text));
    const filterValue = el("span", { class: "filter-value" });
    function filterSummary() {
      const parts = [];
      if (state.q) parts.push(`搜索：${state.q}`);
      if (state.framework) parts.push(`框架：${(frameworkChoices.find(([v]) => v === state.framework) || ["", state.framework])[1]}`);
      return parts.length ? parts.join("；") : "搜索 / 筛选用例";
    }
    function applyFilter() {
      const checked = filterInputs.querySelector('input[name="td-framework-filter"]:checked');
      state.framework = checked ? checked.value : "";
      filterValue.textContent = filterSummary();
      filterValue.classList.toggle("placeholder", !state.q && !state.framework);
    }
    const filterDetails = el("details", { class: "multi-filter td-filter" },
      el("summary", { "aria-label": "搜索与筛选" }, filterValue),
      el("div", { class: "filter-menu" },
        el("div", { class: "filter-groups" },
          el("fieldset", {}, el("legend", {}, "关键词"), searchInput),
          el("fieldset", {}, el("legend", {}, "框架"), frameworkInputs)),
        el("div", { class: "bar" },
          el("button", { class: "primary", type: "button", onclick: () => {
            state.q = searchInput.value.trim(); state.page = 1; applyFilter(); filterDetails.open = false; loadCases();
          } }, "应用"),
          el("button", { type: "button", onclick: () => {
            searchInput.value = ""; state.q = ""; state.framework = ""; state.page = 1;
            frameworkInputs[0].querySelector("input").checked = true;
            applyFilter(); filterDetails.open = false; loadCases();
          } }, "清空"))));
    const filterInputs = filterDetails.querySelector(".filter-groups");
    filterValue.textContent = filterSummary();
    filterValue.classList.toggle("placeholder", !state.q && !state.framework);

    const importBtn = el("button", { class: "mini-btn", type: "button", onclick: openImport }, "导入用例");
    const resetAllBtn = !isAdmin() ? null : el("button", { class: "primary", type: "button", onclick: () => resetCases([], true) }, "重置全部用例");
    const runBtn = el("button", { class: "primary", type: "button", onclick: openRunDialog }, "批跑选中");
    const runAllBtn = el("button", { class: "primary", type: "button", onclick: openRunAllDialog }, "全量批跑");

    const tableBox = el("div");
    listBox.append(tableBox);
    let pageData = { cases: [], total: 0, page: 1 };

    function updateSelected() {
      runBtn.textContent = state.selected.size ? `批跑选中（${state.selected.size}）` : "批跑选中";
    }
    function redrawCases() {
      listBox._cases = pageData.cases;
      const rows = pageData.cases.map(c => {
        const checkbox = el("input", { type: "checkbox", "aria-label": "选中 " + c.case_name, onchange: e => {
          if (e.target.checked) state.selected.add(c.case_id); else state.selected.delete(c.case_id);
          updateSelected();
        } });
        checkbox.checked = state.selected.has(c.case_id);
        let frameworkCell;
        if (c.classified_by === "pending") {
          frameworkCell = el("span", { class: "chip gray" }, "待识别");
        } else if (c.framework === "UNKNOWN") {
          const select = el("select", {}, el("option", { value: "" }, "请选择"), el("option", { value: "tf" }, "TF"), el("option", { value: "pytorch" }, "PyTorch"));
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
        const sourceLabel = c.source_type === "imported" ? "导入" : "Baize";
        const baselineChip = c.baseline_status === "same" ? el("span", { class: "chip ok", title: "内容与代码仓当前基线一致" }, "与代码仓一致")
          : c.baseline_status === "modified" ? el("span", { class: "chip warn", title: "内容已被修改，可点击重置恢复基线" }, "已修改")
          : c.baseline_status === "pending" ? el("span", { class: "chip gray" }, "待识别")
          : el("span", { class: "chip warn" }, "导入");
        const actions = el("div", { class: "td-row-actions" },
          el("button", { class: "mini-btn primary", type: "button", onclick: () => openEdit(c) }, "编辑"),
          c.source_type === "imported" ? null : el("button", { class: "mini-btn", type: "button", onclick: () => resetCases([c.case_id], false) }, "重置"),
        );
        return el("tr", {},
          el("td", {}, checkbox),
          el("td", { title: c.path }, el("strong", { title: c.path }, c.case_name)),
          el("td", {}, frameworkCell),
          el("td", {}, el("span", { class: "chip " + (c.source_type === "imported" ? "warn" : "") }, sourceLabel), ` v${c.revision} `, baselineChip),
          el("td", {}, actions),
          el("td", {}, el("button", { class: "mini-btn", type: "button", onclick: () => openHistory(c) }, "操作记录")),
        );
      });
      const allSelected = pageData.cases.length > 0 && pageData.cases.every(c => state.selected.has(c.case_id));
      const someSelected = pageData.cases.some(c => state.selected.has(c.case_id));
      const selectAllBox = el("input", { type: "checkbox", "aria-label": "全选当前页", title: "全选 / 取消全选当前页" });
      selectAllBox.checked = allSelected;
      selectAllBox.indeterminate = someSelected && !allSelected;
      selectAllBox.addEventListener("change", e => {
        for (const c of pageData.cases) {
          if (e.target.checked) state.selected.add(c.case_id); else state.selected.delete(c.case_id);
        }
        redrawCases();
      });
      const totalPages = Math.max(1, Math.ceil(pageData.total / state.limit));
      const sizeSelect = el("select", { "aria-label": "每页条数" }, ...[20, 50, 100, 200].map(n => el("option", { value: String(n) }, `每页 ${n} 条`)));
      sizeSelect.value = String(state.limit);
      sizeSelect.addEventListener("change", () => { state.limit = Number(sizeSelect.value); state.page = 1; loadCases(); });
      tableBox.replaceChildren(
        el("div", { class: "table-wrap" }, el("table", { class: "grid td-table" },
          el("thead", {}, el("tr", {}, [el("th", {}, selectAllBox), ...["用例", "框架", "来源 / 版本", "操作", "操作记录"].map(t => el("th", {}, t))])),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "6", class: "empty" }, "暂无用例，请先同步 Baize 或导入用例。"))]))),
        el("div", { class: "toolbar td-pager" },
          el("span", { class: "muted small" }, `共 ${fmt(pageData.total)} 条，每页 ${state.limit} 条，第 ${pageData.page} / ${totalPages} 页`),
          el("span", { class: "td-spacer" }),
          sizeSelect,
          el("button", { class: "mini-btn", type: "button", disabled: pageData.page <= 1 ? "" : null, onclick: () => { state.page = Math.max(1, state.page - 1); loadCases(); } }, "上一页"),
          el("button", { class: "mini-btn", type: "button", disabled: pageData.page >= totalPages ? "" : null, onclick: () => { state.page += 1; loadCases(); } }, "下一页")),
      );
      updateSelected();
    }
    async function loadCases() {
      tableBox.replaceChildren(el("div", { class: "muted" }, "加载中…"));
      try {
        const query = new URLSearchParams({ page: String(state.page), limit: String(state.limit) });
        if (state.framework) query.set("framework", state.framework);
        if (state.q) query.set("q", state.q);
        pageData = await api("/api/testdev/cases?" + query.toString());
        redrawCases();
      } catch (err) { tableBox.replaceChildren(errorBox(err)); }
    }
    async function openEdit(c) {
      let source;
      try { source = (await api(`/api/testdev/cases/${c.case_id}`)).source; }
      catch (err) { error.replaceChildren(errorBox(err)); return; }
      const textarea = el("textarea", { id: "td-edit-source", spellcheck: "false", autocomplete: "off", autocapitalize: "off", autocorrect: "off", wrap: "off" });
      textarea.value = source;
      let editor = null;
      const editError = el("p", { class: "dialog-error", role: "alert", hidden: "" });
      const save = el("button", { class: "primary", type: "button", onclick: async () => {
        save.disabled = true; editError.hidden = true; editError.textContent = "";
        try {
          if (editor) editor.save();
          const value = textarea.value;
          if (value === source) throw new Error("用例内容未变化。");
          await api(`/api/testdev/cases/${c.case_id}/edit`, { method: "POST", body: { source: value } });
          notice.textContent = `已保存 ${c.case_name}，框架按最新源码重新识别。`;
          closeDrawer();
          await loadCases();
        } catch (err) { editError.textContent = err.message || String(err); editError.hidden = false; }
        finally { save.disabled = false; }
      } }, "保存版本");
      const cancel = el("button", { type: "button", onclick: () => closeDrawer() }, "取消");
      openDrawer(
        el("h2", {}, "编辑用例"),
        el("p", { class: "muted small" }, `${c.case_name} · v${c.revision} · 仅支持修改 Python 源码`),
        el("label", { class: "td-edit-field" }, "Python 源码", textarea),
        editError,
        el("div", { class: "toolbar td-edit-actions" }, save, cancel));
      if (typeof CodeMirror !== "undefined") {
        editor = CodeMirror.fromTextArea(textarea, { mode: "python", lineNumbers: true, indentUnit: 4, tabSize: 4, lineWrapping: false });
        editor.setSize(null, 520);
      }
    }
    async function openHistory(c) {
      let data;
      try { data = await api(`/api/testdev/cases/${c.case_id}/history`); }
      catch (err) { error.replaceChildren(errorBox(err)); return; }
      const rows = data.history.map(h => el("tr", {},
        el("td", { class: "small" }, time(h.at)),
        el("td", {}, h.actor),
        el("td", {}, h.action),
        el("td", {}, el("details", {}, el("summary", {}, "查看修改内容"),
          el("strong", {}, "修改前"), el("pre", {}, h.before || "—"), el("strong", {}, "修改后"), el("pre", {}, h.after || "—"))),
      ));
      dialog("用例操作记录", el("div", {},
        el("p", {}, el("strong", {}, c.case_name), ` · 当前 v${c.revision}`),
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["操作时间", "操作人", "操作类型", "修改内容"].map(t => el("th", {}, t)))),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "4", class: "empty" }, "暂无操作记录"))]))),
      ), async () => {}, "关闭");
    }
    function openImport() {
      const file = el("input", { type: "file", accept: ".py", required: "" });
      const body = el("div", {}, el("label", {}, "选择 Python 文件", file),
        el("p", { class: "muted small" }, "导入用例进入固定来源“导入”，框架按源码 import 自动识别；全部重置不会影响导入用例。"));
      dialog("导入用例", body, async () => {
        const f = file.files[0];
        if (!f) throw new Error("请选择 Python 文件");
        if (!f.name.toLowerCase().endsWith(".py") || f.size > 524288) throw new Error("请选择不超过 512 KiB 的 Python 文件");
        const source = await f.text();
        await api("/api/testdev/import", { method: "POST", body: { name: f.name, source } });
        notice.textContent = `已导入 ${f.name}`;
        await loadCases();
      }, "导入");
    }
    function resetCases(caseIds, all) {
      const count = all ? "全部基线用例" : `${caseIds.length} 条用例`;
      dialog("重置用例", el("p", {}, `将重置 ${count}；导入用例会被跳过。历史版本和操作记录保留。`), async () => {
        const result = await api("/api/testdev/reset", { method: "POST", body: all ? { all: true } : { case_ids: caseIds } });
        notice.textContent = `已重置 ${result.applied} 条，跳过 ${result.skipped} 条导入用例。`;
        state.selected.clear();
        await loadCases();
      }, "确认重置");
    }
    function environmentField() {
      const box = el("fieldset", { class: "td-env-field" }, el("legend", {}, "执行环境（可多选，至少选择一个，且芯片版本需一致）"));
      if (!clients.length) {
        box.append(el("p", { class: "muted small" }, "暂无可用客户端，无法执行；请先注册客户端。"));
      }
      const inputs = [];
      const updateAvailability = () => {
        const selected = inputs.filter(item => item.input.checked);
        const arch = selected[0]?.arch;
        for (const item of inputs) {
          item.input.disabled = !item.input.checked && !!arch && !!item.arch && item.arch !== arch;
        }
      };
      for (const c of clients) {
        const input = el("input", { type: "checkbox", name: "td-run-env", value: c.machine_id });
        const arch = c.npu_arch || "";
        inputs.push({ input, arch });
        input.addEventListener("change", updateAvailability);
        box.append(el("label", { class: "td-env-option" },
          input,
          " ", el("strong", {}, c.display_name || c.hostname || c.machine_id),
          el("small", { class: "muted" }, ` ${c.machine_id} · ${c.npu_arch || "—"} · AFX ${c.afx_version || "—"}`)));
      }
      return box;
    }
    function selectedEnvironments(dlg) {
      const selected = [...dlg.querySelectorAll('input[name="td-run-env"]:checked')];
      const values = selected.map(el => el.value);
      if (!values.length) throw new Error("请至少选择一个执行环境");
      const arches = new Set(selected.map(el => {
        const client = clients.find(c => c.machine_id === el.value);
        return client?.npu_arch || "";
      }).filter(Boolean));
      if (arches.size > 1) throw new Error("不能同时选择不同芯片版本的环境");
      return values;
    }
    function openRunDialog() {
      const caseIds = [...state.selected];
      if (!caseIds.length) { error.replaceChildren(el("span", { class: "dialog-error" }, "请先勾选要执行的用例")); return; }
      const frameworks = {};
      for (const id of caseIds) if (state.choices.get(id)) frameworks[String(id)] = state.choices.get(id);
      const label = el("input", { value: `baize_批跑_${new Date().toISOString().slice(0, 10)}`, maxlength: "80" });
      let dlg;
      dlg = dialog("提交批跑", el("div", {},
        el("p", {}, `${caseIds.length} 条用例；提交时冻结用例版本与框架。`),
        environmentField(),
        el("label", {}, "批跑名称", label),
        el("p", { class: "muted small" }, "执行任务按框架下发：TF → tf 环境，PyTorch → inductor 环境；未知框架需先选择。"),
      ), async () => {
        const environments = selectedEnvironments(dlg);
        const result = await api("/api/testdev/runs", { method: "POST", body: { case_ids: caseIds, frameworks, label: label.value.trim(), environments } });
        state.selected.clear(); state.choices.clear();
        notice.textContent = `已创建批次 #${result.run.run_id}，共 ${fmt(result.task_count ?? result.tasks.length)} 个任务`;
        go("runs", { run: result.run.run_id });
      }, "提交批次");
    }

    function openRunAllDialog() {
      const scope = [state.q ? `关键词：${state.q}` : "", state.framework ? `框架：${state.framework}` : ""].filter(Boolean).join("，") || "全部 Baize 用例";
      const label = el("input", { value: `baize_全量批跑_${new Date().toISOString().slice(0, 10)}`, maxlength: "80" });
      let dlg;
      dlg = dialog("全量批跑", el("div", {},
        el("p", {}, `将按当前筛选条件提交：${scope}`),
        environmentField(),
        el("p", { class: "muted small" }, "只提交已识别为 TF/PyTorch 的用例；未知框架和待识别用例会跳过并在结果中显示数量。"),
        el("label", {}, "批跑名称", label),
      ), async () => {
        const environments = selectedEnvironments(dlg);
        const body = { all_cases: true, label: label.value.trim(), environments };
        if (state.q) body.q = state.q;
        if (state.framework) body.framework = state.framework;
        const result = await api("/api/testdev/runs", { method: "POST", body });
        notice.textContent = `已创建全量批次 #${result.run.run_id}：任务 ${fmt(result.task_count)}，跳过未知 ${fmt(result.skipped_unknown)}，待识别 ${fmt(result.skipped_pending)}`;
        go("runs", { run: result.run.run_id });
      }, "提交全量批跑");
    }

    view.append(
      el("div", { class: "section-head td-head" },
        el("div", {}, el("h2", {}, "Baize 用例")),
        el("div", { class: "td-head-actions" }, ...[syncBtn, resetAllBtn, runAllBtn, runBtn].filter(Boolean))),
      el("div", { class: "panel td-toolbar-panel" },
        el("div", { class: "td-filter-row" }, filterDetails, importBtn),
        el("div", { class: "td-status" }, notice, error), listBox),
    );
    await loadCases();
  }

  await drawCases();
};
