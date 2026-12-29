"use strict";
// 用例执行：参考 baize-workbench.html 的用例执行台，支持 Baize 用例同步、按 import 识别框架、
// 未知框架人工选择、编辑/重置/导入、操作记录以及按框架创建执行任务。
import { el, api, time, fmt, errorBox, clientUnavailableReason, agentStatusChip, batchLabel } from "./core.js";
import { PAGES, go } from "./router.js";
import { isAdmin, requireLogin } from "./auth.js";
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
    filters: {
      q: params.get("q") || "",
      directory: params.get("directory") || "",
      framework: (params.get("framework") || "").split(",").map(v => v.trim()).filter(Boolean),
      repo: (params.get("repo_consistent") || "").split(",").map(v => v.trim()).filter(Boolean),
    },
    page: Number(params.get("page") || 1),
    limit: Number(params.get("limit") || 20),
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
    const toastBody = el("div", { class: "td-toast-body" });
    const toast = el("div", { class: "td-toast hidden", role: "status", "aria-live": "polite" }, toastBody,
      el("button", { type: "button", class: "td-toast-close", "aria-label": "关闭提示", onclick: () => hideToast() }, "×"));
    let toastTimer = null;
    function hideToast() {
      clearTimeout(toastTimer); toastTimer = null;
      toast.classList.add("hidden");
    }
    function showToast(content, { error = false, autoHide = true } = {}) {
      clearTimeout(toastTimer); toastTimer = null;
      toastBody.replaceChildren(content);
      toast.classList.toggle("error", error);
      toast.classList.remove("hidden");
      if (autoHide) toastTimer = setTimeout(() => { if (toast.isConnected) hideToast(); }, 5000);
    }
    const showNotice = (text, options) => showToast(document.createTextNode(text), options);
    const showError = (value, options) => showToast(
      value instanceof Node ? value : value instanceof Error ? errorBox(value) : document.createTextNode(String(value)),
      { error: true, ...options });
    const listBox = el("div");
    const syncBtn = !isAdmin() ? null : el("button", { class: "primary td-sync", type: "button", onclick: async () => {
      if (!requireLogin("请先登录后再操作")) return;
      syncBtn.disabled = true; showNotice("同步中…", { autoHide: false });
      try {
        const result = await api("/api/testdev/sync", { method: "POST", body: { ref: "master", suite: "AutoFuse", limit: 0 } });
        showNotice(`已同步 ${result.commit.slice(0, 12)}：枚举 ${fmt(result.total)} 条，入库 ${fmt(result.synced)} 条`);
        await loadCases();
      } catch (err) { showError(err); }
      finally { syncBtn.disabled = false; }
    } }, "同步最新用例");

    const FILTER_FIELDS = [
      { key: "q", label: "用例", type: "text", placeholder: "输入用例编号、文件名或路径", maxlength: 256 },
      { key: "directory", label: "用例目录", type: "text", placeholder: "输入目录关键字，多个词用空格或 / 分隔", maxlength: 256 },
      { key: "framework", label: "框架", type: "enum", options: [
        { value: ["TF"], label: "TF" }, { value: ["PyTorch"], label: "PyTorch" }, { value: ["UNKNOWN"], label: "未知" },
      ] },
      { key: "repo", label: "代码仓一致性", type: "enum", options: [
        { value: ["yes"], label: "是" }, { value: ["no"], label: "否" },
      ] },
    ];
    const frameworkLabel = value => ({ TF: "TF", PyTorch: "PyTorch", UNKNOWN: "未知" }[value] || value);
    const syncFilterUrl = () => {
      const raw = location.hash.replace(/^#/, "");
      const query = new URLSearchParams(raw.includes("?") ? raw.slice(raw.indexOf("?") + 1) : "");
      if (state.filters.q) query.set("q", state.filters.q); else query.delete("q");
      if (state.filters.directory) query.set("directory", state.filters.directory); else query.delete("directory");
      if (state.filters.framework.length) query.set("framework", state.filters.framework.join(",")); else query.delete("framework");
      if (state.filters.repo.length) query.set("repo_consistent", state.filters.repo.join(",")); else query.delete("repo_consistent");
      const queryText = query.toString();
      history.replaceState(null, "", "#testdev" + (queryText ? "?" + queryText : ""));
    };
    const filterSearch = el("input", { type: "search", readonly: true, placeholder: "点击选择筛选条件（可多选）", "aria-label": "筛选用例", autocomplete: "off", "aria-expanded": "false" });
    const filterPanel = el("div", { class: "issue-filter-panel hidden", role: "listbox" });
    const filterChips = el("div", { class: "issue-filter-chips" });
    const filterBackdrop = el("div", { class: "issue-filter-backdrop hidden", onclick: closeFilterPanel });
    const filterBox = el("div", { class: "issue-filter-box" }, filterSearch, filterBackdrop, filterPanel);
    const filterBar = el("div", { class: "toolbar td-filter" }, filterBox, filterChips);
    let openField = null;
    function renderFilterChips() {
      const chips = [];
      const chip = (text, remove) => el("span", { class: "issue-filter-chip" }, text,
        el("button", { type: "button", class: "issue-filter-chip-x", "aria-label": "移除 " + text,
          onclick: event => { event.stopPropagation(); remove(); } }, "×"));
      const change = () => { state.page = 1; syncFilterUrl(); loadCases(); renderFilterChips(); };
      const removeTokens = (key, values) => { state.filters[key] = state.filters[key].filter(v => !values.includes(v)); change(); };
      if (state.filters.q) chips.push(chip("用例：" + state.filters.q, () => { state.filters.q = ""; change(); }));
      if (state.filters.directory) chips.push(chip("用例目录：" + state.filters.directory, () => { state.filters.directory = ""; change(); }));
      for (const field of FILTER_FIELDS) {
        if (field.type !== "enum") continue;
        for (const option of field.options) {
          if (option.value.every(v => state.filters[field.key].includes(v))) {
            chips.push(chip(field.label + "：" + option.label, () => removeTokens(field.key, option.value)));
          }
        }
      }
      filterChips.replaceChildren(...chips);
    }
    function fieldCount(field) {
      if (field.type === "text") return state.filters[field.key] ? 1 : 0;
      return field.options.filter(option => option.value.every(v => state.filters[field.key].includes(v))).length;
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
          state.page = 1; syncFilterUrl(); loadCases(); renderFilterChips(); openField = null; renderFilterPanel();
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
            state.page = 1; syncFilterUrl(); loadCases(); renderFilterChips(); openField = null; renderFilterPanel();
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

    const importBtn = el("button", { class: "mini-btn", type: "button", onclick: openImport }, "导入用例");
    const resetAllBtn = !isAdmin() ? null : el("button", { class: "primary", type: "button", onclick: () => resetCases([], true) }, "重置全部用例");
    const runBtn = el("button", { class: "primary", type: "button", onclick: openRunDialog }, "批跑选中");
    const nameRunBtn = el("button", { class: "primary", type: "button", onclick: openNameRunDialog }, "按用例名批跑");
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
              if (!requireLogin("请先登录后再操作")) return;
              const value = select.value;
              if (!value) { showError(el("span", { class: "dialog-error" }, "请先选择框架")); return; }
              try {
                await api(`/api/testdev/cases/${c.case_id}/framework`, { method: "POST", body: { framework: value } });
                state.choices.delete(c.case_id);
                showNotice(`已保存 ${c.case_name} 的框架为 ${value}`);
                await loadCases();
              } catch (err) { showError(err); }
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
          el("td", {}, el("span", { class: "chip " + (c.source_type === "imported" ? "warn" : "") }, sourceLabel), " ", baselineChip),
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
      const jumpInput = el("input", { type: "number", min: "1", max: String(totalPages), value: String(pageData.page), "aria-label": "跳转页码", style: { width: "64px" } });
      const jumpPage = () => { state.page = Math.min(totalPages, Math.max(1, parseInt(jumpInput.value, 10) || 1)); loadCases(); };
      jumpInput.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); jumpPage(); } });
      tableBox.replaceChildren(
        el("div", { class: "table-wrap" }, el("table", { class: "grid td-table td-case-table" },
          el("thead", {}, el("tr", {}, [el("th", {}, selectAllBox), ...["用例", "框架", "来源 / 代码仓一致性", "操作", "操作记录"].map(t => el("th", {}, t))])),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "6", class: "empty" }, "暂无用例，请先同步 Baize 或导入用例。"))]))),
        el("div", { class: "toolbar td-pager" },
          el("span", { class: "muted small" }, `共 ${fmt(pageData.total)} 条，每页 ${state.limit} 条，第 ${pageData.page} / ${totalPages} 页`),
          el("span", { class: "td-spacer" }),
          sizeSelect,
          el("button", { class: "mini-btn", type: "button", disabled: pageData.page <= 1 ? "" : null, onclick: () => { state.page = Math.max(1, state.page - 1); loadCases(); } }, "上一页"),
          el("button", { class: "mini-btn", type: "button", disabled: pageData.page >= totalPages ? "" : null, onclick: () => { state.page += 1; loadCases(); } }, "下一页"),
          el("span", { class: "muted small" }, "跳至"), jumpInput, el("span", { class: "muted small" }, "页"),
          el("button", { class: "mini-btn", type: "button", onclick: jumpPage }, "跳转")),
      );
      updateSelected();
    }
    async function loadCases() {
      tableBox.replaceChildren(el("div", { class: "muted" }, "加载中…"));
      try {
        const query = new URLSearchParams({ page: String(state.page), limit: String(state.limit) });
        if (state.filters.framework.length) query.set("framework", state.filters.framework.join(","));
        if (state.filters.repo.length) query.set("repo_consistent", state.filters.repo.join(","));
        if (state.filters.q) query.set("q", state.filters.q);
        if (state.filters.directory) query.set("directory", state.filters.directory);
        pageData = await api("/api/testdev/cases?" + query.toString());
        redrawCases();
      } catch (err) { tableBox.replaceChildren(errorBox(err)); }
    }
    async function openEdit(c) {
      if (!requireLogin("请先登录后再操作")) return;
      let source;
      try { source = (await api(`/api/testdev/cases/${c.case_id}`)).source; }
      catch (err) { showError(err); return; }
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
          showNotice(`已保存 ${c.case_name}，框架按最新源码重新识别。`);
          closeDrawer();
          await loadCases();
        } catch (err) { editError.textContent = err.message || String(err); editError.hidden = false; }
        finally { save.disabled = false; }
      } }, "保存版本");
      const cancel = el("button", { type: "button", onclick: () => closeDrawer() }, "取消");
      openDrawer(
        el("h2", {}, "编辑用例"),
        el("p", { class: "muted small" }, `${c.case_name} · 仅支持修改 Python 源码`),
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
      catch (err) { showError(err); return; }
      const rows = data.history.map(h => el("tr", {},
        el("td", { class: "small" }, time(h.at)),
        el("td", {}, h.actor),
        el("td", {}, h.action),
        el("td", {}, el("details", {}, el("summary", {}, "查看修改内容"),
          el("strong", {}, "修改前"), el("pre", {}, h.before || "—"), el("strong", {}, "修改后"), el("pre", {}, h.after || "—"))),
      ));
      dialog("用例操作记录", el("div", {},
        el("p", {}, el("strong", {}, c.case_name)),
        el("div", { class: "table-wrap" }, el("table", { class: "grid" },
          el("thead", {}, el("tr", {}, ["操作时间", "操作人", "操作类型", "修改内容"].map(t => el("th", {}, t)))),
          el("tbody", {}, rows.length ? rows : [el("tr", {}, el("td", { colspan: "4", class: "empty" }, "暂无操作记录"))]))),
      ), async () => {}, "关闭");
    }
    function openImport() {
      if (!requireLogin("请先登录后再操作")) return;
      const file = el("input", { type: "file", accept: ".py", required: "" });
      const body = el("div", {}, el("label", {}, "选择 Python 文件", file),
        el("p", { class: "muted small" }, "导入用例进入固定来源“导入”，框架按源码 import 自动识别；全部重置不会影响导入用例。"));
      dialog("导入用例", body, async () => {
        const f = file.files[0];
        if (!f) throw new Error("请选择 Python 文件");
        if (!f.name.toLowerCase().endsWith(".py") || f.size > 524288) throw new Error("请选择不超过 512 KiB 的 Python 文件");
        const source = await f.text();
        await api("/api/testdev/import", { method: "POST", body: { name: f.name, source } });
        showNotice(`已导入 ${f.name}`);
        await loadCases();
      }, "导入");
    }
    function resetCases(caseIds, all) {
      if (!requireLogin("请先登录后再操作")) return;
      const count = all ? "全部基线用例" : `${caseIds.length} 条用例`;
      dialog("重置用例", el("p", {}, `将重置 ${count}；导入用例会被跳过。历史版本和操作记录保留。`), async () => {
        showNotice("重置中…", { autoHide: false });
        let result;
        try {
          result = await api("/api/testdev/reset", { method: "POST", body: all ? { all: true } : { case_ids: caseIds } });
        } catch (err) { hideToast(); throw err; }
        showNotice(`已重置 ${result.applied} 条，跳过 ${result.skipped} 条导入用例。`);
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
          const mismatch = !item.input.checked && !!arch && !!item.arch && item.arch !== arch;
          item.input.disabled = Boolean(item.blocked || mismatch);
        }
      };
      for (const c of clients) {
        const reason = clientUnavailableReason(c);
        const input = el("input", { type: "checkbox", name: "td-run-env", value: c.machine_id, disabled: reason ? "" : null });
        const arch = c.npu_arch || "";
        inputs.push({ input, arch, blocked: Boolean(reason) });
        input.addEventListener("change", updateAvailability);
        box.append(el("label", { class: "td-env-option" + (reason ? " unavailable" : "") },
          input,
          " ", el("strong", {}, c.display_name || c.hostname || c.machine_id),
          el("small", { class: "muted" }, ` ${c.machine_id} · ${c.npu_arch || "—"} · AFX ${c.afx_version || "—"}`),
          el("span", { style: { marginLeft: "6px" } }, agentStatusChip(c)),
          reason ? el("span", { class: "chip gray", style: { marginLeft: "6px" } }, reason) : null));
      }
      if (!clients.some(c => !clientUnavailableReason(c))) {
        box.append(el("p", { class: "muted small" }, "当前没有可执行用例的环境；请确认客户端在线、已升级并启动用例执行。"));
      }
      return box;
    }
    function selectedEnvironments(dlg) {
      const selected = [...dlg.querySelectorAll('input[name="td-run-env"]:checked')];
      const unavailable = selected.map(el => clients.find(c => c.machine_id === el.value)).filter(c => c && clientUnavailableReason(c));
      if (unavailable.length) throw new Error(clientUnavailableReason(unavailable[0]));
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
      if (!requireLogin("请先登录后再操作")) return;
      const caseIds = [...state.selected];
      if (!caseIds.length) { showError(el("span", { class: "dialog-error" }, "请先勾选要执行的用例")); return; }
      const frameworks = {};
      for (const id of caseIds) if (state.choices.get(id)) frameworks[String(id)] = state.choices.get(id);
      const label = el("input", { value: batchLabel("批跑", caseIds.length), maxlength: "80", placeholder: "留空自动生成" });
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
        showNotice(`已创建批次 #${result.run.run_id}，共 ${fmt(result.task_count ?? result.tasks.length)} 个任务`);
        go("runs", { run: result.run.run_id });
      }, "提交批次");
    }

    function openNameRunDialog() {
      if (!requireLogin("请先登录后再操作")) return;
      const namesBox = el("textarea", { class: "mono", rows: "10", spellcheck: "false", autocomplete: "off",
        placeholder: "一行一个用例执行名称，不带 .py\n例如:\ntc_af_tf_0001\ntc_af_torch_0001" });
      const label = el("input", { value: batchLabel("批跑"), maxlength: "80", placeholder: "留空自动生成" });
      let dlg;
      dlg = dialog("按用例名称批跑", el("div", {},
        el("p", {}, "输入用例执行名称（不带 .py），一行一个；提交时冻结用例版本与框架。"),
        environmentField(),
        el("label", {}, "用例执行名称", namesBox),
        el("label", {}, "批跑名称", label),
        el("p", { class: "muted small" }, "不存在或框架未知的名称会报错，不会创建批次；执行任务按框架下发。"),
      ), async () => {
        const caseNames = [...new Set(namesBox.value.split(/\r?\n/).map(value => value.trim())
          .filter(Boolean).map(value => value.replace(/\.py$/i, "")))];
        if (!caseNames.length) throw new Error("请输入至少一个用例执行名称");
        if (caseNames.length > 500) throw new Error("一次最多提交 500 个用例名称");
        const environments = selectedEnvironments(dlg);
        const result = await api("/api/testdev/runs", { method: "POST", body: {
          case_names: caseNames, label: label.value.trim(), environments,
        } });
        showNotice(`已创建批次 #${result.run.run_id}，共 ${fmt(result.task_count ?? result.tasks.length)} 个任务`);
        go("runs", { run: result.run.run_id });
      }, "提交批次");
    }

    function openRunAllDialog() {
      if (!requireLogin("请先登录后再操作")) return;
      const scope = [
        state.filters.q ? `用例：${state.filters.q}` : "",
        state.filters.directory ? `用例目录：${state.filters.directory}` : "",
        state.filters.framework.length ? `框架：${state.filters.framework.map(frameworkLabel).join("、")}` : "",
        state.filters.repo.length ? `代码仓一致性：${state.filters.repo.map(v => v === "yes" ? "是" : "否").join("、")}` : "",
      ].filter(Boolean).join("，") || "全部 Baize 用例";
      const label = el("input", { value: batchLabel("全量批跑"), maxlength: "80", placeholder: "留空自动生成" });
      let dlg;
      dlg = dialog("全量批跑", el("div", {},
        el("p", {}, `将按当前筛选条件提交：${scope}`),
        environmentField(),
        el("p", { class: "muted small" }, "只提交已识别为 TF/PyTorch 的用例；未知框架和待识别用例会跳过并在结果中显示数量。"),
        el("label", {}, "批跑名称", label),
      ), async () => {
        const environments = selectedEnvironments(dlg);
        const body = { all_cases: true, label: label.value.trim(), environments };
        if (state.filters.q) body.q = state.filters.q;
        if (state.filters.directory) body.directory = state.filters.directory;
        if (state.filters.framework.length) body.framework = state.filters.framework.join(",");
        if (state.filters.repo.length) body.repo_consistent = state.filters.repo.join(",");
        const result = await api("/api/testdev/runs", { method: "POST", body });
        showNotice(`已创建全量批次 #${result.run.run_id}：任务 ${fmt(result.task_count)}，跳过未知 ${fmt(result.skipped_unknown)}，待识别 ${fmt(result.skipped_pending)}`);
        go("runs", { run: result.run.run_id });
      }, "提交全量批跑");
    }

    view.append(
      el("div", { class: "section-head td-head td-testdev-head" },
        el("div", {}, el("h2", {}, "Baize 用例")),
        el("div", { class: "td-head-actions" }, ...[syncBtn, resetAllBtn, runAllBtn, nameRunBtn, runBtn].filter(Boolean))),
      el("div", { class: "panel td-toolbar-panel" },
        el("div", { class: "td-filter-row" }, filterBar, importBtn),
        listBox, toast),
    );
    await loadCases();
  }

  await drawCases();
};
