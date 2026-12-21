import { el, BACKEND_LABEL, archOptions, STATUS_LABEL } from "./core.js";
export const RESULT_GROUPS = [
  ["构图失败", [
    ["nnsmith", "c-build", "NNSmith", "构图失败 · NNSmith"],
    ["gen_fail", "c-build", "Inductor", "Inductor 构图失败"],
    ["ascgraph_fail", "c-build", "AF前端", "构图失败 · AF前端"]
  ]],
  ["编译失败", [
    ["schedule", "c-compile", "Schedule", "Schedule 失败"],
    ["legacy_codegen", "c-compile", "AF-AscIR Codegen", "AF-AscIR Codegen 失败"],
    ["mlir", "c-compile", "AF-MLIR Codegen", "AF-MLIR Codegen 失败"],
    ["triton_ascend", "c-compile", "TritonNPU", "TritonNPU 编译失败"],
    ["af_common", "c-compile", "AF其他", "AF其他失败"],
    ["compile_unknown", "c-compile", "未知", "编译失败 · 未知"]
  ]],
  ["运行失败", [
    ["aclnn", "c-runtime", "aclNN单算子", "运行失败 · aclNN单算子"],
    ["aicpu", "c-runtime", "AICPU", "运行失败 · AICPU"],
    ["fused_kernel", "c-runtime", "融合算子", "运行失败 · 融合算子"],
    ["runtime_unknown", "c-runtime", "未知", "运行失败 · 未知"]
  ]],
  ["精度结果", [
    ["pass", "c-pass", "精度通过", "精度通过"],
    ["accuracy_fail", "c-acc", "精度失败", "精度失败"],
    ["unchecked", "c-uns", "未知", "精度结果 · 未知"]
  ]],
  ["其他", [
    ["invalid", "c-uns", "无效结果", "无效执行结果"],
    ["other", "c-uns", "不支持", "不支持"],
    ["environment", "c-env", "环境问题", "环境问题"],
    ["timeout", "c-env", "超时", "超时"],
    ["unknown", "c-uns", "未知", "未知"],
    ["unknown_retest", "c-uns", "未知·待复测", "存量证据不足 · 待复测"]
  ]]
];
export const RESULT_ITEMS = RESULT_GROUPS.flatMap(([, items]) => items);
export const COMPARISON_GROUPS = ['F', 'A', 'P'].map((prefix, i) => [
  ['功能', '精度', '性能'][i],
  ['LegacyPassMlirFail', 'LegacyFailMlirPass', 'BothFail', 'BothPass'].map((suffix, j) =>
    [prefix + suffix, ['AF-AscIR通过/AF-MLIR未通过', 'AF-AscIR未通过/AF-MLIR通过', '双方未通过', '双方通过'][j]])
]);
export const COMPARISON_TAGS = [...COMPARISON_GROUPS.flatMap(([, entries]) => entries.map(([tag]) => tag)), 'Unknown'];
function selectedComparisonTags(params) {
  return new Set(params.has('comparison_tags')
    ? params.get('comparison_tags').split(',').filter(tag => COMPARISON_TAGS.includes(tag))
    : COMPARISON_TAGS);
}
export function comparisonQuery(params) {
  const tags = selectedComparisonTags(params);
  const term = !params.has('comparison_tags') || tags.size === COMPARISON_TAGS.length ? ''
    : tags.size ? 'tag:' + [...tags].join(',') : 'tag:Unknown -tag:Unknown';
  return [params.get('q'), term].filter(Boolean).join(' ') || null;
}
export const DEFAULT_BACKENDS = ["af-legacy", "af-mlir", "triton-npu"];
export const DEFAULT_RESULTS = RESULT_ITEMS.map(([key]) => key).filter(key => ![
  "nnsmith", "gen_fail", "compile_unknown", "runtime_unknown", "unchecked", "aclnn", "aicpu",
  "ascgraph_fail",
  "invalid", "other", "environment", "timeout", "unknown", "unknown_retest"
].includes(key));
export const RESULT_COLORS = {"c-build":"var(--loss-build)","c-compile":"var(--loss-stage)","c-runtime":"#ef4444","c-env":"#f97316","c-acc":"var(--warn)","c-pass":"var(--ok)","c-uns":"var(--tie)"};

export function selectedResults(params) {
  return new Set(params.has("results") ? params.get("results").split(",").filter(k => RESULT_ITEMS.some(([v]) => k === v)) : DEFAULT_RESULTS);
}
export const CASE_SOURCES = [["nnsmith", "nnsmith"], ["baize", "baize"]];
export function sourceFilterQuery(params, q = params.get("q")) {
  return q;
}
export function batchSearchQuery(q) {
  return /(?:^|s)batch:S/.test(q || "");
}
export function resultFilterParams(params, options = {}) {
  const q = params.get("q");
  if (options.comparison === false && batchSearchQuery(q)) {
    return { q, results: params.get("results"), selected_backends: params.get("backends"), chips: params.get("chips") };
  }
  return { q: sourceFilterQuery(params, options.comparison === false ? params.get("q") : comparisonQuery(params)), results: params.get("results") || DEFAULT_RESULTS.join(","), selected_backends: params.get("backends") ?? DEFAULT_BACKENDS.join(","), chips: params.get("chips") || "a2a3" };
}
let filterTimer = null;
export function cancelFilterChange() { clearTimeout(filterTimer); filterTimer = null; }
let collapsed = matchMedia("(max-width:760px)").matches;
export const ISSUE_CATEGORIES = ["Reduce", "Transpose", "Concat", "Split", "Gather", "Scatter", "View", "Reshape", "Broadcast", "Elementwise"];
export const TREATMENTS = [["ignore", "忽略"], ["low", "低级"], ["normal", "中等"], ["high", "高级"]];
export const REPAIR_DEFAULT_RESULTS = ["mlir", "fused_kernel"];
export const REPAIR_DEFAULT_STATUSES = Object.keys(STATUS_LABEL).filter(key => !["resolved", "closed"].includes(key));
// A panel owns its draft until the user pauses; only then does routing load data.
export function isFilterChangePending() { return filterTimer !== null; }
export const FILTER_DELAY_MS = 800;
export function filterActions(title, selectAll, clear, reset, toolbar = false) {
  return el("div", { class: toolbar ? "toolbar result-filter-actions" : "filter-field-actions", role: "group", "aria-label": title + "筛选操作" },
    [["全部选择", selectAll], ["全部清空", clear], ["恢复默认", reset]].map(([text, onclick]) =>
      el("button", { type: "button", onclick }, text)));
}

export function filterPanel() {
  const aside = el("aside", { class: "result-filter", "aria-label": "数据筛选" });
  const body = el("div", { class: "result-filter-body", id: "result-filter-body" });
  const toggle = el("button", { type: "button", class: "result-filter-toggle", "aria-controls": "result-filter-body", onclick: () => { collapsed = !collapsed; update(); } });
  function update() {
    aside.classList.toggle("collapsed", collapsed); body.hidden = collapsed;
    toggle.setAttribute("aria-expanded", String(!collapsed)); toggle.textContent = collapsed ? "数据筛选 ›" : "‹ 收起筛选";
  }
  aside.append(toggle, body);
  aside.addEventListener("keydown", e => { if (e.key === "Escape") { collapsed = true; update(); toggle.focus(); } });
  update();
  return { aside, body };
}

export function resultFilter(params, notify, arches = [], options = {}) {
  const repair = !!options.repair;
  const groups = repair ? RESULT_GROUPS.filter(([name]) => name !== "精度结果") : RESULT_GROUPS;
  const items = groups.flatMap(([, entries]) => entries);
  const batchSearch = !repair && options.comparison === false && batchSearchQuery(params.get("q"));
  const defaults = repair ? REPAIR_DEFAULT_RESULTS : batchSearch ? RESULT_ITEMS.map(([key]) => key) : DEFAULT_RESULTS;
  const keys = ["q", "sources", "backends", "chips", "results", "comparison_tags", ...(repair ? ["categories", "treatment", "status", "scope", "comparison_scope"] : [])];
  params = new URLSearchParams(params);
  const fields = [];
  const { aside, body } = filterPanel();
  const countLabel = el("div", { class: "muted small" });
  const activeResults = () => new Set(params.has("results") ? params.get("results").split(",").filter(k => items.some(([v]) => v === k)) : defaults);
  // Keep the panel, its scroll position and focused button through filter loads
  // and pagination. Other route changes create a fresh panel.
  const signature = value => JSON.stringify([...value].filter(([key]) => key !== "page").sort(([a], [b]) => a.localeCompare(b)));
  aside.matchesFilter = (next, nextRepair) => repair === nextRepair && signature(params) === signature(next);
  function sync() {
    fields.forEach(field => field.sync());
    countLabel.textContent = "已选 " + activeResults().size + "/" + items.length;
  }
  function change(patch) {
    for (const [key, value] of Object.entries(patch)) value == null ? params.delete(key) : params.set(key, value);
    sync();
    cancelFilterChange();
    filterTimer = setTimeout(() => {
      filterTimer = null;
      if (aside.isConnected) notify({ ...Object.fromEntries(params), ...Object.fromEntries(keys.map(key => [key, params.get(key)])) });
    }, FILTER_DELAY_MS);
  }
  function field(title, key, entries, fallback, resultGroup = false) {
    const values = entries.map(([value]) => value);
    const selected = () => {
      const raw = new Set(params.has(key) ? params.get(key).split(",") : fallback);
      return new Set(values.filter(value => value.split(",").some(part => raw.has(part))));
    };
    const apply = chosen => {
      const next = resultGroup ? activeResults() : new Set();
      values.forEach(value => next.delete(value));
      chosen.forEach(value => next.add(value));
      change({ [key]: [...next].join(",") || "none" });
    };
    const heading = resultGroup ? el("button", { type: "button", class: "legend-group-toggle", onclick: () =>
      apply(selected().size === values.length ? [] : values) }, title) : el("h3", {}, title);
    const buttons = entries.map(([value, text, cls, description]) => el("button", {
      type: "button", class: "legend-toggle", ...(resultGroup ? { "data-result": value, "aria-label": description, title: description } : {}),
      onclick: () => { const next = selected(); next.has(value) ? next.delete(value) : next.add(value); apply(next); }
    }, cls ? el("i", { class: cls }) : null, text));
    const control = { sync() {
      const current = selected();
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(current.has(values[i]))));
      if (resultGroup) heading.setAttribute("aria-pressed", current.size === values.length ? "true" : current.size ? "mixed" : "false");
    }};
    fields.push(control);
    const section = el(resultGroup ? "div" : "section", { class: resultGroup ? "legend-group" : "visual-filter-field", role: "group", "aria-label": title },
      el("div", { class: "filter-field-heading" }, heading, filterActions(title, () => apply(values), () => apply([]),
        () => resultGroup ? apply(values.filter(value => fallback.includes(value))) : change({ [key]: null }))),
      el("div", { class: "legend-group-items" }, buttons));
    section.filterControl = control;
    control.sync();
    return section;
  }
  const backendOptions = Object.entries(BACKEND_LABEL);
  const chips = values => [["a2a3", "A2A3"], ["a5", "A5"], ...[...new Set(values)].filter(a => !/910|950/i.test(a) && !["a2a3", "a5"].includes(a)).map(a => [a, a])];
  let chipOptions = chips(arches);
  const chipField = () => field("芯片", "chips", chipOptions, repair || batchSearch ? chipOptions.map(([v]) => v) : ["a2a3"]);
  let chipSection = chipField();
  const allFilters = selected => ({
    backends: selected ? backendOptions.map(([key]) => key).join(",") : "none",
    chips: selected ? chipOptions.map(([key]) => key).join(",") : "none",
    comparison_tags: options.comparison !== false && !selected ? "none" : null,
    results: selected ? items.map(([key]) => key).join(",") : "none",
    ...(repair ? {
      ...(selected ? { scope: "all" } : {}),
      comparison_scope: selected ? "general,mlir" : "none", categories: selected ? ISSUE_CATEGORIES.join(",") : "none",
      treatment: selected ? TREATMENTS.map(([key]) => key).join(",") : "none",
      status: selected ? Object.keys(STATUS_LABEL).join(",") : "none"
    } : {})
  });
  body.append(filterActions("全部", () => change(allFilters(true)), () => change(allFilters(false)),
    () => change({ sources: null, backends: null, chips: null, results: null, comparison_tags: null,
      ...(repair ? { categories: null, treatment: null, status: null, scope: null, comparison_scope: null } : {}) }), true));
  body.append(field("后端", "backends", backendOptions, batchSearch ? backendOptions.map(([v]) => v) : DEFAULT_BACKENDS), chipSection);
  if (!repair || (params.get("dimension") || "function") === "function") {
    body.append(el("div", { class: "filter-field-heading" }, el("h3", {}, "结果与阶段"),
      filterActions("结果与阶段", () => change({ results: items.map(([key]) => key).join(",") }),
        () => change({ results: "none" }), () => change({ results: null }))), countLabel,
      el("div", { class: "legend capability-legend" }, groups.map(([name, entries]) =>
        field(name, "results", entries.map(([key, cls, text, title]) => [key, text, cls, title]), defaults, true))));
  }
  if (repair) body.append(field("算子类别", "categories", ISSUE_CATEGORIES.map(v => [v, v]), ISSUE_CATEGORIES),
    field("处理标签", "treatment", TREATMENTS, ["low", "normal", "high"]),
    field("修复状态", "status", Object.entries(STATUS_LABEL).filter(([key]) => key !== "resolved").map(([key, text]) => [key === "closed" ? "resolved,closed" : key, text]), REPAIR_DEFAULT_STATUSES));
  if (options.comparison !== false) {
  const selectedTags = () => selectedComparisonTags(params);
  const setTags = tags => { tags.add('Unknown'); change({comparison_tags: tags.size === COMPARISON_TAGS.length ? null : [...tags].join(',')}); };
  const comparisonPanel = el('section', {class:'visual-filter-comparison', 'aria-label':'后端对比'},
    el('div', {class:'filter-field-heading'}, el('h3', {}, '后端对比'),
    filterActions('后端对比', () => setTags(new Set(COMPARISON_TAGS)), () => setTags(new Set()), () => setTags(new Set(COMPARISON_TAGS)))));
  const comparisonGroups = el('div', {class:'legend capability-legend'});
  comparisonPanel.append(comparisonGroups);
  for (const [name, entries] of COMPARISON_GROUPS) {
    const buttons = entries.map(([tag, label]) => el('button', {type:'button', class:'legend-toggle', title:tag, 'data-comparison-tag':tag,
      onclick: () => {const next=selectedTags(); next.has(tag) ? next.delete(tag) : next.add(tag); setTags(next);}}, label));
    fields.push({sync() {const selected=selectedTags(); buttons.forEach((button,i) => button.setAttribute('aria-pressed', String(selected.has(entries[i][0]))));}});
    comparisonGroups.append(el('div', {class:'legend-group'}, el('span', {class:'legend-group-toggle'}, name), el('div', {class:'legend-group-items'}, buttons)));
  }
  body.append(comparisonPanel);
  }
  archOptions().then(values => {
    if (!aside.isConnected) return;
    const next = chips(values);
    if (JSON.stringify(next) === JSON.stringify(chipOptions)) return;
    chipOptions = next;
    fields.splice(fields.indexOf(chipSection.filterControl), 1);
    const fresh = chipField();
    chipSection.replaceWith(fresh); chipSection = fresh;
  }).catch(() => {});
  sync(); return aside;
}
