"use strict";
// Small shared chart/table widgets used by several pages.
import { el, fmt, pct, STAGE_LABEL } from "./core.js";

// Match the Baize library's filename stem while keeping action keys stable.
export function caseLabel(c) {
  if (c.external_ref) {
    const filename = c.external_ref.split('/').pop();
    const dot = filename.lastIndexOf('.');
    return dot > 0 ? filename.slice(0, dot) : filename;
  }
  return c.case_key;
}

export function operatorSummary(display, raw) {
  const names = Array.isArray(display) ? display : (display || raw || '').split(',');
  const original = Array.isArray(raw) ? raw.join(',') : (raw || '');
  return el('div', {class:'muted small case-ops', 'data-tooltip':names.join(',') + '\n' + original}, names.slice(0,6).join(' · '));
}

export function stackBar(parts, total) {
  const track = el("div", { class: "track" });
  for (const [cls, n, title] of parts) if (n > 0) track.append(el("i", { class: cls, title: `${title} ${fmt(n)} (${pct(n, total)})`, style: { width: (100 * n / total) + "%" } }));
  return track;
}
export function legend(items) { return el("div", { class: "legend" }, items.map(([cls, t]) => el("span", {}, el("i", { class: cls }), t))); }
export function select(options, value, onchange, attrs = {}) {
  const s = el("select", attrs, options.map(([v, t]) => el("option", { value: v, selected: v === value }, t)));
  s.addEventListener("change", () => onchange(s.value));
  return s;
}

export function paginationLayout(width) {
  const available = Number(width) || 0;
  if (available < 520) return { leadingPages: 1, trailingPages: 1, nearbyPages: 0,
    gap: 3, buttonPaddingX: 6, buttonPaddingY: 3, buttonFontSize: 11, buttonMinWidth: 28, buttonHeight: 28 };
  if (available < 640) return { leadingPages: 2, trailingPages: 2, nearbyPages: 1,
    gap: 4, buttonPaddingX: 8, buttonPaddingY: 3, buttonFontSize: 11, buttonMinWidth: 30, buttonHeight: 30 };
  if (available < 820) return { leadingPages: 3, trailingPages: 3, nearbyPages: 1,
    gap: 5, buttonPaddingX: 9, buttonPaddingY: 4, buttonFontSize: 12, buttonMinWidth: 34, buttonHeight: 34 };
  return { leadingPages: 4, trailingPages: 4, nearbyPages: 2,
    gap: 6, buttonPaddingX: 12, buttonPaddingY: 5, buttonFontSize: 13, buttonMinWidth: 40, buttonHeight: 36 };
}

export function paginatedList(content, onchange, subject = "用例", options = {}) {
  const top = el("div", { class: "list-pagination" });
  const bottom = el("div", { class: "list-pagination" });
  const element = el("div", { class: "paginated-list" }, top, content, bottom);
  let state = null, lastWidth = null;
  const render = (force = false) => {
    if (!state) return;
    const rect = element.getBoundingClientRect?.();
    const width = Math.round(element.clientWidth || rect?.width || 0);
    if (!force && width === lastWidth) return;
    lastWidth = width;
    const layout = { ...paginationLayout(width), ...options };
    for (const [position, target] of [["顶部", top], ["底部", bottom]]) {
      const nav = pagination(state.current, state.pages, state.total, onchange, subject,
        state.hasNext, state.note, layout);
      nav.setAttribute("aria-label", subject + "列表" + position + "分页");
      target.replaceChildren(nav);
    }
  };
  if (typeof ResizeObserver === "function") new ResizeObserver(render).observe(element);
  else if (typeof addEventListener === "function") addEventListener("resize", render);
  return { element, update(current, pages, total, hasNext = false, note = "总数统计中…") {
    state = { current, pages, total, hasNext, note };
    render(true);
  }};
}

export function pagination(current, pages, total, onchange, subject = "问题", hasNext = false,
                           note = "总数统计中…", options = {}) {
  const styleNav = nav => {
    const styles = {
      "--pagination-gap": options.gap == null ? null : options.gap + "px",
      "--pagination-button-x": options.buttonPaddingX == null ? null : options.buttonPaddingX + "px",
      "--pagination-button-y": options.buttonPaddingY == null ? null : options.buttonPaddingY + "px",
      "--pagination-font-size": options.buttonFontSize == null ? null : options.buttonFontSize + "px",
      "--pagination-button-min": options.buttonMinWidth == null ? null : options.buttonMinWidth + "px",
      "--pagination-button-height": options.buttonHeight == null ? null : options.buttonHeight + "px",
    };
    for (const [name, value] of Object.entries(styles)) if (value != null) nav.style?.setProperty(name, value);
    return nav;
  };
  if (total == null) return styleNav(el("nav", {class:"issue-pagination"},
    el("span", {class:"muted small", role:"status"}, "第 " + current + " 页 · " + note),
    el("button", {disabled:current <= 1, onclick:()=>onchange(current-1)}, "上一页"),
    el("button", {disabled:!hasNext, onclick:()=>onchange(current+1)}, "下一页")));
  const nav = el("nav", { class: "issue-pagination", "aria-label": subject + "列表分页" },
    el("span", { class: "muted small", role: "status" }, `共 ${fmt(total)} 条 · 共 ${fmt(pages)} 页 · 当前第 ${pages ? current : 0} 页`));
  const button = (n, text, disabled = false) => el("button", { type: "button", disabled,
    "aria-label": text || `第 ${n} 页`, "aria-current": !text && n === current ? "page" : null,
    onclick: () => onchange(n) }, text || String(n));
  nav.append(button(current - 1, "上一页", current <= 1 || !pages));
  const { leadingPages = 3, trailingPages = 3, nearbyPages = 2 } = options;
  const visible = new Set();
  for (let n = 1; n <= Math.min(Math.max(0, leadingPages), pages); n++) visible.add(n);
  for (let n = Math.max(1, current - Math.max(0, nearbyPages));
       n <= Math.min(pages, current + Math.max(0, nearbyPages)); n++) visible.add(n);
  for (let n = Math.max(1, pages - Math.max(0, trailingPages) + 1); n <= pages; n++) visible.add(n);
  if (pages) visible.add(current);
  let previous = 0;
  for (const n of [...visible].sort((a, b) => a - b)) {
    if (n - previous === 2) nav.append(button(n - 1));
    else if (n - previous > 2) nav.append(el("span", { class: "muted", "aria-hidden": "true" }, "…"));
    nav.append(button(n, null, n === current));
    previous = n;
  }
  nav.append(button(current + 1, "下一页", current >= pages));
  const jump = el("input", { type: "number", min: "1", max: String(Math.max(1, pages)),
    value: String(pages ? current : 1), "aria-label": "跳转页码" });
  const jumpPage = () => {
    if (!pages) return;
    const target = Math.min(pages, Math.max(1, parseInt(jump.value, 10) || 1));
    if (target !== current) onchange(target);
  };
  nav.append(el("span", { class: "muted small" }, "跳至"), jump,
    el("span", { class: "muted small" }, "页"), el("button", { type: "button", onclick: jumpPage }, "跳转"));
  return styleNav(nav);
}
export function statusChip(e) {
  if (e.function_status === "unsupported" && e.invalid_reason === "no_autofuse_coverage") return el("span", { class: "chip gray", title: e.invalid_reason || "无 Autofuse 覆盖" }, "不支持 · 无 AF 覆盖");
  if (["cpu", "eager-npu"].includes(e.backend) && e.function_status === "pass") return el("span", { class: "chip gray", "data-tooltip": "该后端结果作为精度标杆" }, "参考");
  if (e.function_status === "pass") {
    const ref = e.accuracy_ref === "eager-npu" ? "EagerNPU" : e.accuracy_ref === "cpu" ? "CPU" : null;
    const suffix = ref ? el("span", { class: "float-tag", title: ref === "EagerNPU" ? "以 EagerNPU 为精度标杆，比较过程见执行详情" : "该后端结果作为精度标杆" }, ref) : null;
    if (e.accuracy_status === "fail") return el("span", {}, el("span", { class: "chip warn" }, "精度失败"), suffix);
    return el("span", {}, el("span", { class: "chip ok" }, e.accuracy_status === "pass" ? "通过" : "功能通过"), suffix);
  }
  if (e.function_status === "unsupported") return el("span", { class: "chip gray" }, "不支持");
  const map = { gen_fail: "构图失败", ascgraph_fail: "构图失败", build_fail: "构图失败", compile_fail: "编译失败", runtime_fail: "运行失败", timeout: "超时" };
  const result = map[e.function_status] || e.function_status;
  const stage = STAGE_LABEL[e.fail_stage] || e.fail_stage;
  return el("span", { class: "chip bad", title: e.fail_stage || "" }, result + (stage && stage !== result ? " · " + stage : ""));
}
