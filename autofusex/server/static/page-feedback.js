"use strict";
import { el, api, time, errorBox } from "./core.js";
import { PAGES, go, render } from "./router.js";
import { isAdmin } from "./auth.js";

const KIND_LABEL = { suggestion: ["建议", "info"], issue: ["问题", "bad"] };
const STATUS_LABEL = { open: ["待处理", "warn"], resolved: ["已处理", "ok"] };

function kindChip(kind) {
  const [text, cls] = KIND_LABEL[kind] || [kind, "gray"];
  return el("span", { class: "chip " + cls }, text);
}
function statusChip(status) {
  const [text, cls] = STATUS_LABEL[status] || [status, "gray"];
  return el("span", { class: "chip " + cls }, text);
}
function feedbackTable(items, admin) {
  const rows = el("tbody");
  const columns = admin ? ["提交人", "类型", "内容", "提交时间", "处理完成时间", "状态", "处理备注", "操作"] : ["类型", "内容", "提交时间", "处理完成时间", "状态"];
  const table = el("table", { class: "grid feedback-table" },
    el("thead", {}, el("tr", {}, columns.map(label => el("th", { scope: "col" }, label)))), rows);
  if (!items.length) rows.append(el("tr", {}, el("td", { colspan: columns.length, class: "muted" }, admin ? "暂无用户反馈" : "暂无反馈")));
  for (const item of items) {
    const cells = [];
    if (admin) cells.push(el("td", { class: "user-name" }, item.user_id));
    cells.push(el("td", {}, kindChip(item.kind)), el("td", { class: "feedback-content" }, item.content),
      el("td", { class: "small" }, time(item.created_at)),
      el("td", { class: "small" }, item.handled_at ? time(item.handled_at) : "—"),
      el("td", {}, statusChip(item.status),
        item.status === "resolved" && item.handled_by ? el("div", { class: "muted small" }, "由 " + item.handled_by + " 处理") : null,
        item.handle_note ? el("div", { class: "muted small" }, "备注：" + item.handle_note) : null));
    if (admin) {
      const note = el("input", { type: "text", value: item.handle_note || "", placeholder: "填写处理备注（可选）", maxlength: 2000, "aria-label": "处理备注", style: { flex: "1 1 auto", minWidth: "140px", height: "36px", padding: "6px 10px", boxSizing: "border-box" } });
      const save = el("button", { class: "mini-btn", type: "button", style: { height: "36px", padding: "0 10px", flex: "0 0 auto" }, onclick: () => item.onSave && item.onSave(note.value) }, "保存");
      cells.push(el("td", {}, el("div", { class: "toolbar", style: { display: "flex", alignItems: "center", flexWrap: "nowrap", gap: "6px" } }, note, save)));
      cells.push(el("td", {}, el("button", { class: "mini-btn", type: "button", onclick: () => item.onToggle && item.onToggle(note.value) },
        item.status === "open" ? "标记已处理" : "重新打开")));
    }
    rows.append(el("tr", {}, cells));
  }
  return el("div", { class: "panel table-wrap" }, table);
}

PAGES.feedback = async (root, params) => {
  const tab = params.get("tab") || (isAdmin() ? "all" : "submit");
  const mine = await api("/api/feedback");
  const notice = el("div");
  root.append(el("div", { class: "section-head td-head td-testdev-head" }, el("div", {}, el("h2", {}, "建议与反馈"))),
    el("div", { class: "toolbar" },
    el("button", { class: tab === "submit" ? "primary" : "", onclick: () => go("feedback", { tab: "submit" }) }, "提交反馈"),
    el("button", { class: tab === "mine" ? "primary" : "", onclick: () => go("feedback", { tab: "mine" }) }, `我的反馈（${mine.items.length}）`),
    isAdmin() ? el("button", { class: tab === "all" ? "primary" : "", onclick: () => go("feedback", { tab: "all" }) }, "全部反馈") : null), notice);

  if (tab === "submit") {
    const kind = el("select", { "aria-label": "反馈类型" },
      el("option", { value: "suggestion" }, "建议"),
      el("option", { value: "issue" }, "问题"));
    const content = el("textarea", { rows: 8, maxlength: 4000, placeholder: "请描述你的建议或遇到的问题（最多 4000 字）", "aria-label": "反馈内容" });
    const counter = el("div", { class: "muted small" }, "0 / 4000");
    content.addEventListener("input", () => { counter.textContent = `${content.value.length} / 4000`; });
    const submit = el("button", { class: "primary", type: "button", onclick: async () => {
      const text = content.value.trim();
      if (!text) { notice.replaceChildren(errorBox(new Error("请填写反馈内容"))); return; }
      if (text.length > 4000) { notice.replaceChildren(errorBox(new Error("反馈内容不能超过 4000 字"))); return; }
      submit.disabled = true; notice.replaceChildren();
      try {
        await api("/api/feedback", { method: "POST", body: { kind: kind.value, content: text } });
        go("feedback", { tab: "mine" });
      } catch (err) {
        notice.replaceChildren(errorBox(err));
        submit.disabled = false;
      }
    } }, "提交");
    root.append(el("div", { class: "panel feedback-form" },
      el("h2", {}, "提交建议或问题"),
      el("label", { class: "login-field" }, "类型", kind),
      el("label", { class: "login-field" }, "内容", content),
      el("div", { class: "toolbar", style: { justifyContent: "space-between" } }, counter, submit)));
    return;
  }

  if (tab === "mine") {
    root.append(feedbackTable(mine.items, false));
    return;
  }

  if (tab === "all") {
    if (!isAdmin()) { root.append(el("p", {}, "仅管理员可查看全部反馈。")); return; }
    const all = await api("/api/admin/feedback");
    for (const item of all.items) {
      item.onToggle = async note => {
        notice.replaceChildren();
        try {
          await api(`/api/admin/feedback/${item.id}/status`, { method: "POST", body: { status: item.status === "open" ? "resolved" : "open", note } });
          await render();
        } catch (err) { notice.replaceChildren(errorBox(err)); }
      };
      item.onSave = async note => {
        notice.replaceChildren();
        try {
          await api(`/api/admin/feedback/${item.id}/status`, { method: "POST", body: { status: item.status, note } });
          await render();
        } catch (err) { notice.replaceChildren(errorBox(err)); }
      };
    }
    root.append(feedbackTable(all.items, true));
  }
};
