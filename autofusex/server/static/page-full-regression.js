"use strict";
import { el, api, fmt, label, errorBox } from "./core.js";
import { PAGES, go } from "./router.js";
import { me } from "./auth.js";
import { retestDrawer } from "./page-discovery.js";

PAGES["full-regression"] = async root => {
  const panel = el("section", { class: "panel" }, el("h2", {}, "全量回归失败用例"),
    el("p", { class: "muted" }, "汇总 Legacy / MLIR 在各芯片上最新结果仍为功能失败或精度失败的用例，按 case 去重；历史失败但当前已通过的目标不纳入筛选。"));
  root.append(panel);
  if (!me || !["admin", "developer"].includes(me.role)) {
    panel.append(el("p", {}, "请使用开发者或管理员账号登录。管理员可以指定复跑用户。"));
    return;
  }
  const data = await api("/api/retests/failed-selection");
  panel.append(el("div", { class: "tiles" }, el("div", { class: "tile" },
    el("div", { class: "v" }, fmt(data.cases)), el("div", { class: "k" }, "失败用例（去重）")),
    Object.entries(data.counts).map(([backend, counts]) => el("div", { class: "tile" },
      el("div", { class: "v" }, fmt(counts.function) + " / " + fmt(counts.accuracy)),
      el("div", { class: "k" }, label(backend) + " 功能失败 / 精度失败")))));
  panel.append(el("p", { class: "muted small" }, "后端计数按后端和芯片的最新失败结果统计。默认对选中的 case 复跑 Legacy 和 MLIR，可在提交前调整后端、用户和重复次数。同一 case 的任务始终分配到同一个用户。"));
  const out = el("div");
  const start = el("button", { class: "primary", disabled: !data.cases, onclick: async () => {
    start.disabled = true;
    try {
      const latest = await api("/api/retests/failed-selection");
      if (!latest.cases) { out.replaceChildren(el("p", {}, "当前已没有符合条件的失败用例。")); return; }
      await retestDrawer(latest.case_keys, [], { backends: ["af-legacy", "af-mlir"] });
    } catch (err) { out.replaceChildren(errorBox(err)); }
    finally { start.disabled = false; }
  } }, "一键复跑全部失败用例");
  panel.append(el("div", { class: "toolbar" }, start,
    el("button", { onclick: () => go("discovery", { sub: "retests", q: null }) }, "查看复测批次与进度")), out);
};
