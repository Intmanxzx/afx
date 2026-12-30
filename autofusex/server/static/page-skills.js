"use strict";
import { el, api, errorBox } from "./core.js";
import { PAGES } from "./router.js";

PAGES.skills = async root => {
  const panel = el("div", { class: "panel" }, el("h2", {}, "Agent Skill"), el("p", { class: "muted" }, "加载中…"));
  root.append(panel);
  try {
    const data = await api("/api/skills");
    const skills = data.skills || [];
    panel.replaceChildren(el("h2", {}, "Agent Skill"), el("p", { class: "muted small" }, "平台内置 Skill，可下载 SKILL.md 到本地 Agent 的 skills 目录，或让 Agent 通过独立 URL 直接读取。"));
    for (const skill of skills) {
      panel.append(el("div", { class: "section-step", style: { border: "1px solid var(--line)", borderRadius: "10px", padding: "12px", margin: "10px 0" } },
        el("h3", { style: { margin: "0 0 4px" } }, `${skill.name} @${skill.version || "—"}`),
        skill.description ? el("p", { class: "muted small" }, skill.description) : null,
        el("p", { class: "mono small" }, "独立 URL：", el("a", { href: `/skills/${encodeURIComponent(skill.name)}/SKILL.md`, target: "_blank", rel: "noopener" }, `${location.origin}/skills/${encodeURIComponent(skill.name)}/SKILL.md`)),
        el("div", { class: "toolbar" },
          el("a", { class: "primary", href: skill.download_url || `/skills/${encodeURIComponent(skill.name)}/SKILL.md?download=1`, download: `${skill.name}-SKILL.md` }, "下载 SKILL.md"),
          el("span", { class: "muted small" }, `sha256: ${(skill.sha256 || "").slice(0, 16)}…`)),
      ));
    }
  } catch (err) {
    panel.replaceChildren(el("h2", {}, "Agent Skill"), errorBox(err));
  }
};
