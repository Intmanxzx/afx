"use strict";
// Open the packaged usage guide inside the shared drawer, without navigating away.
import { openDrawer } from "./ui.js";

export function setupUsageGuide() {
  const link = document.getElementById("usage-guide-link");
  if (!link) return;
  link.addEventListener("click", async event => {
    event.preventDefault();
    try {
      const response = await fetch("static/usage-guide.html", { cache: "no-store" });
      if (!response.ok) throw new Error("使用指导加载失败");
      const template = document.createElement("template");
      template.innerHTML = (await response.text()).trim();
      const content = template.content.firstElementChild;
      if (content) openDrawer(content);
    } catch (error) {
      alert(error.message || "使用指导加载失败");
    }
  });
}
