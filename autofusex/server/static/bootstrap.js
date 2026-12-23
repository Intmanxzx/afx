"use strict";
// Both hosts serve this shell and the same packaged assets. The host declares capabilities.
// A failed module/API request must leave a visible retry action instead of a blank page.
try {
  const response = await fetch("api/capabilities", {cache: "no-store"});
  if (!response.ok) throw new Error("Unable to read viewer capabilities");
  const capabilities = await response.json();
  if (capabilities.mode === "local") {
    const page = await fetch("local.html", {cache: "no-store"});
    if (!page.ok) throw new Error("Unable to load local results view");
    document.querySelector('link[rel="stylesheet"]').href = "local.css";
    // Trusted packaged markup only; result values are rendered by the local view as text.
    document.body.innerHTML = await page.text();
    document.title = "AFX 本地结果";
    for (const name of ["charts.js", "local.js", "runtime.js"]) {
      await new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = name; script.onload = resolve; script.onerror = reject;
        document.head.append(script);
      });
    }
  } else {
    await import("./app.js");
  }
} catch (error) {
  const main = document.getElementById("main") || document.body;
  const panel = document.createElement("div");
  panel.className = "panel";
  const title = document.createElement("h2");
  title.textContent = "页面加载失败";
  const message = document.createElement("p");
  message.textContent = String(error?.message || error || "资源加载失败") + "，请重试；如持续失败请检查网络或服务端日志。";
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "primary";
  retry.textContent = "重新加载";
  retry.addEventListener("click", () => location.reload());
  panel.append(title, message, retry);
  main.replaceChildren(panel);
}
