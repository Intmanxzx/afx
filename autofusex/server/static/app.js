"use strict";
// AutofuseX platform UI entry point. Plain DOM; every server value goes through
// textContent. This file only wires up the page shell (search form, logout,
// hashchange, boot); everything else lives in its own module — see core.js,
// router.js, auth.js, ui.js, widgets.js, search-ui.js and the page-*.js files.
import { $, setToken, migrateToken, TOKEN_KEY } from "./core.js";
import { go, render, initAutoRefresh } from "./router.js";
import { me, loadMe, updateWho, showLogin, clearSession, refreshPendingBell } from "./auth.js";
import "./ui.js";
import { setupUsageGuide } from "./usage-guide.js";

// Side-effect imports: each page module registers itself into router.js's PAGES.
import "./page-discovery.js";
import "./page-case.js";
import "./page-repair.js";
import "./page-ops.js";
import "./page-full-regression.js";
import "./page-testdev.js";
import "./page-runs.js";
import "./page-users.js";
import "./page-feedback.js";
import "./page-skills.js";

window.addEventListener("hashchange", () => { render(); refreshPendingBell(); });
$("#pending-bell")?.addEventListener("click", () => go("users", { tab: "requests" }));
for (const link of document.querySelectorAll("#nav a[data-page]")) {
  link.addEventListener("click", event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    go(link.dataset.page);
  });
}
$("#logout").addEventListener("click", async () => {
  if (!me) return showLogin();
  try { await import("./core.js").then(m => m.api("/api/auth/logout", { method: "POST", body: {}, credential: null, handleUnauthorized: false })); } catch { /* ignore */ }
  try { setToken(null); } catch { /* ignore */ }
  clearSession();
  render();
});
if (matchMedia("(hover: none)").matches) document.body.classList.add("touch");
initAutoRefresh();
setInterval(() => { if (me?.role === "admin") refreshPendingBell(); }, 30000);
let sessionCheck = 0;
async function syncSession() {
  const check = ++sessionCheck;
  await loadMe();
  if (check === sessionCheck) render();
}
window.addEventListener("storage", event => {
  if (event.storageArea === localStorage && (event.key === TOKEN_KEY || event.key === null)) void syncSession();
});
migrateToken();
updateWho();
setupUsageGuide();
void syncSession();
