"use strict";
// AutofuseX platform UI entry point. Plain DOM; every server value goes through
// textContent. This file only wires up the page shell (search form, logout,
// hashchange, boot); everything else lives in its own module — see core.js,
// router.js, auth.js, ui.js, widgets.js, search-ui.js and the page-*.js files.
import { $, setToken, migrateToken, TOKEN_KEY } from "./core.js";
import { route, go, render, initAutoRefresh } from "./router.js";
import { me, loadMe, updateWho, showLogin, showChangePassword, clearSession } from "./auth.js";
import { hideSearchPanel } from "./search-ui.js";
import { batchSearchQuery } from "./result-filter.js";
import "./ui.js";

// Side-effect imports: each page module registers itself into router.js's PAGES.
import "./page-overview.js";
import "./page-discovery.js";
import "./page-case.js";
import "./page-repair.js";
import "./page-knowledge.js";
import "./page-profile.js";
import "./page-ops.js";
import "./page-full-regression.js";
import "./page-testdev.js";
import "./page-runs.js";
import "./page-users.js";

window.addEventListener("hashchange", render);
for (const link of document.querySelectorAll("#nav a[data-page]")) {
  link.addEventListener("click", event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    go(link.dataset.page);
  });
}
$("#search-form").addEventListener("submit", e => {
  e.preventDefault();
  const { page, params } = route();
  const q = $("#search").value.trim() || null;
  if (batchSearchQuery(q)) go("discovery", { q, results: null, backends: null, chips: null });
  else go(page, { ...Object.fromEntries(params), page: null, after: null, q });
  hideSearchPanel();
});
$("#logout").addEventListener("click", async () => {
  if (!me) return showLogin();
  try { await import("./core.js").then(m => m.api("/api/auth/logout", { method: "POST", body: {}, credential: null, handleUnauthorized: false })); } catch { /* ignore */ }
  try { setToken(null); } catch { /* ignore */ }
  clearSession();
  render();
});
$("#change-password")?.addEventListener("click", () => { if (!me) return showLogin("请先登录后再修改密码"); showChangePassword(); });
if (matchMedia("(hover: none)").matches) document.body.classList.add("touch");
initAutoRefresh();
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
void syncSession();
