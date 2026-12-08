"use strict";
// Login/logout state. core.js's api() dynamically imports showLogin/clearSession
// from here when a request 401s — see the comment in core.js for why that is
// a dynamic (not static) import, so this module can statically import api()
// from core.js without creating a real circular module graph.
import { $, el, api, ApiError, token, setToken } from "./core.js";
import { closeDrawer, hideActionBar } from "./ui.js";
import { render, go } from "./router.js";

export let me = null;

export function clearSession() { me = null; updateWho(); }

function readMe(credential) {
  return api("/api/me", { credential, handleUnauthorized: false, signal: new AbortController().signal });
}

function loginError(error) {
  if (!(error instanceof ApiError) || error.status !== 401) return error.message;
  switch (error.message) {
    case "token expired": return "token 已过期，请使用当前有效的 token";
    case "Bearer token required":
    case "missing bearer token": return "服务器未收到 token，请刷新页面后重试";
    default: return "token 无效或已撤销，或账号已停用。请确认使用的是该账号当前的 token";
  }
}

export function showLogin(message) {
  if ($("#main .login")) return;
  closeDrawer();
  hideActionBar();
  const input = el("textarea", { placeholder: "afx_…", "aria-label": "token" });
  const msg = el("div", { class: "muted small" }, message || "使用审核后领取的 token 登录。同一浏览器中的平台页签共享登录状态。");
  const submit = async () => {
    const value = input.value.trim();
    if (!value.startsWith("afx_")) { msg.textContent = "token 应以 afx_ 开头"; return; }
    let identity;
    try { identity = await readMe(value); } catch (err) { msg.textContent = "登录失败：" + loginError(err); return; }
    if (!input.isConnected) return;
    try { setToken(value); } catch { msg.textContent = "浏览器禁止保存登录状态"; return; }
    me = identity;
    updateWho();
    render();
  };
  $("#main").replaceChildren(el("div", { class: "panel login" }, el("h2", {}, "登录 AutofuseX 平台"), input, msg,
    el("div", { class: "toolbar", style: { marginTop: "10px" } }, el("button", { class: "primary", onclick: submit }, "登录"),
      el("button", { onclick: () => go("apply", { q: null }) }, "申请加入"),
      el("button", { onclick: () => render() }, "返回浏览"))));
}
export async function loadMe() {
  const credential = token();
  if (!credential) { clearSession(); return; }
  let identity;
  try { identity = await readMe(credential); } catch (err) {
    if (credential !== token()) return;
    if (err instanceof ApiError && err.status === 401) {
      try { setToken(null); } catch { /* ignore */ }
    }
    clearSession();
    return;
  }
  if (credential !== token()) return;
  me = identity;
  updateWho();
}
export function updateWho() {
  $("#users-nav")?.classList.toggle("hidden", !isAdmin());
  $("#who").textContent = me ? `${me.user_id} · ${me.role === "admin" ? "管理员" : me.role}` : "";
  $("#logout").textContent = me ? "退出" : "登录";
}
export const isAdmin = () => me && me.role === "admin";
