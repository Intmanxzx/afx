"use strict";
// Login/logout state. core.js's api() dynamically imports showLogin/clearSession
// from here when a request 401s — see the comment in core.js for why that is
// a dynamic (not static) import, so this module can statically import api()
// from core.js without creating a real circular module graph.
import { $, el, api, ApiError, token, setToken } from "./core.js";
import { closeDrawer, hideActionBar, openDrawer } from "./ui.js";
import { render, go, route } from "./router.js";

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

function afterLogin() {
  const { page } = route();
  if (["apply", "application", "login"].includes(page)) go("testdev");
  else render();
}

export function showLogin(message) {
  if ($("#main .login-form")) return;
  closeDrawer();
  hideActionBar();
  const userId = el("input", { placeholder: "用户名", maxlength: 64, autocomplete: "username", "aria-label": "用户名" });
  const password = el("input", { type: "password", placeholder: "密码", maxlength: 128, autocomplete: "current-password", "aria-label": "密码" });
  const remember = el("input", { type: "checkbox" });
  remember.checked = true;
  const passwordMsg = el("div", { class: "muted small" }, message || "使用用户名和密码登录；也可以继续使用客户端 Token 登录。");
  const passwordLogin = async () => {
    if (!userId.value.trim() || !password.value) { passwordMsg.textContent = "请输入用户名和密码"; return; }
    try {
      await api("/api/auth/login", { method: "POST", body: {
        user_id: userId.value.trim(), password: password.value, remember: remember.checked,
      }, credential: null, handleUnauthorized: false });
      try { setToken(null); } catch { /* ignore */ }
      const identity = await readMe(null);
      me = identity;
      updateWho();
      afterLogin();
    } catch (err) {
      passwordMsg.textContent = "登录失败：" + (err instanceof ApiError && err.status === 401 ? "用户名或密码错误" : err.message);
    }
  };
  const token = el("textarea", { placeholder: "afx_…", "aria-label": "token" });
  const tokenMsg = el("div", { class: "muted small" }, "Token 登录适用于旧账号和无密码账号；同一浏览器中的平台页签共享登录状态。");
  const tokenLogin = async () => {
    const value = token.value.trim();
    if (!value.startsWith("afx_")) { tokenMsg.textContent = "token 应以 afx_ 开头"; return; }
    let identity;
    try { identity = await readMe(value); } catch (err) { tokenMsg.textContent = "登录失败：" + loginError(err); return; }
    if (!token.isConnected) return;
    try { setToken(value); } catch { tokenMsg.textContent = "浏览器禁止保存登录状态"; return; }
    me = identity;
    updateWho();
    afterLogin();
  };
  const tokenPanel = el("details", { class: "login-token" },
    el("summary", {}, "使用 Token 登录"),
    el("div", { class: "login-token-body" }, token, tokenMsg,
      el("div", { class: "toolbar", style: { marginTop: "8px" } }, el("button", { onclick: tokenLogin }, "Token 登录"))));
  $("#main").replaceChildren(el("div", { class: "panel login" },
    el("div", { class: "login-head" },
      el("h2", {}, "登录 AutofuseX 平台"),
      el("button", { onclick: () => go("apply", { q: null }) }, "申请加入")),
    el("div", { class: "login-form" },
      el("label", {}, el("span", {}, "用户名"), userId),
      el("label", {}, el("span", {}, "密码"), password),
      el("div", { class: "toolbar login-actions" },
        el("label", { class: "login-remember" }, remember, " 记住此设备"),
        el("button", { class: "primary", onclick: passwordLogin }, "登录"),
        el("button", { onclick: () => showChangePassword(userId.value.trim()) }, "修改密码"))),
    passwordMsg, tokenPanel));
}
export function requireLogin(message = "请先登录后再操作") {
  if (me) return true;
  showLogin(message);
  return false;
}

export async function loadMe() {
  const credential = token();
  let identity;
  try { identity = await readMe(credential || null); } catch (err) {
    if (credential !== token()) return;
    if (err instanceof ApiError && err.status === 401) {
      if (credential) {
        try { setToken(null); } catch { /* ignore */ }
      }
    }
    clearSession();
    return;
  }
  if (credential !== token()) return;
  me = identity;
  updateWho();
}
export function showChangePassword(initialUser = "") {
  const username = !me ? el("input", { placeholder: "用户名", maxlength: 64, value: initialUser, autocomplete: "username" }) : null;
  const oldPassword = el("input", { type: "password", placeholder: me ? "旧密码" : "旧密码", maxlength: 128, autocomplete: "current-password" });
  const newPassword = el("input", { type: "password", placeholder: "至少 8 位", maxlength: 128, autocomplete: "new-password" });
  const confirmPassword = el("input", { type: "password", placeholder: "再次输入新密码", maxlength: 128, autocomplete: "new-password" });
  const error = el("div", { class: "dialog-error", role: "alert" });
  const submit = el("button", { class: "primary", type: "button", onclick: async () => {
    if (!me && !username.value.trim()) { error.textContent = "请输入用户名"; return; }
    if (!oldPassword.value) { error.textContent = "请输入旧密码"; return; }
    if (newPassword.value.length < 8) { error.textContent = "新密码至少 8 位"; return; }
    if (newPassword.value !== confirmPassword.value) { error.textContent = "两次输入的新密码不一致"; return; }
    submit.disabled = true; error.textContent = "";
    try {
      if (me) {
        await api("/api/auth/password", { method: "POST", body: {
          old_password: oldPassword.value, new_password: newPassword.value,
        } });
      } else {
        await api("/api/auth/change-password", { method: "POST", body: {
          user_id: username.value.trim(), old_password: oldPassword.value, new_password: newPassword.value,
        }, credential: null, handleUnauthorized: false });
      }
      closeDrawer();
      alert("密码已更新，请使用新密码登录");
    } catch (err) { error.textContent = err.message; }
    finally { submit.disabled = false; }
  } }, "保存密码");
  openDrawer(el("h2", {}, "修改密码"),
    username ? el("label", { class: "login-field" }, "用户名", username) : null,
    el("label", { class: "login-field" }, "旧密码", oldPassword),
    el("label", { class: "login-field" }, "新密码", newPassword),
    el("label", { class: "login-field" }, "确认新密码", confirmPassword),
    error, el("div", { class: "toolbar" }, submit, el("button", { type: "button", onclick: closeDrawer }, "取消")));
}

export async function refreshPendingBell() {
  const bell = $("#pending-bell"), badge = $("#pending-bell-count");
  if (!bell) return;
  if (!isAdmin()) {
    bell.classList.add("hidden");
    badge?.classList.add("hidden");
    return;
  }
  bell.classList.remove("hidden");
  try {
    const data = await api("/api/admin/users", { handleUnauthorized: false, signal: new AbortController().signal });
    const count = (data.requests || []).length;
    if (badge) {
      badge.textContent = count > 99 ? "99+" : String(count);
      badge.classList.toggle("hidden", count === 0);
    }
    bell.title = count ? `${count} 个待审核用户` : "暂无待审核用户";
    bell.setAttribute("aria-label", bell.title);
  } catch {
    badge?.classList.add("hidden");
  }
}

export function updateWho() {
  $("#users-nav")?.classList.toggle("hidden", !isAdmin());
  $("#who").textContent = me ? `${me.user_id} · ${me.role === "admin" ? "管理员" : me.role}` : "";
  $("#logout").textContent = me ? "退出" : "登录";
  void refreshPendingBell();
}
export const isAdmin = () => me && me.role === "admin";
