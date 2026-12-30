"""Interactive CANNBot TUI OAuth login helper: returns the authorization URL."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import sqlite3
import tempfile
import time


def _command(home: Path) -> list[str]:
    config_path = home / "agent.json"
    command = None
    if config_path.is_file():
        try:
            value = json.loads(config_path.read_text())
            command = value.get("command") if isinstance(value, dict) else None
        except ValueError:
            command = None
    if isinstance(command, str):
        command = command.split()
    if isinstance(command, list) and command:
        return [str(x) for x in command]
    binary = shutil.which("cannbot")
    if binary:
        return [binary]
    raise RuntimeError("CANNBot command not configured; set agent.json command")


def _unread_db_rows() -> int:
    path = Path.home() / ".cannbot-tui" / "db" / "cannbot.db"
    if not path.is_file():
        return 0
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1) as conn:
            return conn.execute("SELECT COUNT(*) FROM refresh_token").fetchone()[0]
    except sqlite3.Error:
        return 0


def login(home: Path, *, timeout: float = 300.0) -> dict:
    home = Path(home).resolve()
    command = _command(home)
    url_file = Path(tempfile.gettempdir()) / f"afx-cannbot-login-{os.getpid()}.url"
    url_file.unlink(missing_ok=True)
    fakebin = Path(tempfile.mkdtemp(prefix="afx-cannbot-bin-"))
    xdg = fakebin / "xdg-open"
    xdg.write_text('#!/bin/sh\nprintf "%s" "$1" > "$AFX_CANNBOT_URL_FILE"\n')
    xdg.chmod(0o755)
    env = os.environ.copy()
    env.update({"HOME": str(Path.home()), "TERM": "xterm-256color",
                "PATH": f"{fakebin}:{env.get('PATH', '')}", "AFX_CANNBOT_URL_FILE": str(url_file)})
    pid, fd = pty.fork()
    if pid == 0:
        os.execvpe(command[0], command, env)
    url = ""
    deadline = time.time() + float(timeout)
    try:
        time.sleep(8)
        try:
            os.write(fd, b"/login")
            time.sleep(0.5)
            os.write(fd, b"\r")
        except OSError:
            pass
        os.set_blocking(fd, False)
        while time.time() < deadline:
            try:
                r, _, _ = select.select([fd], [], [], 0.5)
                if fd in r:
                    data = os.read(fd, 4096)
                    if not data:
                        break
            except OSError:
                pass
            if not url and url_file.is_file():
                url = url_file.read_text().strip()
            if url and _unread_db_rows() > 0:
                return {"logged_in": True, "url": url}
        if url and _unread_db_rows() > 0:
            return {"logged_in": True, "url": url}
        return {"logged_in": _unread_db_rows() > 0, "url": url, "timeout": time.time() >= deadline}
    finally:
        try:
            os.kill(pid, signal.SIGTERM)
            os.waitpid(pid, 0)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        url_file.unlink(missing_ok=True)
        shutil.rmtree(fakebin, ignore_errors=True)
