"""Bounded CLI Agent subprocesses with local Skills and JSON artifacts.

The worker owns the platform contract. CLI providers only receive a prompt and
return text/JSON events; they never receive the platform token or write the DB.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import threading
import time
from typing import Any

from autofusex.workloads.model.agent import AgentError, _parse_json_text

_SAFE_ENV = (
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "CANNBOT_GATEWAY_URL", "CANNBOT_API_KEY",
    "OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT", "OPENAI_API_KEY", "OPENAI_BASE_URL",
    "GITCODE_API_TOKEN", "GITCODE_TOKEN", "GITCODE_USER", "GITCODE_TARGET_REPO",
    "GITCODE_FORK_REPO", "GITCODE_BASE_BRANCH", "GIT_USER_NAME", "GIT_USER_EMAIL",
    "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CONFIG_DIR", "CODEX_HOME",
)


class AgentCliError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def split_command(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        result = tuple(str(item) for item in value if str(item))
    else:
        result = tuple(shlex.split(str(value or "")))
    if not result:
        raise AgentCliError("Agent CLI command is not configured")
    return result


def _json_text(stdout: str) -> dict[str, Any]:
    chunks = []
    error = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        part = event.get("part") if isinstance(event.get("part"), dict) else {}
        if event.get("type") == "text" and isinstance(part.get("text"), str):
            chunks.append(part["text"])
        elif event.get("type") == "item.completed" and event.get("item", {}).get("type") == "agent_message":
            text = event.get("item", {}).get("text")
            if isinstance(text, str):
                chunks.append(text)
        elif event.get("type") in ("error", "turn.failed"):
            error = event.get("error") or event
    if error is not None:
        raise AgentCliError("Agent CLI returned an error: " + str(error)[:500], retryable=True)
    text = "".join(chunks).strip() or stdout.strip()
    if "{" not in text:
        snippet = " ".join(text.split())[:300]
        raise AgentCliError("Agent CLI returned no JSON object: " + (snippet or "empty response"), retryable=True)
    try:
        return _parse_json_text(text)
    except AgentError as exc:
        raise AgentCliError(str(exc), retryable=True) from exc


class CliAgent:
    """One provider adapter; every run is a new supervised process group."""

    def __init__(self, *, provider: str, command: Any, model: str, timeout: float = 300.0):
        self.provider = provider.strip().lower()
        if self.provider not in ("cannbot", "opencode", "codex"):
            raise AgentCliError("supported CLI providers: cannbot, opencode, codex")
        self.command = split_command(command)
        self.model = model.strip() or "default"
        self.timeout = float(timeout)
        if not 1 <= self.timeout <= 86400:
            raise AgentCliError("Agent timeout must be in 1..86400 seconds")
        executable = self.command[0]
        resolved = shutil.which(executable) or (executable if Path(executable).expanduser().is_file() else None)
        self.binary = str(Path(resolved).expanduser().resolve()) if resolved else None
        self.version = ""
        self._active = set()
        self._active_lock = threading.Lock()

    @property
    def installed(self) -> bool:
        return self.binary is not None

    def safe_env(self, skill_name: str | None, read_dirs=(), allow_write: bool = False) -> dict[str, str]:
        env = {key: os.environ[key] for key in _SAFE_ENV if key in os.environ}
        # An existing AUTOFUSEX agent secret can be consumed by the local CLI,
        # but it is never included in prompts, task payloads or logs.
        if os.environ.get("AUTOFUSEX_AGENT_API_KEY"):
            if self.provider == "codex" and not env.get("OPENAI_API_KEY"):
                env["OPENAI_API_KEY"] = os.environ["AUTOFUSEX_AGENT_API_KEY"]
            elif self.provider == "cannbot" and not env.get("CANNBOT_API_KEY"):
                env["CANNBOT_API_KEY"] = os.environ["AUTOFUSEX_AGENT_API_KEY"]
        permissions = {"bash": "deny", "edit": "deny", "write": "deny", "task": "deny",
                       "webfetch": "deny", "websearch": "deny", "external_directory": "deny",
                       "read": "allow", "list": "allow", "glob": "allow", "grep": "allow"}
        if allow_write:
            permissions.update({"bash": "allow", "edit": "allow", "write": "allow"})
        if read_dirs:
            rules = {"*": "deny"}
            for directory in read_dirs:
                path = str(Path(directory).resolve())
                rules[path] = "allow"
                rules[path + "/**"] = "allow"
            permissions["external_directory"] = rules
        if skill_name:
            permissions["skill"] = {"*": "deny", skill_name: "allow"}
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps({
            "skills": {"paths": [str(Path(__file__).resolve().with_name("skills"))]},
            "permission": permissions,
        })
        env["OPENCODE_DISABLE_EXTERNAL_SKILLS"] = "1"
        env["OPENCODE_DISABLE_PROJECT_CONFIG"] = "1"
        env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
        return env

    def _command(self, prompt: str, workdir: Path) -> tuple[list[str], str | None]:
        prefix = [self.binary or self.command[0], *self.command[1:]]
        if self.provider == "cannbot":
            # CANNBot's shim closes stdin, so the prompt is a positional argument.
            message = prompt
            if len(prompt.encode("utf-8")) > 60_000:
                prompt_file = workdir / "prompt.txt"
                prompt_file.write_text(prompt, encoding="utf-8")
                return [*prefix, "run", "--pure", "--format", "json", "--dir", str(workdir),
                        "-f", str(prompt_file), "-m", self.model,
                        "请严格按附件 prompt.txt 中的完整任务要求执行。"], None
            return [*prefix, "run", "--pure", "--format", "json", "--dir", str(workdir),
                    "-m", self.model, message], None
        if self.provider == "codex":
            command = [*prefix, "exec", "--sandbox", "read-only", "--disable", "shell_tool",
                       "--disable", "unified_exec", "--disable", "plugins", "-c", "mcp_servers={}",
                       "-c", 'web_search="disabled"']
            if self.model != "default":
                command.extend(["--model", self.model])
            return [*command, "--json", "--skip-git-repo-check", "-"], prompt
        return [*prefix, "run", "--format", "json", "--pure", "-m", self.model], prompt

    def detect_version(self) -> str:
        if not self.binary:
            return ""
        try:
            command = [self.binary, *self.command[1:], "--version"]
            result = subprocess.run(command, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=10,
                                    env={key: os.environ[key] for key in _SAFE_ENV if key in os.environ})
            self.version = result.stdout.strip().splitlines()[0][:128] if result.stdout.strip() else ""
        except (OSError, subprocess.SubprocessError):
            self.version = ""
        return self.version

    def terminate_active(self, grace: float = 5.0) -> None:
        """Stop active CLI process groups so worker shutdown leaves no orphans."""
        with self._active_lock:
            processes = list(self._active)
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + max(0.0, grace)
        while any(process.poll() is None for process in processes) and time.monotonic() < deadline:
            time.sleep(0.05)
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def run(self, prompt: str, workdir: Path, *, skill_name: str | None = None,
            artifact_name: str = "result.json", timeout: float | None = None,
            read_dirs=(), allow_write: bool = False) -> dict[str, Any]:
        workdir = Path(workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.binary:
            raise AgentCliError("Agent CLI is not installed")
        effective_timeout = self.timeout if timeout is None else float(timeout)
        if not 1 <= effective_timeout <= 86400:
            raise AgentCliError("Agent timeout must be in 1..86400 seconds")
        command, stdin_text = self._command(prompt, workdir)
        started = time.perf_counter()
        process = None
        output = ""
        timed_out = False
        try:
            with (workdir / "agent.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command, cwd=str(workdir), env=self.safe_env(skill_name, read_dirs, allow_write),
                    stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace", start_new_session=True,
                )
                with self._active_lock:
                    self._active.add(process)
                try:
                    output, _ = process.communicate(stdin_text, timeout=effective_timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        output, _ = process.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        output, _ = process.communicate()
                log.write(output or "")
        except OSError as exc:
            raise AgentCliError(f"failed to start Agent CLI: {exc}", retryable=True) from exc
        finally:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if process is not None:
                with self._active_lock:
                    self._active.discard(process)
        elapsed = round(time.perf_counter() - started, 3)
        (workdir / "run.json").write_text(json.dumps({
            "provider": self.provider, "model": self.model, "returncode": process.returncode if process else None,
            "timed_out": timed_out, "elapsed_s": elapsed,
        }), encoding="utf-8")
        if timed_out:
            raise AgentCliError(f"Agent CLI timed out after {effective_timeout}s", retryable=True)
        if process is None or process.returncode != 0:
            raise AgentCliError(f"Agent CLI exited with code {process.returncode if process else 'unknown'}",
                                retryable=True)
        result = _json_text(output)
        if not isinstance(result, dict):
            raise AgentCliError("Agent result must be a JSON object")
        if Path(artifact_name).name != artifact_name or not artifact_name.endswith(".json"):
            raise AgentCliError("invalid Agent artifact name")
        (workdir / artifact_name).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
