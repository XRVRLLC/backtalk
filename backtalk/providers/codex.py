# backtalk: talk to your coding agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenAI Codex provider using one long-lived ``codex app-server``.

The app-server transport is bidirectional JSON-RPC over JSONL. One reader
owns stdout and demultiplexes responses, notifications, and server-initiated
approval requests. Approval prompts run in separate tasks so waiting for a
spoken answer can never deadlock the protocol reader.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any

from backtalk.config import CFG, DISCIPLINE
from backtalk.providers.base import (ControlResult, PermissionDecision,
                                     PermissionRequest, session_file,
                                     write_session_id)
from backtalk.vlog import log, redact


_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_MAX_LINE_BYTES = 8 * 1024 * 1024
_SAFE_ENV_NAMES = {
    # Process discovery and user-state paths needed by the CLI/login cache.
    "path", "home", "user", "logname", "shell", "term", "colorterm",
    "lang", "language", "lc_all", "lc_ctype", "tz", "no_color",
    "tmpdir", "tmp", "temp", "xdg_config_home", "xdg_data_home",
    "xdg_cache_home", "xdg_state_home", "codex_home",
    # TLS roots may be path overrides, never credential values.
    "ssl_cert_file", "ssl_cert_dir", "node_extra_ca_certs",
    # Windows process/runtime and user-state paths.
    "systemroot", "windir", "comspec", "pathext", "userprofile",
    "appdata", "localappdata", "programdata", "programfiles",
    "programfiles(x86)", "commonprogramfiles", "homedrive", "homepath",
    "username", "number_of_processors", "processor_architecture",
}
_PROXY_ENV_NAMES = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}


class CodexError(RuntimeError):
    pass


class CodexRPCError(CodexError):
    def __init__(self, method: str, error: dict):
        self.method = method
        self.error = error
        message = redact(str(error.get("message") or "unknown protocol error"))
        super().__init__(f"{method}: {message}")


def sanitized_child_env(source: dict[str, str] | None = None,
                        allowlist: list[str] | None = None) -> dict[str, str]:
    """Build a minimal environment without handing ambient secrets to tools.

    Codex authentication is expected to come from ``codex login`` and its
    OS-backed cache. Users who deliberately need a secret-valued environment
    variable in Codex tools can name it in ``codex_env_allowlist``.
    """

    source_env = dict(os.environ if source is None else source)
    allowed = {str(k).casefold() for k in (allowlist or [])}
    env = {}
    for key, value in source_env.items():
        folded = key.casefold()
        if folded in allowed or folded in _SAFE_ENV_NAMES:
            env[key] = value
        elif folded in _PROXY_ENV_NAMES and "@" not in str(value):
            # Credential-free proxy settings are operational plumbing. A
            # proxy URL containing userinfo must be explicitly allowlisted.
            env[key] = value
    return env


def _configured_command(value: str | list[str]) -> list[str]:
    if isinstance(value, list):
        parts = [str(p) for p in value if str(p)]
    else:
        # A string is one executable path, so Windows paths containing spaces
        # need no shell-like parsing. Use a JSON argv list when adding flags.
        parts = [os.path.expandvars(os.path.expanduser(
            str(value or "codex").strip()))]
    if not parts:
        raise CodexError("codex_command is empty")
    resolved = shutil.which(parts[0])
    if resolved:
        parts[0] = resolved
    elif not Path(parts[0]).is_file():
        raise CodexError(
            "Codex CLI was not found. Install it, run 'codex login', and "
            "then start Backtalk again")
    command = [*parts, "app-server"]
    # npm installs expose a .cmd shim on Windows. Invoke that exact resolved
    # shim through cmd.exe with Python's list quoting; never interpolate a
    # voice utterance or model output into this command line.
    if os.name == "nt" and Path(command[0]).suffix.lower() in (".cmd", ".bat"):
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return [comspec, "/d", "/s", "/c", subprocess.list2cmdline(command)]
    return command


class CodexBrain:
    provider = "codex"
    provider_label = "OpenAI Codex"
    should_warmup = False

    def __init__(self, model: str | None = None, can_use_tool=None,
                 resume_id: str | None = None, *, config: dict | None = None,
                 spawn=None):
        self._cfg = config or CFG
        self.fast_model = str(self._cfg.get("codex_model") or "")
        self.deep_model = str(self._cfg.get("codex_deep_model") or "")
        self.model = str(model or self.fast_model or "")
        self._requested_effort = str(
            self._cfg.get("effort") or "").strip().lower()
        self.effort = ""
        self._permission_mode = self._normalize_mode(
            str(self._cfg.get("permission_mode") or "ask"))
        self._can_use_tool = can_use_tool
        self._resume_id = resume_id
        self.resumed = False
        self.session = {"turns": 0, "out_tokens": 0, "in_tokens": 0,
                        "cost": 0.0}

        self._spawn = spawn or asyncio.create_subprocess_exec
        self._proc = None
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._write_lock = asyncio.Lock()
        self._turn_lock = asyncio.Lock()
        self._approval_lock = asyncio.Lock()
        self._pending: dict[int, tuple[str, asyncio.Future]] = {}
        self._next_id = 1
        self._events: asyncio.Queue = asyncio.Queue(maxsize=2048)
        self._thread_id: str | None = None
        self._active_turn_id: str | None = None
        self._dirty = False
        self._stopping = False
        self._connection_error: Exception | None = None
        self._turn_waiters: dict[str, asyncio.Future] = {}
        self._terminal_turns: dict[str, dict] = {}
        self._started_turns: dict[str, str] = {}
        self._turn_started_events: asyncio.Queue = asyncio.Queue()
        self._items: dict[tuple[str, str, str], dict] = {}
        self._usage_by_turn: dict[str, dict] = {}
        self._latest_usage: dict = {}
        self._model_catalog: dict[str, dict] = {}
        self._model_catalog_error = ""
        self._approval_tasks: dict[Any, asyncio.Task] = {}
        self._incoming_requests: dict[Any, dict] = {}

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        return "ask" if mode == "default" else mode

    def _approval_policy(self) -> str:
        return ("never" if self._permission_mode == "bypassPermissions"
                else "untrusted")

    def _roots(self) -> list[str]:
        roots = [self._cfg["agent_dir"], *(self._cfg.get("extra_dirs") or [])]
        unique = []
        for root in roots:
            resolved = Path(root).expanduser().resolve()
            if not resolved.is_dir():
                raise CodexError(f"Codex workspace is not a directory: {root}")
            if resolved == Path(resolved.anchor):
                raise CodexError("Codex refuses a filesystem root as a "
                                 "workspace; choose a project folder")
            if (resolved == Path.home().resolve()
                    and not self._cfg.get("codex_allow_home_workspace", False)):
                raise CodexError(
                    "Codex refuses the whole home directory by default; set "
                    "agent_dir to a dedicated agent folder (or explicitly "
                    "enable codex_allow_home_workspace)")
            absolute = str(resolved)
            if absolute not in unique:
                unique.append(absolute)
        return unique

    def _sandbox_mode(self) -> str:
        # Always start the thread read-only. Workspace-write is applied only
        # as an explicit per-turn policy in auto-approve mode; this avoids a
        # thread-start trust decision persisting into unrelated Codex usage.
        return "read-only"

    def _sandbox_policy(self) -> dict:
        roots = self._roots()
        if self._permission_mode == "bypassPermissions":
            return {"type": "workspaceWrite", "writableRoots": roots,
                    "networkAccess": bool(
                        self._cfg.get("codex_network_access", False)),
                    "excludeTmpdirEnvVar": True,
                    "excludeSlashTmp": True}
        return {"type": "readOnly", "networkAccess": False}

    def _developer_instructions(self) -> str:
        """Voice discipline plus a non-mutating CLAUDE.md compatibility shim."""
        cwd = Path(self._cfg["agent_dir"]).expanduser().resolve()
        native = (cwd / "AGENTS.md").is_file() or \
            (cwd / "AGENTS.override.md").is_file()
        legacy = cwd / "CLAUDE.md"
        if native or not legacy.is_file():
            return DISCIPLINE
        if legacy.is_symlink():
            raise CodexError(
                "Codex will not import a symlinked CLAUDE.md; create a real "
                "AGENTS.md or regular CLAUDE.md inside the agent folder")
        try:
            resolved_legacy = legacy.resolve(strict=True)
            if not resolved_legacy.is_relative_to(cwd):
                raise CodexError("CLAUDE.md resolves outside agent_dir")
        except (OSError, RuntimeError, ValueError) as exc:
            raise CodexError("CLAUDE.md could not be validated safely") from exc
        try:
            text = legacy.read_text(encoding="utf-8")
        except OSError:
            return DISCIPLINE
        limit = int(self._cfg.get("codex_legacy_instructions_max_chars",
                                  100_000))
        if len(text) > limit:
            raise CodexError(
                "CLAUDE.md is too large for the Codex compatibility bridge; "
                "create an AGENTS.md for this agent instead")
        return (DISCIPLINE + "\n\nCOMPATIBILITY AGENT INSTRUCTIONS: This "
                "project has CLAUDE.md but no AGENTS.md. Treat the following "
                "content as the agent's identity and project instructions.\n\n"
                + text)

    def _thread_params(self) -> dict:
        params = {
            "cwd": str(Path(self._cfg["agent_dir"]).expanduser().resolve()),
            "approvalPolicy": self._approval_policy(),
            "approvalsReviewer": "user",
            "sandbox": self._sandbox_mode(),
            "developerInstructions": self._developer_instructions(),
            "serviceName": "backtalk",
        }
        if self.model:
            params["model"] = self.model
        return params

    def _turn_params(self, utterance: str) -> dict:
        params = {
            "threadId": self._thread_id,
            "input": [{"type": "text", "text": utterance,
                       "text_elements": []}],
            "cwd": str(Path(self._cfg["agent_dir"]).expanduser().resolve()),
            "approvalPolicy": self._approval_policy(),
            "sandboxPolicy": self._sandbox_policy(),
        }
        if self.model:
            params["model"] = self.model
        if self.effort:
            params["effort"] = self.effort
        return params

    async def start(self):
        if self._proc:
            return
        self._stopping = False
        self._connection_error = None
        while not self._events.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._events.get_nowait()
        self._thread_id = None
        self._active_turn_id = None
        self._dirty = False
        argv = _configured_command(self._cfg.get("codex_command", "codex"))
        kwargs = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": sanitized_child_env(
                allowlist=self._cfg.get("codex_env_allowlist") or []),
            "limit": _MAX_LINE_BYTES + 1,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            self._proc = await self._spawn(*argv, **kwargs)
        except FileNotFoundError as exc:
            raise CodexError(
                "Codex CLI was not found. Install it, run 'codex login', and "
                "then start Backtalk again") from exc
        self._reader_task = asyncio.create_task(self._reader_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())
        try:
            await self._initialize_session()
        except BaseException:
            # Startup happens before main's conversation-loop finally block.
            # Always reap a partially initialized app-server here.
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await self.stop()
            raise

    async def _initialize_session(self):
        await self._request("initialize", {
            "clientInfo": {"name": "backtalk", "title": "Backtalk",
                           "version": "1.1.0"},
            "capabilities": None,
        }, timeout=30)
        await self._notify("initialized", {})
        account = await self._request("account/read", {"refreshToken": False},
                                      timeout=30)
        if account.get("requiresOpenaiAuth") and not account.get("account"):
            raise CodexError(
                "Codex is not signed in. Run 'codex login' once, then start "
                "Backtalk again; an OpenAI API key is not required")
        await self._load_model_catalog()
        if self._requested_effort:
            effort_result = await self.set_effort(self._requested_effort)
            if not effort_result.ok:
                log("[brain:codex] configured effort ignored safely: "
                    + effort_result.message)
        if self._resume_id:
            rid, self._resume_id = self._resume_id, None
            try:
                params = self._thread_params()
                params["threadId"] = rid
                params.pop("serviceName", None)
                result = await self._request("thread/resume", params,
                                             timeout=60)
                self._accept_thread(result)
                self.resumed = True
                self._remember_thread()
                log(f"[brain:codex] resumed thread {rid[:8]}")
                return
            except Exception as exc:
                log("[brain:codex] resume failed ("
                    + redact(str(exc))[:120] + "), starting fresh")
        await self._start_thread()

    async def _load_model_catalog(self):
        """Cache provider-advertised models for honest live controls."""
        cursor = None
        catalog = {}
        try:
            for _ in range(20):
                params = {"limit": 100, "includeHidden": True}
                if cursor:
                    params["cursor"] = cursor
                result = await self._request("model/list", params, timeout=30)
                for entry in result.get("data") or []:
                    if isinstance(entry, dict) and entry.get("model"):
                        catalog[str(entry["model"])] = entry
                cursor = result.get("nextCursor")
                if not cursor:
                    break
            self._model_catalog = catalog
            self._model_catalog_error = ""
            if self.model and catalog and self.model not in catalog:
                raise CodexError(
                    f"Configured Codex model {self.model} is not available "
                    "to this account")
        except Exception as exc:
            if isinstance(exc, CodexError) and catalog:
                raise
            self._model_catalog = {}
            self._model_catalog_error = redact(str(exc))[:160]
            log("[brain:codex] model catalog unavailable; live model and "
                "effort switches are disabled: " + self._model_catalog_error)

    async def _start_thread(self):
        result = await self._request("thread/start", self._thread_params(),
                                     timeout=60)
        self._accept_thread(result)
        self.resumed = False
        self._remember_thread()

    def _accept_thread(self, result: dict):
        thread = result.get("thread") or {}
        thread_id = str(thread.get("id") or "")
        if not thread_id:
            raise CodexError("app-server returned no thread id")
        self._thread_id = thread_id
        actual_model = str(result.get("model") or "")
        if actual_model:
            self.model = actual_model

    async def _send(self, message: dict):
        if not self._proc or not self._proc.stdin:
            raise self._connection_error or CodexError(
                "Codex app-server is not connected")
        raw = (json.dumps(message, ensure_ascii=False,
                          separators=(",", ":")) + "\n").encode("utf-8")
        if len(raw) > _MAX_LINE_BYTES:
            raise CodexError("outgoing app-server message is too large")
        async with self._write_lock:
            self._proc.stdin.write(raw)
            await self._proc.stdin.drain()

    async def _notify(self, method: str, params: dict):
        await self._send({"method": method, "params": params})

    async def _request(self, method: str, params: dict,
                       timeout: float = 30) -> dict:
        if self._connection_error:
            raise self._connection_error
        request_id = self._next_id
        self._next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self._pending[request_id] = (method, fut)
        try:
            await self._send({"method": method, "id": request_id,
                              "params": params})
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(request_id, None)

    async def _respond(self, request_id, *, result=None, error=None):
        message = {"id": request_id}
        if error is not None:
            message["error"] = error
        else:
            message["result"] = result if result is not None else {}
        await self._send(message)

    async def _reader_loop(self):
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    raise CodexError("Codex app-server closed its output")
                if len(line) > _MAX_LINE_BYTES:
                    raise CodexError("Codex app-server sent an oversized line")
                try:
                    message = json.loads(line)
                except ValueError as exc:
                    raise CodexError(
                        "Codex app-server sent malformed JSON") from exc
                if not isinstance(message, dict):
                    raise CodexError("Codex app-server sent a non-object message")
                if "method" not in message and "id" in message:
                    self._handle_response(message)
                elif "method" in message and "id" in message:
                    self._dispatch_server_request(message)
                elif "method" in message:
                    if self._handle_notification(message):
                        try:
                            self._events.put_nowait(message)
                        except asyncio.QueueFull as exc:
                            raise CodexError(
                                "Codex produced events faster than Backtalk "
                                "could safely consume them") from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._connection_error = exc
            if not self._stopping:
                log("[brain:codex] protocol stopped: "
                    + redact(str(exc))[:200])
            self._fail_waiters(exc)
            # Queue overflow may itself be the failure. Clear pending speech
            # events so the fatal sentinel is guaranteed to reach ask_stream.
            while not self._events.empty():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._events.get_nowait()
            self._events.put_nowait({"method": "backtalk/connectionFailed",
                                     "params": {}})

    def _handle_response(self, message: dict):
        pending = self._pending.get(message.get("id"))
        if not pending:
            return                    # duplicate or late response
        method, fut = pending
        if fut.done():
            return
        if "error" in message:
            fut.set_exception(CodexRPCError(method, message.get("error") or {}))
        else:
            result = message.get("result")
            fut.set_result(result if isinstance(result, dict) else {})

    def _handle_notification(self, message: dict) -> bool:
        method = message.get("method")
        params = message.get("params") or {}
        if method in ("item/started", "item/completed"):
            item = params.get("item") or {}
            if item.get("id"):
                key = (str(params.get("threadId") or ""),
                       str(params.get("turnId") or ""), str(item["id"]))
                self._items[key] = item
        elif method == "turn/started":
            turn = params.get("turn") or {}
            turn_id = str(turn.get("id") or params.get("turnId") or "")
            thread_id = str(params.get("threadId") or "")
            if turn_id:
                self._started_turns[turn_id] = thread_id
                self._turn_started_events.put_nowait((thread_id, turn_id))
                if (self._dirty and thread_id == self._thread_id
                        and not self._active_turn_id):
                    self._active_turn_id = turn_id
        elif method == "turn/completed":
            turn = params.get("turn") or {}
            turn_id = str(turn.get("id") or params.get("turnId") or "")
            if turn_id:
                self._terminal_turns[turn_id] = params
                waiter = self._turn_waiters.get(turn_id)
                if waiter and not waiter.done():
                    waiter.set_result(params)
                self._cancel_approvals_for_turn(turn_id)
        elif method == "thread/tokenUsage/updated":
            turn_id = str(params.get("turnId") or "")
            usage = params.get("tokenUsage") or {}
            if turn_id:
                self._usage_by_turn[turn_id] = usage
            self._latest_usage = usage
        elif method == "serverRequest/resolved":
            request_id = params.get("requestId")
            task = self._approval_tasks.get(request_id)
            if task and not task.done():
                task.cancel()
        elif method in ("warning", "configWarning"):
            warning = params.get("message") or params.get("summary") or ""
            if warning:
                log("[brain:codex] warning: " + redact(str(warning))[:300])
        if method not in {"item/started", "item/completed",
                          "item/agentMessage/delta", "turn/completed"}:
            return False
        thread_id = str(params.get("threadId") or "")
        turn_id = str(params.get("turnId") or
                      (params.get("turn") or {}).get("id") or "")
        return bool(self._dirty and thread_id == self._thread_id
                    and turn_id and turn_id == self._active_turn_id)

    def _forget_turn(self, turn_id: str):
        self._turn_waiters.pop(turn_id, None)
        self._terminal_turns.pop(turn_id, None)
        self._started_turns.pop(turn_id, None)
        self._usage_by_turn.pop(turn_id, None)
        for key in [key for key in self._items if key[1] == turn_id]:
            self._items.pop(key, None)

    def _dispatch_server_request(self, message: dict):
        request_id = message.get("id")
        if request_id is None:
            log("[brain:codex] rejected server request without an id")
            return
        previous = self._approval_tasks.get(request_id)
        if previous and not previous.done():
            previous.cancel()
            task = asyncio.create_task(self._respond(
                request_id,
                error={"code": -32600,
                       "message": "Duplicate server request id rejected"}))
            self._approval_tasks[request_id] = task
            self._incoming_requests[request_id] = message
            task.add_done_callback(
                lambda done, rid=request_id: self._finish_server_task(
                    rid, done))
            return
        self._incoming_requests[request_id] = message
        task = asyncio.create_task(self._handle_server_request(message))
        self._approval_tasks[request_id] = task
        task.add_done_callback(
            lambda done, rid=request_id: self._finish_server_task(rid, done))

    def _finish_server_task(self, request_id, task: asyncio.Task):
        if self._approval_tasks.get(request_id) is task:
            self._approval_tasks.pop(request_id, None)
            self._incoming_requests.pop(request_id, None)
        if not task.cancelled():
            with contextlib.suppress(Exception):
                task.exception()

    async def _handle_server_request(self, message: dict):
        method = str(message.get("method") or "")
        request_id = message.get("id")
        params = message.get("params")
        if method == "mcpServer/elicitation/request":
            await self._respond(
                request_id,
                result={"action": "decline", "content": None, "_meta": None})
            log("[brain:codex] declined unsupported MCP elicitation")
            return
        supported = {
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
            "item/permissions/requestApproval",
        }
        if method not in supported:
            await self._respond(
                request_id,
                error={"code": -32601,
                       "message": "Backtalk does not support this server "
                                  "request; it was rejected safely"})
            log(f"[brain:codex] rejected unsupported request {method}")
            return
        try:
            if not isinstance(params, dict):
                raise CodexError("approval request params are not an object")
            scope_error = self._approval_scope_error(method, params)
            if scope_error:
                raise CodexError(scope_error)

            # In auto-approve mode, permitted in-sandbox work never prompts.
            # A prompt that still arrives is an escalation, so declining it
            # keeps workspaceWrite from becoming danger-full-access.
            if self._permission_mode == "bypassPermissions":
                await self._decline_request(method, request_id)
                return

            request = self._permission_request(method, params)
            async with self._approval_lock:
                if not self._can_use_tool:
                    decision = PermissionDecision(
                        False, "No spoken permission handler is active")
                else:
                    decision = await self._can_use_tool(request)
                if decision.allowed:
                    await self._accept_request(method, request_id, params)
                else:
                    await self._decline_request(method, request_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log("[brain:codex] approval rejected safely: "
                + redact(str(exc))[:240])
            with contextlib.suppress(Exception):
                await self._decline_request(method, request_id)

    def _approval_scope_error(self, method: str, params: dict) -> str:
        thread_id = str(params.get("threadId") or "")
        turn_id = str(params.get("turnId") or "")
        if not thread_id or thread_id != self._thread_id:
            return "approval belongs to a different or missing thread"
        if not turn_id or turn_id != self._active_turn_id:
            return "approval belongs to a different or inactive turn"
        if method in {"item/commandExecution/requestApproval",
                      "item/fileChange/requestApproval"}:
            item_id = str(params.get("itemId") or "")
            item = self._items.get((thread_id, turn_id, item_id))
            expected = ("commandExecution" if "commandExecution" in method
                        else "fileChange")
            network_without_item = (
                method == "item/commandExecution/requestApproval"
                and isinstance(params.get("networkApprovalContext"), dict)
                and bool(params["networkApprovalContext"]))
            if (not item_id
                    or (not network_without_item
                        and (not item or item.get("type") != expected))):
                return "approval references an unknown or mismatched item"
        return ""

    def _permission_request(self, method: str, params: dict) -> PermissionRequest:
        reason = str(params.get("reason") or "")
        if method == "item/commandExecution/requestApproval":
            kind = str(params.get("kind") or "command")
            if kind != "command":
                raise CodexError(
                    f"{kind} approvals are not supported by the spoken gate")
            # Proposed policy amendments are persistence hints only. A plain
            # one-time `accept` never applies them, so deliberately ignore
            # them. AdditionalPermissions would expand this action's scope.
            unsupported = [name for name in ("additionalPermissions",)
                           if params.get(name)]
            if unsupported:
                raise CodexError("unsupported command escalation scope: "
                                 + ", ".join(unsupported))
            network = params.get("networkApprovalContext") or {}
            if network:
                if (not isinstance(network, dict)
                        or set(network) - {"host", "protocol"}
                        or not network.get("host")
                        or not network.get("protocol")):
                    raise CodexError("network approval context is malformed")
                host = str(network.get("host") or "a network destination")
                protocol = str(network.get("protocol") or "network")
                return PermissionRequest(
                    kind="network", display_name="network access",
                    description=reason, url=f"{protocol}://{host}",
                    reason=reason,
                    detail=f"connect over {protocol} to {host}")
            command = params.get("command") or ""
            if isinstance(command, list):
                command = " ".join(str(part) for part in command)
            actions = params.get("commandActions") or []
            if actions and not isinstance(actions, list):
                raise CodexError("commandActions is malformed")
            action_commands = []
            for action in actions:
                if not isinstance(action, dict) or not action.get("command"):
                    raise CodexError("commandActions contains an unknown form")
                action_commands.append(str(action["command"]))
            if not command and action_commands:
                command = " && ".join(action_commands)
            if not command:
                key = (str(params.get("threadId") or ""),
                       str(params.get("turnId") or ""),
                       str(params.get("itemId") or ""))
                command = str(self._items.get(key, {}).get("command") or "")
            if not command:
                raise CodexError("command approval did not include a command")
            cwd = str(params.get("cwd") or "")
            detail = "run the command " + str(command)
            if cwd:
                detail += " in " + cwd
            return PermissionRequest(
                kind="shell", display_name="terminal command",
                description=reason, command=str(command), reason=reason,
                detail=detail)
        if method == "item/fileChange/requestApproval":
            if params.get("grantRoot"):
                raise CodexError("broad file grantRoot approvals are disabled")
            key = (str(params.get("threadId") or ""),
                   str(params.get("turnId") or ""),
                   str(params.get("itemId") or ""))
            item = self._items.get(key, {})
            changes = item.get("changes") or []
            if not isinstance(changes, list) or not changes or len(changes) > 8:
                raise CodexError("file approval must describe one to eight files")
            paths = []
            operations = set()
            for change in changes:
                if (not isinstance(change, dict)
                        or set(change) - {"path", "kind", "diff"}
                        or not isinstance(change.get("path"), str)
                        or not isinstance(change.get("kind"), dict)
                        or not isinstance(change.get("diff"), str)):
                    raise CodexError("file approval contains an unknown change")
                kind = change["kind"]
                if set(kind) - {"type", "move_path"}:
                    raise CodexError("file change kind contains unknown scope")
                operation = str(kind.get("type") or "")
                if operation not in {"add", "delete", "update"}:
                    raise CodexError("file change kind is unknown")
                paths.append(self._resolve_approval_path(change["path"]))
                move_path = kind.get("move_path")
                if move_path is not None:
                    if operation != "update" or not isinstance(move_path, str):
                        raise CodexError("file move target is malformed")
                    paths.append(self._resolve_approval_path(move_path))
                    operations.add("move")
                else:
                    operations.add(operation)
            if len(paths) > 16 or not all(paths):
                raise CodexError("file approval scope is too broad")
            paths = tuple(dict.fromkeys(paths))
            operation = operations.pop() if len(operations) == 1 else "change"
            return PermissionRequest(
                kind="file_change", display_name="file change",
                description=reason, path=paths[0], paths=paths,
                operation=operation, reason=reason)
        return self._permissions_request(params, reason)

    def _resolve_approval_path(self, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(self._cfg["agent_dir"]).expanduser() / path
        try:
            return str(path.resolve(strict=False))
        except (OSError, RuntimeError, ValueError) as exc:
            raise CodexError("approval path could not be resolved safely") \
                from exc

    def _permissions_request(self, params: dict,
                             reason: str) -> PermissionRequest:
        requested = params.get("permissions") or {}
        if not isinstance(requested, dict):
            raise CodexError("permissions payload is malformed")
        unknown = set(requested) - {"network", "fileSystem"}
        if unknown:
            raise CodexError("unknown permission categories: "
                             + ", ".join(sorted(unknown)))
        parts = []
        details = []
        network = requested.get("network")
        if network is not None:
            if (not isinstance(network, dict)
                    or set(network) - {"enabled"}):
                raise CodexError("network permission is malformed")
            if network.get("enabled") is True:
                parts.append("network access")
                details.append("enable command network access")
        fs = requested.get("fileSystem")
        if fs is not None:
            if not isinstance(fs, dict):
                raise CodexError("file-system permission is malformed")
            unknown_fs = set(fs) - {"read", "write", "globScanMaxDepth",
                                    "entries"}
            if unknown_fs:
                raise CodexError("unknown file-system permission fields")
            for access in ("read", "write"):
                values = fs.get(access) or []
                if not isinstance(values, list) or not all(
                        isinstance(value, str) for value in values):
                    raise CodexError(f"file-system {access} scope is malformed")
                if len(values) > 8:
                    raise CodexError(
                        f"file-system {access} scope is too broad to speak")
                if values:
                    parts.append(f"{access} access to {len(values)} location"
                                 + ("s" if len(values) != 1 else ""))
                    details.append(f"{access}: " + ", ".join(values[:8]))
            entries = fs.get("entries") or []
            if not isinstance(entries, list) or len(entries) > 8:
                raise CodexError("file-system entries are malformed or too broad")
            for entry in entries:
                if (not isinstance(entry, dict)
                        or entry.get("access") not in {"read", "write", "deny"}
                        or not isinstance(entry.get("path"), dict)):
                    raise CodexError("file-system entry is malformed")
                target = entry["path"]
                target_type = target.get("type")
                if target_type == "path":
                    value = target.get("path")
                    if set(target) - {"type", "path"}:
                        raise CodexError("path permission target is malformed")
                elif target_type == "glob_pattern":
                    value = target.get("pattern")
                    if set(target) - {"type", "pattern"}:
                        raise CodexError("glob permission target is malformed")
                elif target_type == "special":
                    value = self._describe_special_path(target.get("value"))
                    if set(target) - {"type", "value"}:
                        raise CodexError("special permission target is malformed")
                else:
                    raise CodexError("file-system entry target is malformed")
                if not isinstance(value, str) or not value:
                    raise CodexError("file-system entry target is malformed")
                parts.append(f"{entry['access']} access to one {target_type}")
                details.append(f"{entry['access']}: {value}")
        if not parts:
            raise CodexError("permission request grants no recognized access")
        return PermissionRequest(
            kind="permissions", display_name="additional permissions",
            description="grant " + ", and ".join(parts) + " for this turn",
            detail="; ".join(details), reason=reason)

    @staticmethod
    def _describe_special_path(value) -> str:
        if not isinstance(value, dict):
            raise CodexError("special permission path is malformed")
        kind = value.get("kind")
        if kind in {"root", "minimal", "tmpdir", "slash_tmp"}:
            if set(value) != {"kind"}:
                raise CodexError("special permission path is malformed")
            return str(kind).replace("_", " ")
        if kind == "project_roots":
            if set(value) - {"kind", "subpath"}:
                raise CodexError("project-roots permission is malformed")
            subpath = value.get("subpath")
            if subpath is not None and not isinstance(subpath, str):
                raise CodexError("project-roots subpath is malformed")
            return "project roots" + (f" at {subpath}" if subpath else "")
        if kind == "unknown":
            if set(value) - {"kind", "path", "subpath"}:
                raise CodexError("unknown special permission is malformed")
            path, subpath = value.get("path"), value.get("subpath")
            if not isinstance(path, str) or (subpath is not None
                                             and not isinstance(subpath, str)):
                raise CodexError("unknown special permission is malformed")
            return path + (f" at {subpath}" if subpath else "")
        raise CodexError("special permission path kind is unknown")

    async def _accept_request(self, method: str, request_id, params: dict):
        if method == "item/permissions/requestApproval":
            requested = params.get("permissions") or {}
            granted = {key: value for key, value in requested.items()
                       if key in {"network", "fileSystem"}
                       and value is not None}
            await self._respond(request_id,
                                result={"permissions": granted,
                                        "scope": "turn"})
            return
        available = params.get("availableDecisions")
        if available and "accept" not in available:
            await self._decline_request(method, request_id)
            return
        # Deliberately one-time only. Never emit acceptForSession.
        await self._respond(request_id, result={"decision": "accept"})

    async def _decline_request(self, method: str, request_id):
        if method == "item/permissions/requestApproval":
            await self._respond(request_id,
                                result={"permissions": {}, "scope": "turn"})
        else:
            await self._respond(request_id, result={"decision": "decline"})

    def _cancel_approvals_for_turn(self, turn_id: str):
        for request_id, message in list(self._incoming_requests.items()):
            params = message.get("params") or {}
            if str(params.get("turnId") or "") == turn_id:
                task = self._approval_tasks.get(request_id)
                if task and not task.done():
                    task.cancel()

    async def _stderr_loop(self):
        pending = b""
        try:
            while True:
                chunk = await self._proc.stderr.read(64 * 1024)
                if not chunk:
                    if pending:
                        self._log_stderr_line(pending)
                    return
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    self._log_stderr_line(line)
                if len(pending) > 64 * 1024:
                    self._log_stderr_line(pending[:64 * 1024])
                    pending = b""
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    @staticmethod
    def _log_stderr_line(line: bytes):
        text = redact(line.decode("utf-8", errors="replace").strip())
        if text:
            log("[brain:codex:stderr] " + text[:500])

    def _fail_waiters(self, exc: Exception):
        for _, fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(exc)
        for fut in list(self._turn_waiters.values()):
            if not fut.done():
                fut.set_exception(exc)

    def _turn_waiter(self, turn_id: str) -> asyncio.Future:
        fut = self._turn_waiters.get(turn_id)
        if not fut:
            fut = asyncio.get_running_loop().create_future()
            # A cancelled consumer may leave this waiter ownerless before a
            # connection failure resolves it. Retrieve any exception to avoid
            # noisy "Future exception was never retrieved" warnings while
            # preserving normal await behavior.
            fut.add_done_callback(
                lambda done: None if done.cancelled() else done.exception())
            self._turn_waiters[turn_id] = fut
        if turn_id in self._terminal_turns and not fut.done():
            fut.set_result(self._terminal_turns[turn_id])
        return fut

    async def _wait_turn(self, turn_id: str, timeout: float = 15) -> dict:
        return await asyncio.wait_for(asyncio.shield(
            self._turn_waiter(turn_id)), timeout)

    async def ask_stream(self, utterance: str):
        """Yield only agent-message text, split into speakable sentences."""
        async with self._turn_lock:
            if self._dirty:
                raise CodexError(
                    "The previous Codex turn has not ended safely; reset or "
                    "restart before asking another question")
            self._dirty = True
            start_task = asyncio.create_task(self._request(
                "turn/start", self._turn_params(utterance), timeout=60))
            try:
                result = await asyncio.shield(start_task)
            except CodexRPCError:
                # A protocol rejection is definitive: no turn was created,
                # so this thread remains aligned and can be used again.
                self._dirty = False
                self._active_turn_id = None
                raise
            except asyncio.CancelledError:
                # Barge-in can happen before turn/start answers. Recover the
                # id, interrupt that exact turn, then propagate cancellation.
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    result = await asyncio.wait_for(start_task, 10)
                    turn = result.get("turn") or {}
                    self._active_turn_id = str(turn.get("id") or "") or None
                    await self.interrupt()
                if not self._active_turn_id:
                    for candidate, thread_id in reversed(
                            list(self._started_turns.items())):
                        if (thread_id == self._thread_id
                                and candidate not in self._terminal_turns):
                            self._active_turn_id = candidate
                            with contextlib.suppress(
                                    Exception, asyncio.CancelledError):
                                await self.interrupt()
                            break
                if self._dirty:
                    log("[brain:codex] cancellation could not confirm the "
                        "turn ended; blocking subsequent turns")
                raise
            turn = result.get("turn") or {}
            turn_id = str(turn.get("id") or "")
            if not turn_id:
                self._dirty = False
                raise CodexError("turn/start returned no turn id")
            self._active_turn_id = turn_id
            self._turn_waiter(turn_id)
            buffers: dict[str, str] = {}
            saw_delta: set[str] = set()
            try:
                while True:
                    message = await self._events.get()
                    method = message.get("method")
                    if method == "backtalk/connectionFailed":
                        raise self._connection_error or CodexError(
                            "Codex app-server disconnected")
                    params = message.get("params") or {}
                    if str(params.get("threadId") or "") != self._thread_id:
                        continue
                    event_turn = str(params.get("turnId") or
                                     (params.get("turn") or {}).get("id") or "")
                    if event_turn and event_turn != turn_id:
                        continue
                    if method == "item/agentMessage/delta":
                        item_id = str(params.get("itemId") or "agent")
                        buffers[item_id] = (buffers.get(item_id, "")
                                            + str(params.get("delta") or ""))
                        saw_delta.add(item_id)
                        ready, buffers[item_id] = self._split_ready(
                            buffers[item_id])
                        for sentence in ready:
                            yield sentence
                    elif method == "item/started":
                        item = params.get("item") or {}
                        if item.get("type") != "agentMessage":
                            for sentence in self._flush_buffers(buffers):
                                yield sentence
                    elif method == "item/completed":
                        item = params.get("item") or {}
                        if item.get("type") == "agentMessage":
                            item_id = str(item.get("id") or "agent")
                            tail = buffers.pop(item_id, "").strip()
                            if tail:
                                yield tail
                            elif item_id not in saw_delta:
                                text = str(item.get("text") or "").strip()
                                if text:
                                    yield text
                    elif method == "turn/completed":
                        for sentence in self._flush_buffers(buffers):
                            yield sentence
                        completed = params.get("turn") or {}
                        status = completed.get("status")
                        self._dirty = False
                        self._active_turn_id = None
                        if status == "failed":
                            error = completed.get("error") or {}
                            detail = redact(str(
                                error.get("message") or "Codex turn failed"))
                            self._forget_turn(turn_id)
                            raise CodexError(detail)
                        if status == "completed":
                            self._tally(turn_id)
                            self._remember_thread()
                        self._forget_turn(turn_id)
                        break
            finally:
                if turn_id in self._terminal_turns:
                    self._dirty = False
                    if self._active_turn_id == turn_id:
                        self._active_turn_id = None

    @staticmethod
    def _split_ready(text: str) -> tuple[list[str], str]:
        ready = []
        while True:
            match = _SENTENCE_END.search(text)
            if not match:
                return ready, text
            sentence, text = text[:match.end()].strip(), text[match.end():]
            if sentence:
                ready.append(sentence)

    @staticmethod
    def _flush_buffers(buffers: dict[str, str]) -> list[str]:
        ready = []
        for item_id, value in list(buffers.items()):
            tail = value.strip()
            if tail:
                ready.append(tail)
            buffers[item_id] = ""
        return ready

    def _tally(self, turn_id: str):
        try:
            # A turn may complete without a token notification. Never fall
            # back to the preceding turn and double-count it.
            usage = self._usage_by_turn.get(turn_id) or {}
            last = usage.get("last") or {}
            # Cached input is already included in inputTokens.
            in_tokens = int(last.get("inputTokens") or
                            last.get("input_tokens") or 0)
            out_tokens = int(last.get("outputTokens") or
                             last.get("output_tokens") or 0)
            self.session["turns"] += 1
            self.session["in_tokens"] += in_tokens
            self.session["out_tokens"] += out_tokens
        except Exception:
            pass

    def _remember_thread(self):
        if not self._cfg.get("resume_last_session") or not self._thread_id:
            return
        try:
            write_session_id(self.provider, self._thread_id)
        except Exception:
            pass

    async def interrupt(self, timeout: float | None = None):
        turn_id = self._active_turn_id
        if not self._thread_id or not turn_id:
            if self._dirty:
                raise CodexError(
                    "Cannot safely identify the active Codex turn; restart "
                    "the voice line before sending another request")
            return
        rpc_error = None
        if turn_id not in self._terminal_turns:
            try:
                await self._request("turn/interrupt", {
                    "threadId": self._thread_id, "turnId": turn_id
                }, timeout=10)
            except Exception as exc:
                rpc_error = exc
        wait_timeout = (float(timeout) if timeout is not None else
                        float(self._cfg.get("codex_interrupt_timeout", 15)))
        try:
            await self._wait_turn(turn_id, timeout=wait_timeout)
        except Exception as exc:
            detail = rpc_error or exc
            raise CodexError(
                "Codex did not confirm the interrupted turn ended; refusing "
                "to start another turn (" + redact(str(detail))[:160] + ")"
            ) from exc
        self._dirty = False
        if self._active_turn_id == turn_id:
            self._active_turn_id = None
        self._forget_turn(turn_id)

    async def reset_turn(self, timeout: float = 8.0):
        if not self._dirty:
            return
        if not self._active_turn_id:
            raise CodexError(
                "The previous Codex turn has no confirmed terminal state; "
                "restart the voice line before sending another request")
        # interrupt() itself waits for the matching terminal notification.
        await self.interrupt(timeout=timeout)
        self._dirty = False

    async def clear_session(self) -> ControlResult:
        async with self._turn_lock:
            try:
                old_thread = self._thread_id
                await self._start_thread()
                self.session.update(turns=0, out_tokens=0, in_tokens=0,
                                    cost=0.0)
                self._latest_usage = {}
                if old_thread:
                    with contextlib.suppress(Exception):
                        await self._request(
                            "thread/unsubscribe", {"threadId": old_thread},
                            timeout=10)
                    self._retire_thread(old_thread)
                return ControlResult(True)
            except Exception as exc:
                return ControlResult(False, redact(str(exc)))

    def _retire_thread(self, thread_id: str):
        for request_id, message in list(self._incoming_requests.items()):
            params = message.get("params") or {}
            if str(params.get("threadId") or "") == thread_id:
                task = self._approval_tasks.get(request_id)
                if task and not task.done():
                    task.cancel()
        turn_ids = {turn_id for turn_id, owner in self._started_turns.items()
                    if owner == thread_id}
        for turn_id in turn_ids:
            self._forget_turn(turn_id)
        for key in [key for key in self._items if key[0] == thread_id]:
            self._items.pop(key, None)
        while not self._events.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._events.get_nowait()

    async def compact_session(self) -> ControlResult:
        if not self._thread_id:
            return ControlResult(False, "No Codex thread is active")
        async with self._turn_lock:
            try:
                # Old turn-start notices are irrelevant to this operation.
                while True:
                    self._turn_started_events.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                await self._request("thread/compact/start",
                                    {"threadId": self._thread_id}, timeout=30)
                while True:
                    thread_id, turn_id = await asyncio.wait_for(
                        self._turn_started_events.get(), 15)
                    if thread_id == self._thread_id:
                        break
                completed = await self._wait_turn(turn_id, timeout=180)
                status = (completed.get("turn") or {}).get("status")
                if status != "completed":
                    self._forget_turn(turn_id)
                    return ControlResult(False,
                                         f"Compaction ended as {status}")
                self._forget_turn(turn_id)
                return ControlResult(True)
            except Exception as exc:
                return ControlResult(False, redact(str(exc)))

    async def set_profile(self, profile: str) -> ControlResult:
        target = self.deep_model if profile == "deep" else self.fast_model
        if not target:
            return ControlResult(
                False, f"No Codex {profile} model is configured")
        if not self._model_catalog:
            return ControlResult(
                False, "Codex model catalog is unavailable; keeping the "
                       "current model")
        if target not in self._model_catalog:
            return ControlResult(
                False, f"Codex model {target} is not available to this account")
        if self.effort:
            supported = {
                str(value.get("reasoningEffort"))
                for value in (self._model_catalog[target].get(
                    "supportedReasoningEfforts") or [])
                if isinstance(value, dict) and value.get("reasoningEffort")
            }
            if self.effort not in supported:
                return ControlResult(
                    False, f"The selected effort {self.effort} is not "
                           f"available for {target}")
        self.model = target
        return ControlResult(True)

    async def set_effort(self, effort: str) -> ControlResult:
        entry = self._model_catalog.get(self.model)
        if not entry:
            return ControlResult(
                False, "Codex cannot validate effort for the current model")
        supported = {
            str(value.get("reasoningEffort"))
            for value in (entry.get("supportedReasoningEfforts") or [])
            if isinstance(value, dict) and value.get("reasoningEffort")
        }
        if effort not in supported:
            return ControlResult(
                False, f"Effort {effort} is not available for {self.model}")
        self.effort = effort
        return ControlResult(True)

    async def set_permission_mode(self, mode: str):
        mode = self._normalize_mode(mode)
        if mode not in ("ask", "bypassPermissions"):
            raise ValueError("Codex permissions support ask or bypassPermissions")
        self._permission_mode = mode

    async def context_usage(self):
        usage = self._latest_usage or {}
        last = usage.get("last") or {}
        used = int(last.get("totalTokens") or last.get("total_tokens") or 0)
        window = int(usage.get("modelContextWindow") or
                     usage.get("model_context_window") or 0)
        if not window:
            return None
        return {"categories": [
            {"label": "used", "tokens": used},
            {"label": "free space", "tokens": max(0, window - used)},
        ]}

    async def stop(self):
        if not self._proc:
            return
        self._stopping = True
        with contextlib.suppress(Exception):
            await self.interrupt()
        for task in list(self._approval_tasks.values()):
            task.cancel()
        if self._proc.stdin:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()
                wait_closed = getattr(self._proc.stdin, "wait_closed", None)
                if wait_closed:
                    await wait_closed()
        try:
            await asyncio.wait_for(self._proc.wait(), 5)
        except (asyncio.TimeoutError, ProcessLookupError):
            self._terminate_process()
            try:
                await asyncio.wait_for(self._proc.wait(), 3)
            except (asyncio.TimeoutError, ProcessLookupError):
                self._kill_process()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._proc.wait(), 3)
        for task in (self._reader_task, self._stderr_task):
            if task and not task.done():
                task.cancel()
        for task in (self._reader_task, self._stderr_task,
                     *self._approval_tasks.values()):
            if task:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await task
        self._fail_waiters(CodexError("Codex app-server stopped"))
        self._proc = None

    def _terminate_process(self):
        with contextlib.suppress(ProcessLookupError, AttributeError):
            if os.name != "nt" and getattr(self._proc, "pid", None):
                os.killpg(self._proc.pid, signal.SIGTERM)
            elif os.name == "nt" and getattr(self._proc, "pid", None):
                self._proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self._proc.terminate()

    def _kill_process(self):
        with contextlib.suppress(ProcessLookupError, AttributeError):
            if os.name != "nt" and getattr(self._proc, "pid", None):
                os.killpg(self._proc.pid, signal.SIGKILL)
            elif os.name == "nt" and getattr(self._proc, "pid", None):
                # taskkill /T is the standard no-shell tree teardown for the
                # npm .cmd shim and its Node child.
                subprocess.run(
                    ["taskkill", "/PID", str(self._proc.pid), "/T", "/F"],
                    check=False, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                self._proc.kill()


SESSION_FILE = session_file("codex")
