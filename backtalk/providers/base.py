# backtalk: talk to your coding agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provider-neutral contracts for backtalk brains."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Protocol

from backtalk.config import CFG


@dataclass(frozen=True)
class PermissionRequest:
    """A provider-independent action that needs a spoken decision."""

    kind: str
    display_name: str
    description: str = ""
    command: str = ""
    path: str = ""
    paths: tuple[str, ...] = ()
    url: str = ""
    reason: str = ""
    operation: str = ""
    detail: str = ""


@dataclass(frozen=True)
class PermissionDecision:
    """The user's decision. Denial is the safe default."""

    allowed: bool = False
    message: str = ""


@dataclass(frozen=True)
class ControlResult:
    """Result of a voice-console operation."""

    ok: bool = True
    message: str = ""


PermissionGate = Callable[[PermissionRequest], Awaitable[PermissionDecision]]


def trusted_approval_source(source: str) -> bool:
    """Only deliberate input channels may authorize an action."""

    return source in {"ptt", "typed"}


def path_within_roots(path: str, roots) -> bool:
    """Resolve symlinks and test native path containment safely."""

    if not path:
        return False
    try:
        candidate = Path(path).expanduser().resolve(strict=False)
        for root in roots:
            base = Path(root).expanduser().resolve(strict=False)
            if candidate == base or candidate.is_relative_to(base):
                return True
    except (OSError, RuntimeError, TypeError, ValueError):
        return False
    return False


class Brain(Protocol):
    provider: str
    provider_label: str
    model: str
    session: dict

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def ask_stream(self, utterance: str) -> AsyncIterator[str]: ...
    async def interrupt(self) -> None: ...
    async def reset_turn(self, timeout: float = 8.0) -> None: ...
    async def clear_session(self) -> ControlResult: ...
    async def compact_session(self) -> ControlResult: ...
    async def set_profile(self, profile: str) -> ControlResult: ...
    async def set_effort(self, effort: str) -> ControlResult: ...
    async def set_permission_mode(self, mode: str) -> None: ...
    async def context_usage(self): ...


def _state_dir() -> Path:
    override = os.environ.get("BACKTALK_STATE_DIR")
    if override:
        root = Path(os.path.expanduser(override))
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        root = Path(os.environ["LOCALAPPDATA"]) / "backtalk"
    elif sys_platform() == "darwin":
        root = Path.home() / "Library" / "Application Support" / "backtalk"
    else:
        root = Path(os.environ.get("XDG_STATE_HOME",
                                   Path.home() / ".local" / "state")) \
            / "backtalk"
    return root


def sys_platform() -> str:
    # Kept behind a function so platform-path tests need no module reload.
    import sys
    return sys.platform


def session_file(provider: str, signals_dir: str | None = None) -> str:
    """Return a provider-specific resume file.

    Every provider gets a tagged file, preventing an opaque Claude session id
    from ever being handed to Codex (or vice versa). Claude can still read its
    legacy checkout-local file once for migration.
    """

    # ``signals_dir`` is retained as a test hook. Runtime state otherwise
    # lives outside the checkout, where it cannot be committed by accident.
    root = Path(signals_dir) if signals_dir else _state_dir()
    safe = re.sub(r"[^a-z0-9_-]+", "_", provider.lower()).strip("_")
    return str(root / f"session-{safe or 'other'}.json")


def legacy_session_file() -> str:
    """The pre-provider Claude resume path, read once for migration."""

    return os.path.join(CFG["signals_dir"], ".backtalk_session")


def read_session_id(provider: str) -> str | None:
    paths = [session_file(provider)]
    if provider == "claude":
        paths.append(legacy_session_file())
    for path in paths:
        try:
            source = Path(path)
            if source.stat().st_size > 16 * 1024:
                continue
            raw = source.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not raw:
            continue
        # New files are tagged JSON. The legacy Claude file was a plain id.
        if raw.startswith("{"):
            try:
                import json
                data = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if data.get("version") == 1 and data.get("provider") == provider:
                value = str(data.get("id") or "").strip()
                if _valid_session_id(value):
                    return value
        elif (provider == "claude" and path == legacy_session_file()
              and _valid_session_id(raw)):
            return raw
    return None


def _valid_session_id(value: str) -> bool:
    return (0 < len(value) <= 512
            and all(ch.isalnum() or ch in "-_.:" for ch in value))


def write_session_id(provider: str, session_id: str) -> None:
    """Atomically persist a private, provider-tagged resume id."""

    import json

    session_id = str(session_id)
    if not _valid_session_id(session_id):
        raise ValueError("invalid provider session id")
    target = Path(session_file(provider))
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        target.parent.chmod(0o700)
    except OSError:
        pass
    payload = json.dumps({"version": 1, "provider": provider,
                          "id": session_id}, separators=(",", ":"))
    fd, tmp_name = tempfile.mkstemp(prefix=".session-", suffix=".tmp",
                                    dir=target.parent)
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        try:
            target.chmod(0o600)
        except OSError:
            pass
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
