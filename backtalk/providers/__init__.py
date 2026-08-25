# backtalk: talk to your coding agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Brain provider factory."""

from backtalk.config import CFG
from backtalk.providers.base import (Brain, ControlResult,
                                     PermissionDecision,
                                     PermissionRequest, read_session_id,
                                     session_file, write_session_id)


def canonical_provider(value: str | None = None) -> str:
    provider = str(value or CFG.get("provider") or "claude").strip().lower()
    aliases = {"openai": "codex", "chatgpt": "codex"}
    return aliases.get(provider, provider)


def create_brain(*, provider: str | None = None, model: str | None = None,
                 can_use_tool=None, resume_id: str | None = None) -> Brain:
    provider = canonical_provider(provider)
    if provider == "claude":
        from backtalk.providers.claude import ClaudeBrain
        return ClaudeBrain(model=model, can_use_tool=can_use_tool,
                           resume_id=resume_id)
    if provider == "codex":
        if CFG.get("visible_skills") is not None:
            raise ValueError(
                "visible_skills filtering is not supported by the Codex "
                "provider yet; set it to null so Backtalk cannot silently "
                "expose skills you meant to hide")
        mode = str(CFG.get("permission_mode") or "ask")
        if mode not in ("ask", "default", "bypassPermissions"):
            raise ValueError(
                f"permission_mode {mode!r} is Claude-specific; the Codex "
                "provider supports ask or bypassPermissions")
        from backtalk.providers.codex import CodexBrain
        return CodexBrain(model=model, can_use_tool=can_use_tool,
                          resume_id=resume_id)
    raise ValueError(
        f"unknown brain provider {provider!r}; choose 'claude' or 'codex'")


__all__ = ["Brain", "ControlResult", "PermissionDecision",
           "PermissionRequest", "canonical_provider", "create_brain",
           "read_session_id", "session_file", "write_session_id"]
