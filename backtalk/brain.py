# backtalk: talk to your coding agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compatibility imports for older callers of :mod:`backtalk.brain`.

New code should use ``backtalk.providers.create_brain``. ``WarmBrain`` still
means the original Claude implementation so existing scripts do not change
behavior when Backtalk gains another provider.
"""

from backtalk.providers import create_brain
from backtalk.providers.base import legacy_session_file
from backtalk.providers.claude import ClaudeBrain


class WarmBrain(ClaudeBrain):
    """Legacy Claude class preserving the old SDK callback signature."""

    def __init__(self, model: str | None = None, can_use_tool=None,
                 resume_id: str | None = None):
        self._legacy_can_use_tool = can_use_tool
        super().__init__(model=model, can_use_tool=can_use_tool,
                         resume_id=resume_id)

    async def _permission_gate(self, tool, tool_input, ctx):
        if self._legacy_can_use_tool:
            return await self._legacy_can_use_tool(tool, tool_input, ctx)
        return await super()._permission_gate(tool, tool_input, ctx)


SESSION_FILE = legacy_session_file()

__all__ = ["ClaudeBrain", "WarmBrain", "SESSION_FILE", "create_brain"]
