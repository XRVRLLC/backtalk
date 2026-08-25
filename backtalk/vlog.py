# backtalk: talk to your coding agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session log — terminal print + timestamped append to logs/backtalk.log.

Exists because the hardest voice bug ever hit here (the off-by-one
interrupt desync) had to be diagnosed from source, because the session
only printed to a terminal window nobody saved. Every load-bearing line
([you], replies, interrupts, drain/rebuild events, TTS fallbacks) goes
through log() so the next gremlin comes with receipts.
"""
import datetime
import os
import re
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "backtalk.log"

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\bBasic\s+[A-Za-z0-9+/=]{8,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\."
               r"[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{12,}|npm_[A-Za-z0-9]{12,}|"
               r"AKIA[A-Z0-9]{16})\b"),
    re.compile(r"(?i)\b([A-Z][A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|"
               r"API_KEY|ACCESS_KEY|PRIVATE_KEY|COOKIE))"
               r"(\s*=\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"),
    re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|"
               r"password|passwd|secret|authorization)\b"
               r"(\s*(?:=|:|is)\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"),
    re.compile(r"(?i)(--(?:api[_-]?key|token|password|secret)\s+)"
               r"(\"[^\"]*\"|'[^']*'|[^\s]+)"),
    re.compile(r"([a-z][a-z0-9+.-]*://)[^/@\s:]+:[^/@\s]+@", re.I),
)


def redact(value: str) -> str:
    """Best-effort credential redaction for logs and spoken details."""
    text = str(value)
    text = _SECRET_PATTERNS[0].sub("[REDACTED]", text)
    text = _SECRET_PATTERNS[1].sub("Bearer [REDACTED]", text)
    text = _SECRET_PATTERNS[2].sub("Basic [REDACTED]", text)
    text = _SECRET_PATTERNS[3].sub("[REDACTED]", text)
    text = _SECRET_PATTERNS[4].sub("[REDACTED]", text)
    text = _SECRET_PATTERNS[5].sub(
        lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
    text = _SECRET_PATTERNS[6].sub(
        lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
    text = _SECRET_PATTERNS[7].sub(
        lambda m: f"{m.group(1)}[REDACTED]", text)
    text = _SECRET_PATTERNS[8].sub(r"\1[REDACTED]@", text)
    return text


def log(line: str):
    line = redact(line)
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            LOG_PATH.parent.chmod(0o700)
        except OSError:
            pass
        fd = os.open(LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
    except Exception:
        pass  # a broken log file must never take the voice down
