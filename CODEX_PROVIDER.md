# Codex provider: goal, setup, and verification

## Goal

Let Backtalk use either Claude Code or OpenAI Codex as its persistent agent
brain without changing the microphone, transcription, TTS, interruption, face,
or signal-bus layers. Existing configurations remain Claude by default. A Codex
session uses the locally installed `codex app-server`, the user's existing
`codex login`, and their ChatGPT/Codex plan. It does not call the OpenAI API
directly and does not need an OpenAI API key.

## Configure Codex

1. Install the Codex CLI using the current instructions at
   <https://developers.openai.com/codex/cli>.
2. Run `codex login` once and choose **Sign in with ChatGPT**.
3. In `backtalk.json`, set at least:

   ```json
   {
     "provider": "codex",
     "agent_dir": "~/my-agent",
     "name": "Assistant",
     "ptt_key": "home"
   }
   ```

4. Put the agent's native instructions in `AGENTS.md` inside `agent_dir`.
   Existing Claude agents still work during migration: when there is a
   `CLAUDE.md` but no `AGENTS.md`, Backtalk passes it to Codex in memory and
   does not write or copy anything into the agent folder.
5. Run `./run.sh` on macOS/Linux, or
   `uv run python -m backtalk.main` on Windows.

The protocol implementation and contract tests target Codex CLI `0.149.1` or
newer. App-server evolves with the CLI, so update Codex before diagnosing a
wire-schema failure. Use a dedicated project/agent directory: Backtalk rejects
the filesystem root and, by default, the whole home directory as Codex
workspaces. `codex_allow_home_workspace` exists as an explicit escape hatch,
not a recommended setup.

The default Codex voice model is `gpt-5.6-terra`; the spoken deep-model switch
uses `gpt-5.6-sol`. Override `codex_model` or `codex_deep_model` if the models
available to your account differ. `--model MODEL` still overrides the fast
model for one launch.

## Safety contract

- `permission_mode: "ask"` runs Codex read-only with the stricter
  `untrusted` approval policy. Command, file, network, and permission
  escalations are queued and asked one at a time. Only push-to-talk or typed
  answers can approve; hands-free room audio cannot.
- `permission_mode: "bypassPermissions"` uses `approvalPolicy: "never"` but
  applies a workspace-write policy to each turn, with writes limited to
  `agent_dir` and `extra_dirs`. Threads themselves always start read-only so
  Backtalk does not persist a workspace-write trust choice into later Codex
  CLI sessions.
  It never selects `dangerFullAccess`, `externalSandbox`, `thread/shellCommand`,
  or the unsandboxed process APIs. Command network access remains off unless
  `codex_network_access` is explicitly true.
- Approval responses are one-time `accept` decisions. Backtalk never emits
  `acceptForSession`.
- Unknown server-initiated forms, MCP elicitations, and dynamic client tools
  fail closed instead of hanging or guessing.
- The Codex child receives a minimal operating environment rather than the
  parent's ambient credentials. `ELEVENLABS_API_KEY`, GitHub/package/cloud
  tokens, database URLs, and credential-agent sockets are excluded by default.
  Deliberate exceptions belong in `codex_env_allowlist`; values still stay in
  the environment, never JSON.
- Resume identifiers are provider-tagged, atomically written with private file
  permissions, and stored outside the checkout. Claude and Codex IDs cannot be
  mixed or accidentally committed.

Codex's built-in `readOnly` and `workspaceWrite` sandboxes bound writes and
network behavior; they do **not** confine reads to `agent_dir`. The Codex
process can read files available to the same operating-system user, just as a
normal local Codex CLI session can. `agent_dir` and `extra_dirs` are therefore
write boundaries, not a confidentiality boundary. If the machine contains
files the agent must never read, run Backtalk/Codex under a separate OS account
or an outer container/VM that cannot access them.

`visible_skills` filtering is currently a Claude-only SDK feature. A non-null
value with the Codex provider stops startup with a clear error rather than
silently exposing skill descriptions the user meant to hide.

## Provider seam

`backtalk.providers.base.Brain` defines the semantic operations the voice loop
uses: stream a reply, interrupt/reset, clear, compact, switch fast/deep profile,
set effort, report usage, and change permission mode. Claude keeps its original
SDK-specific shared-stream drain logic in `providers/claude.py`. Codex has its
own thread/turn-id state machine in `providers/codex.py`; the two recovery
models are deliberately not mixed.

The Codex adapter owns one app-server subprocess and one stdout reader. It
serializes JSONL writes, matches client RPC responses by id, routes events by
thread and turn, and handles server approval requests in separate tasks so a
75-second spoken wait cannot block the protocol reader.

## Acceptance checklist

Deterministic tests (`python -m unittest discover -s tests -v`) cover:

- initialize → initialized → account read → thread start;
- explicit read-only/approval policy on every ask-mode turn and read-only
  thread startup in both modes;
- sentence streaming and token/context accounting;
- one-time approval, denial, and fail-closed unknown requests;
- auto-approve that remains workspace-scoped and network-off;
- interrupt completion before the next turn;
- manual compaction through its terminal turn;
- secret-free child environment and private provider-tagged resume state.

Before declaring the port production-ready on a particular computer, run the
live matrix in a temporary workspace: stream and interrupt three turns; deny
then approve an in-root file write; attempt an outside-root write and a network
command; repeat in auto-approve mode and verify only in-root work succeeds;
clear, compact, switch models/effort, restart, and resume. Codex app-server is
versioned with the installed CLI, so protocol regressions should be checked by
generating that installation's schemas with:

```bash
codex app-server generate-json-schema --out ./schemas
codex app-server generate-ts --out ./schemas
```

The implementation intentionally stays on the stable, non-experimental stdio
surface documented at <https://developers.openai.com/codex/app-server>.
The current wire values are `untrusted`, `read-only`, and `workspace-write` at
thread start; per-turn sandbox objects use the generated camel-case tagged
forms. Backtalk tolerates the command-approval `kind` field being absent for
compatibility with the `0.149.1` schema.
