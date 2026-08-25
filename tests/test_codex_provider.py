import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from backtalk.providers.base import (PermissionDecision, PermissionRequest,
                                     path_within_roots, read_session_id,
                                     session_file, trusted_approval_source,
                                     write_session_id)
from backtalk.providers.codex import (CodexBrain, CodexError,
                                      sanitized_child_env)
from backtalk import vlog
from backtalk.vlog import redact


HERE = Path(__file__).resolve().parent
FAKE_SERVER = HERE / "fake_app_server.py"


class CodexProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "AGENTS.md").write_text("Be concise.", encoding="utf-8")
        self.capture = self.root / "capture.jsonl"
        self.old_capture = os.environ.get("FAKE_CODEX_CAPTURE")
        self.old_state = os.environ.get("BACKTALK_STATE_DIR")
        os.environ["FAKE_CODEX_CAPTURE"] = str(self.capture)
        os.environ["BACKTALK_STATE_DIR"] = str(self.root / "state")

    def tearDown(self):
        if self.old_capture is None:
            os.environ.pop("FAKE_CODEX_CAPTURE", None)
        else:
            os.environ["FAKE_CODEX_CAPTURE"] = self.old_capture
        if self.old_state is None:
            os.environ.pop("BACKTALK_STATE_DIR", None)
        else:
            os.environ["BACKTALK_STATE_DIR"] = self.old_state
        self.temp.cleanup()

    def config(self, server_mode="normal", **overrides):
        cfg = {
            "agent_dir": str(self.root),
            "extra_dirs": [],
            "codex_model": "gpt-test-fast",
            "codex_deep_model": "gpt-test-deep",
            "codex_command": [sys.executable, "-u", str(FAKE_SERVER),
                              server_mode],
            "codex_network_access": False,
            "codex_env_allowlist": ["FAKE_CODEX_CAPTURE"],
            "codex_allow_home_workspace": False,
            "codex_interrupt_timeout": 0.1,
            "codex_legacy_instructions_max_chars": 100_000,
            "permission_mode": "ask",
            "resume_last_session": False,
            "effort": "",
        }
        cfg.update(overrides)
        return cfg

    def captured(self):
        if not self.capture.exists():
            return []
        return [json.loads(line) for line in
                self.capture.read_text(encoding="utf-8").splitlines()]

    async def test_handshake_stream_policy_and_usage(self):
        brain = CodexBrain(config=self.config())
        await brain.start()
        spoken = [sentence async for sentence in
                  brain.ask_stream("hello")]
        self.assertEqual(spoken, ["Hello there.", "This works!"])
        self.assertEqual(brain.session["turns"], 1)
        self.assertEqual(brain.session["in_tokens"], 9)
        self.assertEqual(brain.session["out_tokens"], 5)
        context = await brain.context_usage()
        self.assertEqual(context["categories"][1]["tokens"], 985)
        self.assertEqual([s async for s in brain.ask_stream("no usage")],
                         ["No usage event."])
        self.assertEqual(brain.session["turns"], 2)
        self.assertEqual(brain.session["in_tokens"], 9)
        self.assertEqual(brain.session["out_tokens"], 5)
        await brain.stop()

        messages = self.captured()
        methods = [m.get("method") for m in messages if m.get("method")]
        self.assertEqual(methods[:5], ["initialize", "initialized",
                                      "account/read", "model/list",
                                      "thread/start"])
        start = next(m for m in messages if m.get("method") == "thread/start")
        self.assertEqual(start["params"]["approvalPolicy"], "untrusted")
        self.assertEqual(start["params"]["sandbox"], "read-only")
        self.assertIn("VOICE SESSION", start["params"]["developerInstructions"])
        turn = next(m for m in messages if m.get("method") == "turn/start")
        policy = turn["params"]["sandboxPolicy"]
        self.assertEqual(policy["type"], "readOnly")
        self.assertNotIn("dangerFullAccess", json.dumps(messages))
        self.assertNotIn("externalSandbox", json.dumps(messages))

    async def test_approval_is_one_time_and_auto_mode_declines_escalation(self):
        requests = []

        async def gate(req: PermissionRequest):
            requests.append(req)
            return PermissionDecision(True)

        brain = CodexBrain(config=self.config(), can_use_tool=gate)
        await brain.start()
        spoken = [s async for s in brain.ask_stream("approve command")]
        self.assertEqual(spoken, ["Approved safely."])
        self.assertEqual(requests[0].kind, "shell")

        await brain.set_permission_mode("bypassPermissions")
        spoken = [s async for s in brain.ask_stream("approve command")]
        self.assertEqual(spoken, ["Declined safely."])
        await brain.stop()

        messages = self.captured()
        server_replies = [m for m in messages
                          if str(m.get("id", "")).startswith("approval-")]
        self.assertEqual(server_replies[0]["result"]["decision"], "accept")
        self.assertEqual(server_replies[1]["result"]["decision"], "decline")
        self.assertNotIn("acceptForSession", json.dumps(server_replies))
        turns = [m for m in messages if m.get("method") == "turn/start"]
        self.assertEqual(turns[-1]["params"]["approvalPolicy"], "never")
        self.assertEqual(turns[-1]["params"]["sandboxPolicy"]["type"],
                         "workspaceWrite")
        self.assertFalse(turns[-1]["params"]["sandboxPolicy"]["networkAccess"])

    async def test_auto_mode_keeps_thread_start_read_only(self):
        brain = CodexBrain(config=self.config(
            permission_mode="bypassPermissions"))
        await brain.start()
        self.assertEqual([s async for s in brain.ask_stream("hello")],
                         ["Hello there.", "This works!"])
        await brain.stop()
        messages = self.captured()
        start = next(m for m in messages if m.get("method") == "thread/start")
        turn = next(m for m in messages if m.get("method") == "turn/start")
        self.assertEqual(start["params"]["sandbox"], "read-only")
        self.assertEqual(start["params"]["approvalPolicy"], "never")
        self.assertEqual(turn["params"]["sandboxPolicy"]["type"],
                         "workspaceWrite")

    async def test_start_failures_reap_the_child(self):
        for mode in ("init_error", "unauth", "thread_error"):
            with self.subTest(mode=mode):
                spawned = []

                async def spawn(*args, **kwargs):
                    proc = await asyncio.create_subprocess_exec(*args, **kwargs)
                    spawned.append(proc)
                    return proc

                brain = CodexBrain(config=self.config(mode), spawn=spawn)
                with self.assertRaises(CodexError):
                    await brain.start()
                self.assertIsNone(brain._proc)
                self.assertEqual(len(spawned), 1)
                await asyncio.wait_for(spawned[0].wait(), 1)
                self.assertIsNotNone(spawned[0].returncode)
                if mode == "init_error":
                    brain._cfg["codex_command"] = [
                        sys.executable, "-u", str(FAKE_SERVER), "normal"]
                    await brain.start()
                    await brain.stop()
                    self.assertEqual(len(spawned), 2)

    async def test_cancelled_start_reaps_the_child(self):
        spawned = []

        async def spawn(*args, **kwargs):
            proc = await asyncio.create_subprocess_exec(*args, **kwargs)
            spawned.append(proc)
            return proc

        brain = CodexBrain(config=self.config("hang_init"), spawn=spawn)
        task = asyncio.create_task(brain.start())
        for _ in range(100):
            if spawned:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNone(brain._proc)
        await asyncio.wait_for(spawned[0].wait(), 1)

    async def test_interrupt_waits_then_next_turn_is_clean(self):
        brain = CodexBrain(config=self.config())
        await brain.start()

        async def consume_hold():
            return [s async for s in brain.ask_stream("hold")]

        task = asyncio.create_task(consume_hold())
        for _ in range(100):
            if brain._active_turn_id:
                break
            await asyncio.sleep(0.01)
        self.assertIsNotNone(brain._active_turn_id)
        await brain.interrupt()
        self.assertEqual(await task, [])
        spoken = [s async for s in brain.ask_stream("new question")]
        self.assertEqual(spoken, ["Hello there.", "This works!"])
        await brain.stop()

    async def test_missing_interrupt_terminal_blocks_reuse(self):
        brain = CodexBrain(config=self.config("interrupt_no_terminal"))
        await brain.start()
        task = asyncio.create_task(
            anext(brain.ask_stream("hold"), None))
        for _ in range(100):
            if brain._active_turn_id:
                break
            await asyncio.sleep(0.01)
        with self.assertRaises(CodexError):
            await brain.interrupt(timeout=0.05)
        self.assertTrue(brain._dirty)
        self.assertIsNotNone(brain._active_turn_id)
        with self.assertRaises(CodexError):
            await brain.reset_turn(timeout=0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await brain.stop()

    async def test_definite_turn_rejection_does_not_poison_thread(self):
        brain = CodexBrain(config=self.config("turn_error"))
        await brain.start()
        with self.assertRaises(CodexError):
            _ = [s async for s in brain.ask_stream("hello")]
        self.assertFalse(brain._dirty)
        self.assertIsNone(brain._active_turn_id)
        await brain.reset_turn()
        await brain.stop()

    async def test_resume_fallback_clear_and_immediate_persistence(self):
        cfg = self.config(resume_last_session=True)
        brain = CodexBrain(config=cfg, resume_id="thr-existing")
        await brain.start()
        self.assertTrue(brain.resumed)
        self.assertEqual(read_session_id("codex"), "thr-existing")
        _ = [s async for s in brain.ask_stream("hello")]
        self.assertIsNotNone(await brain.context_usage())
        result = await brain.clear_session()
        self.assertTrue(result.ok, result.message)
        self.assertIsNone(await brain.context_usage())
        self.assertEqual(brain.session["turns"], 0)
        await brain.stop()
        messages = self.captured()
        resume = next(m for m in messages
                      if m.get("method") == "thread/resume")
        self.assertNotIn("serviceName", resume["params"])
        self.assertTrue(any(m.get("method") == "thread/unsubscribe"
                            for m in messages))

        stale = CodexBrain(config=cfg, resume_id="stale")
        await stale.start()
        self.assertFalse(stale.resumed)
        await stale.stop()

    async def test_compaction_waits_for_terminal_turn(self):
        brain = CodexBrain(config=self.config())
        await brain.start()
        result = await brain.compact_session()
        self.assertTrue(result.ok, result.message)
        await brain.stop()

    async def test_model_and_effort_controls_use_advertised_catalog(self):
        brain = CodexBrain(config=self.config())
        await brain.start()
        result = await brain.set_profile("deep")
        self.assertTrue(result.ok, result.message)
        self.assertEqual(brain.model, "gpt-test-deep")
        result = await brain.set_effort("ultra")
        self.assertTrue(result.ok, result.message)
        self.assertEqual(brain.effort, "ultra")
        brain.deep_model = "gpt-not-available"
        result = await brain.set_profile("deep")
        self.assertFalse(result.ok)
        self.assertEqual(brain.model, "gpt-test-deep")
        await brain.stop()

        unsupported = CodexBrain(config=self.config(effort="impossible"))
        await unsupported.start()
        self.assertEqual(unsupported.effort, "")
        self.assertEqual([s async for s in unsupported.ask_stream("hello")],
                         ["Hello there.", "This works!"])
        await unsupported.stop()

    async def test_unknown_server_request_fails_closed(self):
        brain = CodexBrain(config=self.config())
        await brain.start()
        task = asyncio.create_task(
            anext(brain.ask_stream("unknown request"), None))
        await asyncio.sleep(0.1)
        await brain.interrupt()
        await task
        await brain.stop()
        replies = [m for m in self.captured()
                   if str(m.get("id", "")).startswith("unknown-")]
        self.assertEqual(replies[0]["error"]["code"], -32601)

    async def test_mcp_elicitation_gets_schema_correct_decline(self):
        brain = CodexBrain(config=self.config())
        await brain.start()
        spoken = [s async for s in brain.ask_stream("mcp elicitation")]
        self.assertEqual(spoken, ["Declined safely."])
        await brain.stop()
        reply = next(m for m in self.captured()
                     if str(m.get("id", "")).startswith("mcp-"))
        self.assertEqual(reply["result"],
                         {"action": "decline", "content": None,
                          "_meta": None})

    async def test_wrong_scope_and_gate_errors_decline(self):
        calls = []

        async def gate(req):
            calls.append(req)
            if req.reason == "raise":
                raise RuntimeError("gate failed")
            return PermissionDecision(True)

        brain = CodexBrain(config=self.config(), can_use_tool=gate)
        await brain.start()
        for prompt in ("wrong thread approval", "wrong turn approval"):
            spoken = [s async for s in brain.ask_stream(prompt)]
            self.assertEqual(spoken, ["Declined safely."])
        self.assertEqual(calls, [])
        await brain.stop()
        replies = [m for m in self.captured()
                   if str(m.get("id", "")).startswith("approval-")]
        self.assertTrue(all(reply["result"]["decision"] == "decline"
                            for reply in replies))

        async def broken_gate(_req):
            raise RuntimeError("gate failed")

        broken = CodexBrain(config=self.config(), can_use_tool=broken_gate)
        await broken.start()
        self.assertEqual([s async for s in
                          broken.ask_stream("approve command")],
                         ["Declined safely."])
        await broken.stop()

    async def test_file_and_permission_scope_are_fully_represented(self):
        requests = []

        async def gate(req):
            requests.append(req)
            return PermissionDecision(True)

        brain = CodexBrain(config=self.config(), can_use_tool=gate)
        await brain.start()
        self.assertEqual([s async for s in brain.ask_stream("file approval")],
                         ["Approved safely."])
        self.assertEqual(requests[-1].paths,
                         (str(self.root / "first.txt"),
                          str(self.root / "second.txt")))
        self.assertEqual(requests[-1].operation, "update")
        self.assertEqual([s async for s in
                          brain.ask_stream("permissions approval")],
                         ["Approved safely."])
        self.assertIn("network access", requests[-1].description)
        self.assertEqual([s async for s in
                          brain.ask_stream("network approval")],
                         ["Approved safely."])
        self.assertEqual(requests[-1].kind, "network")
        self.assertEqual(requests[-1].url, "https://example.test")
        self.assertEqual([s async for s in
                          brain.ask_stream("broad file approval")],
                         ["Declined safely."])
        await brain.stop()
        permission_replies = [m for m in self.captured()
                              if "permissions" in (m.get("result") or {})]
        granted = permission_replies[-1]["result"]["permissions"]
        self.assertEqual(granted, {"network": {"enabled": True}})
        self.assertNotIn("fileSystem", granted)


class SecurityHelperTests(unittest.TestCase):
    def test_child_environment_removes_secrets_and_honors_allowlist(self):
        source = {"PATH": "/bin", "ELEVENLABS_API_KEY": "voice-secret",
                  "OPENAI_API_KEY": "openai-secret", "SAFE": "yes",
                  "GITHUB_TOKEN": "github-secret", "GH_TOKEN": "gh-secret",
                  "NPM_TOKEN": "npm-secret", "AWS_ACCESS_KEY_ID": "aws",
                  "DATABASE_URL": "postgres://user:pass@db/app",
                  "SSH_AUTH_SOCK": "/tmp/agent.sock",
                  "HTTPS_PROXY": "https://user:pass@proxy"}
        clean = sanitized_child_env(source)
        self.assertEqual(clean, {"PATH": "/bin"})
        allowed = sanitized_child_env(source, ["OPENAI_API_KEY", "SAFE"])
        self.assertEqual(allowed["OPENAI_API_KEY"], "openai-secret")
        self.assertEqual(allowed["SAFE"], "yes")
        self.assertNotIn("ELEVENLABS_API_KEY", allowed)
        for key in ("GITHUB_TOKEN", "GH_TOKEN", "NPM_TOKEN",
                    "AWS_ACCESS_KEY_ID", "DATABASE_URL", "SSH_AUTH_SOCK",
                    "HTTPS_PROXY"):
            self.assertNotIn(key, clean)

    def test_deliberate_sources_and_resolved_containment(self):
        self.assertTrue(trusted_approval_source("ptt"))
        self.assertTrue(trusted_approval_source("typed"))
        for source in ("open", "system", "", "PTT", "other"):
            self.assertFalse(trusted_approval_source(source))
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "base"
            outside = Path(root) / "outside"
            base.mkdir(); outside.mkdir()
            (base / "link").symlink_to(outside, target_is_directory=True)
            self.assertTrue(path_within_roots(str(base / "file"), [base]))
            self.assertFalse(path_within_roots(
                str(base / "link" / "secret"), [base]))
            self.assertFalse(path_within_roots(str(outside), [base]))

    def test_redaction_covers_common_secret_forms(self):
        cases = [
            "GITHUB_TOKEN=github-secret-value",
            "Authorization: Basic dXNlcjpwYXNzd29yZA==",
            "my password is hunter2",
            'tool --password "two words secret"',
            "DATABASE_URL=postgres://user:pass@db/app",
        ]
        for value in cases:
            with self.subTest(value=value):
                cleaned = redact(value)
                self.assertIn("[REDACTED]", cleaned)
                for secret in ("github-secret-value", "dXNlcjpwYXNzd29yZA==",
                               "hunter2", "two words secret", "user:pass"):
                    self.assertNotIn(secret, cleaned)

    def test_existing_log_permissions_are_repaired(self):
        if os.name == "nt":
            self.skipTest("POSIX mode bits are not a Windows privacy check")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "logs" / "backtalk.log"
            path.parent.mkdir()
            path.write_text("old transcript\n", encoding="utf-8")
            path.chmod(0o644)
            old_path = vlog.LOG_PATH
            vlog.LOG_PATH = path
            try:
                vlog.log("permission repair test")
            finally:
                vlog.LOG_PATH = old_path
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_provider_tagged_private_session_state(self):
        with tempfile.TemporaryDirectory() as root:
            old = os.environ.get("BACKTALK_STATE_DIR")
            os.environ["BACKTALK_STATE_DIR"] = root
            try:
                write_session_id("codex", "thr-codex")
                write_session_id("claude", "sess-claude")
                self.assertEqual(read_session_id("codex"), "thr-codex")
                self.assertEqual(read_session_id("claude"), "sess-claude")
                self.assertNotEqual(session_file("codex"),
                                    session_file("claude"))
                if os.name != "nt":
                    mode = stat.S_IMODE(os.stat(session_file("codex")).st_mode)
                    self.assertEqual(mode, 0o600)
            finally:
                if old is None:
                    os.environ.pop("BACKTALK_STATE_DIR", None)
                else:
                    os.environ["BACKTALK_STATE_DIR"] = old

    def test_malformed_and_wrong_provider_session_state_is_ignored(self):
        with tempfile.TemporaryDirectory() as root:
            old = os.environ.get("BACKTALK_STATE_DIR")
            os.environ["BACKTALK_STATE_DIR"] = root
            try:
                target = Path(session_file("codex"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('{"version":1,"provider":"claude",'
                                  '"id":"wrong"}', encoding="utf-8")
                self.assertIsNone(read_session_id("codex"))
                target.write_text("x" * (16 * 1024 + 1), encoding="utf-8")
                self.assertIsNone(read_session_id("codex"))
                with self.assertRaises(ValueError):
                    write_session_id("codex", "bad/id")
            finally:
                if old is None:
                    os.environ.pop("BACKTALK_STATE_DIR", None)
                else:
                    os.environ["BACKTALK_STATE_DIR"] = old

    def test_codex_rejects_broad_workspace_and_symlinked_legacy_rules(self):
        config = {
            "agent_dir": str(Path.home()), "extra_dirs": [],
            "codex_model": "gpt-test", "codex_deep_model": "gpt-test",
            "permission_mode": "ask", "codex_allow_home_workspace": False,
        }
        brain = CodexBrain(config=config)
        with self.assertRaises(CodexError):
            brain._roots()
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "agent"; base.mkdir()
            secret = Path(root) / "secret"; secret.write_text("secret")
            try:
                (base / "CLAUDE.md").symlink_to(secret)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable")
            config["agent_dir"] = str(base)
            bridge = CodexBrain(config=config)
            with self.assertRaises(CodexError):
                bridge._developer_instructions()


if __name__ == "__main__":
    unittest.main()
