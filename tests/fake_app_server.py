"""Deterministic JSONL stand-in for ``codex app-server`` tests."""

import json
import os
import sys
from pathlib import Path


CAPTURE = os.environ.get("FAKE_CODEX_CAPTURE")
MODE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "app-server" \
    else "normal"
thread_no = 0
turn_no = 0
active = {}
pending_server = {}


def emit(message):
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def capture(message):
    if CAPTURE:
        with Path(CAPTURE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message, separators=(",", ":")) + "\n")


def response(request_id, result=None, error=None):
    msg = {"id": request_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result if result is not None else {}
    emit(msg)


def finish_agent(thread_id, turn_id, text, include_usage=True):
    item_id = f"item-{turn_id}"
    emit({"method": "item/started", "params": {
        "threadId": thread_id, "turnId": turn_id,
        "item": {"type": "agentMessage", "id": item_id,
                 "text": "", "phase": "final_answer"}}})
    midpoint = max(1, len(text) // 2)
    for delta in (text[:midpoint], text[midpoint:]):
        emit({"method": "item/agentMessage/delta", "params": {
            "threadId": thread_id, "turnId": turn_id,
            "itemId": item_id, "delta": delta}})
    emit({"method": "item/completed", "params": {
        "threadId": thread_id, "turnId": turn_id,
        "item": {"type": "agentMessage", "id": item_id,
                 "text": text, "phase": "final_answer"}}})
    if include_usage:
        emit({"method": "thread/tokenUsage/updated", "params": {
            "threadId": thread_id, "turnId": turn_id,
            "tokenUsage": {
                "total": {"totalTokens": 30, "inputTokens": 20,
                          "cachedInputTokens": 2, "outputTokens": 10},
                "last": {"totalTokens": 15, "inputTokens": 9,
                         "cachedInputTokens": 1, "outputTokens": 5},
                "modelContextWindow": 1000}}})
    emit({"method": "turn/completed", "params": {
        "threadId": thread_id,
        "turn": {"id": turn_id, "status": "completed",
                 "items": [], "error": None}}})
    active.pop(thread_id, None)


def protocol_error(request_id, message):
    response(request_id, error={"code": -32602, "message": message})


def valid_thread_params(params):
    return (params.get("approvalPolicy") in {"untrusted", "never"}
            and params.get("sandbox") in {"read-only", "workspace-write"})


def valid_turn_params(params):
    policy = params.get("sandboxPolicy") or {}
    inputs = params.get("input") or []
    if (params.get("approvalPolicy") not in {"untrusted", "never"}
            or not inputs or inputs[0].get("text_elements") != []):
        return False
    if policy.get("type") == "readOnly":
        return set(policy) == {"type", "networkAccess"} \
            and policy["networkAccess"] is False
    if policy.get("type") == "workspaceWrite":
        return (set(policy) == {"type", "writableRoots", "networkAccess",
                               "excludeTmpdirEnvVar", "excludeSlashTmp"}
                and isinstance(policy["writableRoots"], list)
                and policy["excludeTmpdirEnvVar"] is True
                and policy["excludeSlashTmp"] is True)
    return False


def request_approval(thread_id, turn_id, prompt, item_id):
    server_id = f"approval-{turn_id}"
    pending_server[server_id] = {"thread": thread_id, "turn": turn_id}
    if prompt == "permissions approval":
        emit({"method": "item/permissions/requestApproval", "id": server_id,
              "params": {"threadId": thread_id, "turnId": turn_id,
                         "itemId": item_id, "environmentId": "local",
                         "startedAtMs": 1, "cwd": ".", "reason": "test",
                         "permissions": {"network": {"enabled": True},
                                         "fileSystem": None}}})
        return
    if prompt in {"file approval", "broad file approval"}:
        emit({"method": "item/fileChange/requestApproval", "id": server_id,
              "params": {"threadId": thread_id, "turnId": turn_id,
                         "itemId": item_id, "startedAtMs": 1,
                         "reason": "test files",
                         **({"grantRoot": "/"}
                            if prompt == "broad file approval" else {})}})
        return
    request_thread = "old-thread" if prompt == "wrong thread approval" \
        else thread_id
    request_turn = "old-turn" if prompt == "wrong turn approval" else turn_id
    emit({"method": "item/commandExecution/requestApproval",
          "id": server_id,
          "params": {"kind": "command", "threadId": request_thread,
                     "turnId": request_turn, "itemId": item_id,
                     "startedAtMs": 1, "environmentId": "local",
                     "command": "touch approved.txt", "cwd": ".",
                     "reason": "test write",
                     "proposedExecpolicyAmendment": {"type": "prefix"},
                     "proposedNetworkPolicyAmendments": []}})


for line in sys.stdin:
    try:
        message = json.loads(line)
    except ValueError:
        continue
    capture(message)
    method = message.get("method")
    request_id = message.get("id")

    # Client responses to server-originated approval requests.
    if method is None and request_id in pending_server:
        info = pending_server.pop(request_id)
        result = message.get("result") or {}
        accepted = (result.get("decision") == "accept"
                    or bool(result.get("permissions")))
        finish_agent(info["thread"], info["turn"],
                     "Approved safely." if accepted else "Declined safely.")
        continue

    if method == "initialize":
        if MODE == "hang_init":
            continue
        if "capabilities" not in (message.get("params") or {}):
            protocol_error(request_id, "missing initialize capabilities")
        elif MODE == "init_error":
            protocol_error(request_id, "initialization rejected")
        else:
            response(request_id, {"userAgent": "fake-codex",
                                  "platformFamily": "unix",
                                  "platformOs": "linux"})
    elif method == "initialized":
        pass
    elif method == "account/read":
        response(request_id, {
            "account": (None if MODE == "unauth" else
                        {"type": "chatgpt", "email": "fake@example.test",
                         "planType": "plus"}),
            "requiresOpenaiAuth": True})
    elif method == "model/list":
        efforts = [{"reasoningEffort": value,
                    "description": f"{value} effort"}
                   for value in ("low", "medium", "high", "xhigh", "max",
                                 "ultra")]
        response(request_id, {"data": [
            {"id": "fast", "model": "gpt-test-fast",
             "displayName": "Test Fast",
             "supportedReasoningEfforts": efforts,
             "defaultReasoningEffort": "medium"},
            {"id": "deep", "model": "gpt-test-deep",
             "displayName": "Test Deep",
             "supportedReasoningEfforts": efforts,
             "defaultReasoningEffort": "high"}],
            "nextCursor": None})
    elif method in ("thread/start", "thread/resume"):
        if not valid_thread_params(message.get("params") or {}):
            protocol_error(request_id, "invalid thread policy schema")
            continue
        if MODE == "thread_error":
            protocol_error(request_id, "thread rejected")
            continue
        if method == "thread/resume" and "serviceName" in message["params"]:
            protocol_error(request_id, "serviceName is not valid on resume")
            continue
        if method == "thread/resume" and message["params"].get("threadId") == "stale":
            response(request_id, error={"code": 404,
                                        "message": "thread not found"})
            continue
        if method == "thread/resume":
            thread_id = message["params"]["threadId"]
        else:
            thread_no += 1
            thread_id = f"thr-{thread_no}"
        response(request_id, {
            "thread": {"id": thread_id, "sessionId": thread_id,
                       "ephemeral": False},
            "model": message["params"].get("model") or "gpt-test",
            "modelProvider": "openai", "cwd": message["params"].get("cwd"),
            "instructionSources": [],
            "approvalPolicy": message["params"].get("approvalPolicy"),
            "approvalsReviewer": "user",
            "sandbox": {"type": message["params"].get("sandbox")},
            "reasoningEffort": None})
    elif method == "turn/start":
        if not valid_turn_params(message.get("params") or {}):
            protocol_error(request_id, "invalid turn policy schema")
            continue
        if MODE == "turn_error":
            protocol_error(request_id, "turn rejected")
            continue
        turn_no += 1
        thread_id = message["params"]["threadId"]
        turn_id = f"turn-{turn_no}"
        active[thread_id] = turn_id
        response(request_id, {"turn": {"id": turn_id,
                                        "status": "inProgress",
                                        "items": [], "error": None}})
        emit({"method": "turn/started", "params": {
            "threadId": thread_id,
            "turn": {"id": turn_id, "status": "inProgress",
                     "items": [], "error": None}}})
        prompt = message["params"]["input"][0]["text"]
        if prompt == "hold":
            continue
        if prompt == "no usage":
            finish_agent(thread_id, turn_id, "No usage event.",
                         include_usage=False)
            continue
        if prompt == "network approval":
            server_id = f"approval-{turn_id}"
            pending_server[server_id] = {"thread": thread_id,
                                         "turn": turn_id}
            emit({"method": "item/commandExecution/requestApproval",
                  "id": server_id,
                  "params": {"kind": "command", "threadId": thread_id,
                             "turnId": turn_id, "itemId": f"net-{turn_id}",
                             "startedAtMs": 1, "environmentId": "local",
                             "networkApprovalContext": {
                                 "host": "example.test", "protocol": "https"},
                             "reason": "test network"}})
            continue
        if prompt in {"approve command", "wrong thread approval",
                      "wrong turn approval", "file approval",
                      "broad file approval", "permissions approval"}:
            item_id = f"cmd-{turn_id}"
            item_type = ("fileChange" if "file approval" in prompt
                         else "commandExecution")
            item = {"type": item_type, "id": item_id,
                    "status": "inProgress"}
            if item_type == "commandExecution":
                item.update(command="touch approved.txt", cwd=".")
            else:
                item["changes"] = [
                    {"path": "first.txt", "kind": {"type": "update",
                                                     "move_path": None},
                     "diff": "@@ test @@"},
                    {"path": "second.txt", "kind": {"type": "update",
                                                      "move_path": None},
                     "diff": "@@ test @@"}]
            emit({"method": "item/started", "params": {
                "threadId": thread_id, "turnId": turn_id,
                "item": item}})
            request_approval(thread_id, turn_id, prompt, item_id)
            continue
        if prompt == "unknown request":
            server_id = f"unknown-{turn_id}"
            pending_server[server_id] = {"thread": thread_id,
                                         "turn": turn_id}
            emit({"method": "mystery/request", "id": server_id,
                  "params": {"threadId": thread_id, "turnId": turn_id}})
            continue
        if prompt == "mcp elicitation":
            server_id = f"mcp-{turn_id}"
            pending_server[server_id] = {"thread": thread_id,
                                         "turn": turn_id}
            emit({"method": "mcpServer/elicitation/request", "id": server_id,
                  "params": {"threadId": thread_id, "turnId": turn_id,
                             "serverName": "fake", "mode": "url",
                             "_meta": None, "message": "Open sign-in",
                             "url": "https://example.test",
                             "elicitationId": "elicit-1"}})
            continue
        finish_agent(thread_id, turn_id, "Hello there. This works!")
    elif method == "turn/interrupt":
        thread_id = message["params"]["threadId"]
        turn_id = message["params"]["turnId"]
        response(request_id, {})
        if MODE == "interrupt_no_terminal":
            continue
        emit({"method": "turn/completed", "params": {
            "threadId": thread_id,
            "turn": {"id": turn_id, "status": "interrupted",
                     "items": [], "error": None}}})
        active.pop(thread_id, None)
    elif method == "thread/compact/start":
        turn_no += 1
        thread_id = message["params"]["threadId"]
        turn_id = f"compact-{turn_no}"
        response(request_id, {})
        emit({"method": "turn/started", "params": {
            "threadId": thread_id,
            "turn": {"id": turn_id, "status": "inProgress",
                     "items": [], "error": None}}})
        emit({"method": "item/started", "params": {
            "threadId": thread_id, "turnId": turn_id,
            "item": {"type": "contextCompaction", "id": turn_id}}})
        emit({"method": "item/completed", "params": {
            "threadId": thread_id, "turnId": turn_id,
            "item": {"type": "contextCompaction", "id": turn_id}}})
        emit({"method": "turn/completed", "params": {
            "threadId": thread_id,
            "turn": {"id": turn_id, "status": "completed",
                     "items": [], "error": None}}})
    elif method == "thread/unsubscribe":
        response(request_id, {})
    else:
        if request_id is not None:
            response(request_id, error={"code": -32601,
                                        "message": "unsupported fake method"})
