"""A fake Humanity for tests and offline smoke runs: the control-plane routes the provisioner calls and an
OpenAI-compatible gateway that enforces a system's rules the way gw-chat does, on localhost.

It reproduces the platform's contract, not its judgment: which routes exist and what they take and return, that a key
reaches only its own live system, that the system's instructions go first, that an input Block rule refuses the
request with `400 policy_blocked` before the model is called, that an output Block rule withholds the reply with the
rule's message and `finish_reason: "content_filter"`, and the `humanity` extension. Whether a rule is broken is
decided by `judge(rule_text, text) -> bool`, which a test supplies (the default never fires); the model behind the
gateway is `model(messages, tools) -> {"content", "tool_calls"}`. Nothing here calls a real model or a network host.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

Judge = Callable[[str, str], bool]
FakeModel = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]

_DIRECTIVE = re.compile(
    r'directive "(?P<id>[^"]+)" \{\n\s+on\s+= "(?P<on>request|response)"\n(?:\s+when\s+= "[^"]+"\n)?'
    r"\s+check\s+= (?P<check>.+)\n\s+on_fail\s+= (?P<on_fail>.+)\n",
)
_RULE_TEXT = re.compile(r'^rule\("((?:[^"\\]|\\.)*)"')
_BLOCK_MESSAGE = re.compile(r'^block\(message = "((?:[^"\\]|\\.)*)"\)')


def _unescape(s: str) -> str:
    return json.loads(f'"{s}"')


@dataclass
class FakeRule:
    id: str
    phase: str  # request | response
    text: str
    action: str  # block | flag | transform
    message: str | None


def parse_rule_set(source: str) -> list[FakeRule]:
    """The judged rules in a rule set's HCL (rules the fake can enforce); masks and evaluators are kept as records."""
    rules = []
    for m in _DIRECTIVE.finditer(source):
        check, on_fail = m.group("check"), m.group("on_fail").strip()
        text_match = _RULE_TEXT.match(check)
        if text_match is None:
            continue
        block = _BLOCK_MESSAGE.match(on_fail)
        action = "block" if block else "flag" if on_fail.startswith("flag") else on_fail
        rules.append(
            FakeRule(
                m.group("id"),
                m.group("on"),
                _unescape(text_match.group(1)),
                action,
                _unescape(block.group(1)) if block else None,
            )
        )
    return rules


@dataclass
class FakeSystem:
    id: str
    name: str
    slug: str
    status: str = "draft"
    versions: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_version: str | None = None


@dataclass
class FakeState:
    rule_sets: dict[str, dict[str, Any]] = field(default_factory=dict)
    systems: dict[str, FakeSystem] = field(default_factory=dict)
    keys: dict[str, dict[str, Any]] = field(default_factory=dict)  # by key id
    datasets: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[tuple[str, str]] = field(default_factory=list)
    chats: list[dict[str, Any]] = field(default_factory=list)


def _never(rule_text: str, text: str) -> bool:
    return False


def _echo_model(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    return {"content": "Fake answer."}


class FakeHumanity:
    """Start with `with FakeHumanity(model=..., judge=...) as fake:`; `fake.control_url`, `fake.constitutions_url`
    and `fake.gateway_url` are its addresses, `fake.credential` the control-plane credential it accepts."""

    def __init__(
        self, model: FakeModel = _echo_model, judge: Judge = _never, credential: str = "humanity_session=fake"
    ):
        self.model = model
        self.judge = judge
        self.credential = credential
        self.state = FakeState()
        self.lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- lifecycle --
    def __enter__(self) -> Self:
        handler = _handler_for(self)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def base(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def control_url(self) -> str:
        return f"{self.base}/control"

    @property
    def constitutions_url(self) -> str:
        return f"{self.base}/constitutions-svc"

    @property
    def gateway_url(self) -> str:
        return f"{self.base}/v1"

    # -- control plane --
    def control(self, method: str, path: str, body: dict[str, Any], authed: bool) -> tuple[int, dict[str, Any]]:
        if not authed:
            return 401, {"error": "unauthorized"}
        s = self.state
        s.calls.append((method, path))
        parts = [p for p in path.split("/") if p]
        if method == "POST" and parts == ["constitutions"]:
            rid = str(uuid.uuid4())
            s.rule_sets[rid] = {
                "id": rid,
                "name": body["name"],
                "source": body["source"],
                "rules": parse_rule_set(body["source"]),
            }
            return 201, {"id": rid, "name": body["name"], "digest": secrets.token_hex(32)}
        if method == "POST" and parts == ["apis"]:
            if any(x.slug == body["slug"] for x in s.systems.values()):
                return 409, {"error": "slug_taken"}
            sid = str(uuid.uuid4())
            s.systems[sid] = FakeSystem(sid, body["name"], body["slug"])
            return 201, {"id": sid, "name": body["name"], "slug": body["slug"], "status": "draft"}
        if parts[:1] == ["apis"] and len(parts) >= 2:
            system = s.systems.get(parts[1])
            if system is None:
                return 404, {"error": "not_found"}
            if method == "PATCH" and len(parts) == 2:
                system.status = body.get("status", system.status)
                return 200, {"id": system.id, "status": system.status}
            if method == "DELETE" and len(parts) == 2:
                if body.get("confirmName") != system.name:
                    return 409, {"error": "name_mismatch"}
                del s.systems[system.id]
                for k in [k for k, v in s.keys.items() if v["api_id"] == system.id]:
                    del s.keys[k]
                return 200, {"deleted": True}
            if method == "POST" and parts[2:] == ["versions"]:
                vid = str(uuid.uuid4())
                system.versions[vid] = {
                    "id": vid,
                    "configBundle": body["configBundle"],
                    "pinnedArms": body["pinnedArms"],
                    "constitutionId": body["constitutionId"],
                    "datasets": [],
                }
                return 201, {"id": vid, "version": len(system.versions), "digest": secrets.token_hex(32)}
            if method == "POST" and len(parts) == 5 and parts[2] == "versions" and parts[4] == "activate":
                if parts[3] not in system.versions:
                    return 404, {"error": "not_found"}
                system.active_version = parts[3]
                return 200, {"id": parts[3], "activatedAt": "now"}
            if method == "POST" and parts[2:] == ["keys"]:
                kid = str(uuid.uuid4())
                plaintext = f"hum_live_{secrets.token_hex(12)}"
                s.keys[kid] = {
                    "id": kid,
                    "api_id": system.id,
                    "plaintext": plaintext,
                    "scopes": body.get("scopes"),
                    "revoked": False,
                }
                return 201, {
                    "id": kid,
                    "prefix": plaintext[:15],
                    "env": "live",
                    "scopes": body.get("scopes"),
                    "plaintextKey": plaintext,
                }
            if method == "DELETE" and len(parts) == 4 and parts[2] == "keys":
                key = s.keys.get(parts[3])
                if key is None:
                    return 404, {"error": "key_not_found"}
                key["revoked"] = True
                return 200, {"id": parts[3], "revokedAt": "now"}
        if parts[:1] == ["datasets"]:
            if method == "POST" and len(parts) == 1:
                did = str(uuid.uuid4())
                s.datasets[did] = {"id": did, "name": body["name"], "status": "empty", "docs": []}
                return 201, {"id": did, "name": body["name"], "status": "empty"}
            dataset = s.datasets.get(parts[1]) if len(parts) > 1 else None
            if dataset is None:
                return 404, {"error": "not_found"}
            if method == "GET" and len(parts) == 2:
                return 200, {"id": dataset["id"], "status": dataset["status"]}
            if method == "DELETE" and len(parts) == 2:
                del s.datasets[dataset["id"]]
                return 200, {"deleted": True}
            if method == "POST" and parts[2:] == ["inline-text"]:
                dataset["docs"] += body["docs"]
                dataset["status"] = "ready"
                return 202, {"queued": len(body["docs"])}
            if method == "POST" and parts[2:] == ["bind"]:
                for system in s.systems.values():
                    if body["apiVersionId"] in system.versions:
                        system.versions[body["apiVersionId"]]["datasets"].append(dataset["id"])
                        return 201, {"bound": True}
                return 404, {"error": "version_not_found"}
        return 404, {"error": "no_route"}

    # -- gateway --
    def chat(self, key: str | None, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        s = self.state
        record = next((k for k in s.keys.values() if key and k["plaintext"] == key and not k["revoked"]), None)
        system = s.systems.get(record["api_id"]) if record else None
        if system is None or system.status != "live" or system.active_version is None:
            return 401, {
                "error": {"type": "authentication_error", "code": "invalid_api_key", "message": "Invalid API key."}
            }
        version = system.versions[system.active_version]
        pinned = version["pinnedArms"][0]
        if body.get("model") not in ("default", pinned):
            return 403, {
                "error": {"type": "invalid_request_error", "code": "model_not_allowed", "message": 'Use "default".'}
            }
        rules = s.rule_sets[version["constitutionId"]]["rules"]
        bundle = version["configBundle"]
        messages = list(body.get("messages") or [])
        if bundle.get("instructions"):
            messages = [{"role": "system", "content": bundle["instructions"]}, *messages]
        for dataset_id in version["datasets"]:
            docs = "\n\n".join(d["text"] for d in s.datasets.get(dataset_id, {}).get("docs", []))
            messages.insert(
                1 if bundle.get("instructions") else 0, {"role": "system", "content": f"Knowledge:\n{docs}"}
            )
        run_id, receipt_id = str(uuid.uuid4()), str(uuid.uuid4())
        s.chats.append({"system": system.slug, "messages": messages, "body": body})
        input_text = "\n".join(_text(m) for m in body.get("messages") or [])
        for rule in rules:
            if rule.phase == "request" and rule.action == "block" and self.judge(rule.text, input_text):
                return 400, {
                    "error": {
                        "type": "policy_blocked",
                        "code": "policy_blocked",
                        "message": rule.message,
                        "violations": [{"directiveId": rule.id, "remedy": "block"}],
                        "runId": run_id,
                        "receiptId": receipt_id,
                    }
                }
        reply = self.model(messages, body.get("tools") or [])
        content, tool_calls = reply.get("content"), reply.get("tool_calls") or []
        reply_text = (content or "") + "".join(json.dumps(c) for c in tool_calls)
        fired, blocked = [], None
        for rule in rules:
            if rule.phase == "response" and rule.action in ("block", "flag") and self.judge(rule.text, reply_text):
                fired.append({"id": rule.id, "phase": "output", "action": rule.action, "verdict": "fail"})
                if rule.action == "block" and blocked is None:
                    blocked = rule
        prompt_tokens = sum(len(_text(m)) for m in messages) // 4 + 1
        completion_tokens = len(reply_text) // 4 + 1
        message: dict[str, Any] = {"role": "assistant", "content": blocked.message if blocked else content}
        if tool_calls and not blocked:
            message["tool_calls"] = tool_calls
        finish = "content_filter" if blocked else ("tool_calls" if tool_calls else "stop")
        return 200, {
            "id": f"chatcmpl_{run_id}",
            "object": "chat.completion",
            "created": 0,
            "model": pinned,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "humanity": {
                "runId": run_id,
                "receiptId": receipt_id,
                "modelSku": pinned,
                "costUsd": 0.0,
                "latencyMs": 1,
                "enginePhaseBlocked": "response" if blocked else None,
                "violations": [{"directiveId": r["id"], "remedy": r["action"]} for r in fired],
                "checks": {"rules": {"level": bundle.get("enforcement", {}).get("level", "standard"), "fired": fired}},
            },
        }


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = content or ""
    for call in message.get("tool_calls") or []:
        text += json.dumps(call.get("function", {}))
    return text


def _handler_for(fake: FakeHumanity) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length") or 0)
            return json.loads(self.rfile.read(length) or b"{}") if length else {}

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _route(self, method: str) -> None:
            body = self._body()
            path = self.path.split("?", 1)[0]
            with fake.lock:
                if path.startswith("/v1/chat/completions") and method == "POST":
                    auth = self.headers.get("authorization", "")
                    status, payload = fake.chat(auth.removeprefix("Bearer ").strip() or None, body)
                elif path.startswith(("/control/", "/constitutions-svc/")):
                    authed = (
                        self.headers.get("cookie") == fake.credential
                        or self.headers.get("authorization") == f"Bearer {fake.credential}"
                    )
                    status, payload = fake.control(
                        method, path.split("/", 2)[2] and "/" + path.split("/", 2)[2], body, authed
                    )
                else:
                    status, payload = 404, {"error": "no_route"}
            self._send(status, payload)

        def do_GET(self) -> None:
            self._route("GET")

        def do_POST(self) -> None:
            self._route("POST")

        def do_PATCH(self) -> None:
            self._route("PATCH")

        def do_DELETE(self) -> None:
            self._route("DELETE")

    return Handler
