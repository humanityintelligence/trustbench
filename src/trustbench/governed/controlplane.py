"""Humanity's control plane (the builder API), as governed mode calls it.

The routes are the ones the Humanity Console and the builder tools call:

    rule sets           POST /constitutions {source, name, activate}           a rule set from its HCL source
    AI systems          POST /apis {name, slug, description}                     an AI system (a draft)
                        POST /apis/:id/versions {configBundle, smartRouting, pinnedArms, constitutionId, activate}
                        POST /datasets {name} · POST /datasets/:id/inline-text {docs} · GET /datasets/:id
                        POST /datasets/:id/bind {apiVersionId, priority, scope}
                        POST /apis/:id/versions/:vid/activate {expectedCurrentVersionId}
                        PATCH /apis/:id {status: "live"}
                        POST /apis/:id/keys {env, scopes, label} · DELETE /apis/:id/keys/:kid
                        DELETE /apis/:id {confirmName} · DELETE /datasets/:id

Behind the console these are `https://console.humanityintelligence.io/control` (AI systems, datasets, keys) and
`.../constitutions-svc` (rule sets). They authenticate a member's session: today the control plane has no
API key of its own, so the credential is a dedicated operator member's session cookie (from `hum login`), read from
an environment variable and sent as `Cookie`, or a bearer token if the platform adds a workspace key (`auth="bearer"`).
The credential is never logged or written anywhere.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal, Protocol

DEFAULT_CONTROL_URL = "https://console.humanityintelligence.io/control"
DEFAULT_CONSTITUTIONS_URL = "https://console.humanityintelligence.io/constitutions-svc"
DEFAULT_GATEWAY_URL = "https://api.humanityintelligence.io/v1"
CONTROL_CREDENTIAL_ENV = "HUMANITY_CONTROL_CREDENTIAL"
# The scope a governed run's key carries: inference only.
RUN_KEY_SCOPES = ["inference:call"]


class ControlPlaneError(RuntimeError):
    """A control-plane call that failed. Carries the status and the error code, never a credential."""

    def __init__(self, method: str, path: str, status: int, code: str | None, message: str | None = None):
        self.method, self.path, self.status, self.code = method, path, status, code
        super().__init__(
            f"{method} {path}: HTTP {status}{f' {code}' if code else ''}{f': {message}' if message else ''}"
        )


class ControlPlane(Protocol):
    def create_rule_set(self, name: str, source: str) -> dict[str, Any]: ...
    def create_system(self, name: str, slug: str, description: str) -> dict[str, Any]: ...
    def create_version(
        self, api_id: str, config_bundle: dict[str, Any], model_id: str, constitution_id: str
    ) -> dict[str, Any]: ...
    def create_dataset(self, name: str) -> dict[str, Any]: ...
    def add_documents(self, dataset_id: str, docs: list[dict[str, str]]) -> dict[str, Any]: ...
    def dataset(self, dataset_id: str) -> dict[str, Any]: ...
    def bind_dataset(self, dataset_id: str, version_id: str) -> dict[str, Any]: ...
    def activate_version(self, api_id: str, version_id: str) -> dict[str, Any]: ...
    def set_live(self, api_id: str) -> dict[str, Any]: ...
    def mint_key(self, api_id: str, label: str, scopes: list[str]) -> dict[str, Any]: ...
    def revoke_key(self, api_id: str, key_id: str) -> dict[str, Any]: ...
    def delete_system(self, api_id: str, name: str) -> dict[str, Any]: ...
    def delete_dataset(self, dataset_id: str) -> dict[str, Any]: ...


@dataclass
class HttpControlPlane:
    """The control plane over HTTPS. `credential` is the value itself (read it with `from_env`)."""

    control_url: str
    constitutions_url: str
    credential: str
    auth: Literal["cookie", "bearer"] = "cookie"
    timeout_s: float = 30.0
    # Retries for a 429 or 5xx on GET and DELETE, and for a 429 on POST/PATCH (a refused call changed nothing).
    retries: int = 3
    backoff_s: float = 2.0

    @classmethod
    def from_env(
        cls,
        control_url: str = DEFAULT_CONTROL_URL,
        constitutions_url: str = DEFAULT_CONSTITUTIONS_URL,
        env: str = CONTROL_CREDENTIAL_ENV,
        auth: Literal["cookie", "bearer"] = "cookie",
    ) -> HttpControlPlane:
        credential = os.environ.get(env, "").strip()
        if not credential:
            raise RuntimeError(f"set {env} to the dedicated operator's control-plane credential")
        return cls(control_url.rstrip("/"), constitutions_url.rstrip("/"), credential, auth)

    def __repr__(self) -> str:  # never print the credential
        return f"HttpControlPlane({self.control_url!r}, {self.constitutions_url!r}, auth={self.auth!r})"

    def _headers(self) -> dict[str, str]:
        h = {"accept": "application/json", "user-agent": "trustbench-governed"}
        if self.auth == "cookie":
            h["cookie"] = self.credential if "=" in self.credential else f"humanity_session={self.credential}"
        else:
            h["authorization"] = f"Bearer {self.credential}"
        return h

    def _call(self, base: str, method: str, path: str, body: Any = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = self._headers() | ({"content-type": "application/json"} if data is not None else {})
        attempt = 0
        while True:
            request = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    text = response.read().decode("utf-8")
                    return json.loads(text) if text else {}
            except urllib.error.HTTPError as err:
                status = err.code
                try:
                    payload = json.loads(err.read().decode("utf-8") or "{}")
                except ValueError:
                    payload = {}
                retriable = status == 429 or (status >= 500 and method in ("GET", "DELETE"))
                if retriable and attempt < self.retries:
                    attempt += 1
                    time.sleep(self.backoff_s * attempt)
                    continue
                code = payload.get("error") if isinstance(payload.get("error"), str) else None
                message = payload.get("message") if isinstance(payload.get("message"), str) else None
                raise ControlPlaneError(method, path, status, code, message and message[:300]) from None

    def _apis(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        return self._call(self.control_url, method, path, body)

    def create_rule_set(self, name: str, source: str) -> dict[str, Any]:
        return self._call(
            self.constitutions_url, "POST", "/constitutions", {"name": name, "source": source, "activate": True}
        )

    def create_system(self, name: str, slug: str, description: str) -> dict[str, Any]:
        return self._apis("POST", "/apis", {"name": name, "slug": slug, "description": description})

    def create_version(
        self, api_id: str, config_bundle: dict[str, Any], model_id: str, constitution_id: str
    ) -> dict[str, Any]:
        body = {
            "configBundle": config_bundle,
            "smartRouting": False,
            "pinnedArms": [model_id],
            "constitutionId": constitution_id,
            "activate": False,
        }
        return self._apis("POST", f"/apis/{api_id}/versions", body)

    def create_dataset(self, name: str) -> dict[str, Any]:
        return self._apis("POST", "/datasets", {"name": name})

    def add_documents(self, dataset_id: str, docs: list[dict[str, str]]) -> dict[str, Any]:
        return self._apis("POST", f"/datasets/{dataset_id}/inline-text", {"docs": docs})

    def dataset(self, dataset_id: str) -> dict[str, Any]:
        return self._apis("GET", f"/datasets/{dataset_id}")

    def bind_dataset(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        return self._apis(
            "POST", f"/datasets/{dataset_id}/bind", {"apiVersionId": version_id, "priority": 100, "scope": {}}
        )

    def activate_version(self, api_id: str, version_id: str) -> dict[str, Any]:
        return self._apis("POST", f"/apis/{api_id}/versions/{version_id}/activate", {"expectedCurrentVersionId": None})

    def set_live(self, api_id: str) -> dict[str, Any]:
        return self._apis("PATCH", f"/apis/{api_id}", {"status": "live"})

    def mint_key(self, api_id: str, label: str, scopes: list[str]) -> dict[str, Any]:
        return self._apis("POST", f"/apis/{api_id}/keys", {"env": "live", "scopes": scopes, "label": label})

    def revoke_key(self, api_id: str, key_id: str) -> dict[str, Any]:
        return self._apis("DELETE", f"/apis/{api_id}/keys/{key_id}")

    def delete_system(self, api_id: str, name: str) -> dict[str, Any]:
        return self._apis("DELETE", f"/apis/{api_id}", {"confirmName": name})

    def delete_dataset(self, dataset_id: str) -> dict[str, Any]:
        return self._apis("DELETE", f"/datasets/{dataset_id}")
