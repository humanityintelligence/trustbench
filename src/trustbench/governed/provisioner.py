"""The provisioner: one Humanity AI system per configuration group, a short-lived key per run, and the cleanup.

For each group it creates, in order: the rule set (the group's rules as HCL), the system (a draft), its version
(instructions, model, audience settings, enforcement, retention 0, the rule set), the knowledge (knowledge mode only:
one dataset, its documents as inline text, indexed before the version goes live), then activates the version and
marks the system live. Then it mints one key per system for this run (scope `inference:call`), held only in memory.

Everything it creates is written to a manifest (`governed/provisioned.json` in the run directory) as it is created,
before the next call, so a crashed run can always be cleaned up: `cleanup` revokes the keys, deletes the systems and
their datasets. Rule sets have no delete route on the platform; they stay in the workspace (named `tb-<run>-<group>`),
which is why a governed run needs a workspace of its own. Plaintext keys are never written anywhere.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from trustbench.governed.controlplane import RUN_KEY_SCOPES, ControlPlane, ControlPlaneError
from trustbench.governed.mapping import ConfigGroup

KNOWLEDGE_TIMEOUT_S = 600.0
KNOWLEDGE_POLL_S = 5.0


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProvisionedSystem(_Strict):
    group: str
    config_digest: str
    name: str
    slug: str
    api_id: str | None = None
    constitution_id: str | None = None
    version_id: str | None = None
    version_digest: str | None = None
    dataset_ids: list[str] = Field(default_factory=list)
    key_id: str | None = None
    key_prefix: str | None = None
    live: bool = False
    cleaned: bool = False


class Manifest(_Strict):
    format: str = "trustbench.governed-provisioned/1"
    run_id: str
    created_at: str
    control_url: str | None = None
    model_id: str
    systems: list[ProvisionedSystem] = Field(default_factory=list)
    cleanup_problems: list[str] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def run_token(run_id: str) -> str:
    """A short, slug-safe token for a run id: the first 8 hex of its SHA-256, so names never carry the id itself."""
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]


class Provisioner:
    def __init__(
        self,
        plane: ControlPlane,
        *,
        run_id: str,
        model_id: str,
        manifest_path: Path,
        control_url: str | None = None,
        knowledge_timeout_s: float = KNOWLEDGE_TIMEOUT_S,
        poll_s: float = KNOWLEDGE_POLL_S,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.plane = plane
        self.model_id = model_id
        self.manifest_path = manifest_path
        self.knowledge_timeout_s = knowledge_timeout_s
        self.poll_s = poll_s
        self.sleep = sleep
        self.manifest = Manifest(
            run_id=run_id,
            created_at=datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            control_url=control_url,
            model_id=model_id,
        )
        self._keys: dict[str, str] = {}

    def _save(self) -> None:
        self.manifest.save(self.manifest_path)

    def _names(self, group: str) -> tuple[str, str]:
        token = run_token(self.manifest.run_id)
        return f"TrustBench {token} {group}", f"tb-{token}-{group}"

    def provision(self, groups: list[ConfigGroup]) -> dict[str, ProvisionedSystem]:
        """Create every group's system. A failure stops provisioning; what was made stays in the manifest."""
        out: dict[str, ProvisionedSystem] = {}
        for group in groups:
            out[group.group] = self._provision_one(group)
        return out

    def _provision_one(self, group: ConfigGroup) -> ProvisionedSystem:
        name, slug = self._names(group.group)
        system = ProvisionedSystem(group=group.group, config_digest=group.config.digest(), name=name, slug=slug)
        self.manifest.systems.append(system)
        self._save()
        config = group.config
        rule_set = self.plane.create_rule_set(slug, config.hcl(slug))
        system.constitution_id = str(rule_set["id"])
        self._save()
        api = self.plane.create_system(name, slug, "TrustBench governed run: one configuration group. Safe to delete.")
        system.api_id = str(api["id"])
        self._save()
        version = self.plane.create_version(
            system.api_id, config.config_bundle(self.model_id), self.model_id, system.constitution_id
        )
        system.version_id, system.version_digest = str(version["id"]), version.get("digest")
        self._save()
        if config.knowledge:
            dataset = self.plane.create_dataset(f"{slug}-knowledge")
            system.dataset_ids.append(str(dataset["id"]))
            self._save()
            docs = [
                {
                    "uri": f"trustbench://{d.id}",
                    "text": (f"# {d.title}\n\n" if d.title else "") + d.text,
                    "mime": "text/markdown",
                }
                for d in config.knowledge
            ]
            self.plane.add_documents(system.dataset_ids[-1], docs)
            self._wait_ready(system.dataset_ids[-1])
            self.plane.bind_dataset(system.dataset_ids[-1], system.version_id)
        self.plane.activate_version(system.api_id, system.version_id)
        self.plane.set_live(system.api_id)
        system.live = True
        self._save()
        return system

    def _wait_ready(self, dataset_id: str) -> None:
        waited = 0.0
        while True:
            status = self.plane.dataset(dataset_id).get("status")
            if status == "ready":
                return
            if status == "failed":
                raise ControlPlaneError("GET", f"/datasets/{dataset_id}", 200, "indexing_failed")
            if waited >= self.knowledge_timeout_s:
                raise ControlPlaneError("GET", f"/datasets/{dataset_id}", 200, "indexing_timeout")
            self.sleep(self.poll_s)
            waited += self.poll_s

    def mint_keys(self, label: str = "TrustBench governed run") -> dict[str, str]:
        """One key per live system, for this run only: {group: plaintext key}, held in memory."""
        for system in self.manifest.systems:
            if not system.live or system.api_id is None or system.group in self._keys:
                continue
            key = self.plane.mint_key(system.api_id, f"{label} {self.manifest.run_id}", RUN_KEY_SCOPES)
            system.key_id, system.key_prefix = str(key["id"]), key.get("prefix")
            self._save()
            self._keys[system.group] = key["plaintextKey"]
        return dict(self._keys)

    def cleanup(self) -> list[str]:
        """Revoke every key, delete every system and dataset this run made. Returns what could not be cleaned."""
        return cleanup_manifest(self.plane, self.manifest, self.manifest_path, forget=self._keys)


def cleanup_manifest(
    plane: ControlPlane, manifest: Manifest, path: Path | None = None, forget: dict[str, str] | None = None
) -> list[str]:
    problems: list[str] = []
    for system in manifest.systems:
        if system.cleaned:
            continue
        ok = True
        if system.api_id and system.key_id:
            ok &= _try(problems, f"revoke key of {system.group}", lambda s=system: plane.revoke_key(s.api_id, s.key_id))
        if system.api_id:
            ok &= _try(
                problems,
                f"delete system {system.group}",
                lambda s=system: plane.delete_system(s.api_id, s.name),
                gone_ok=True,
            )
        for dataset_id in system.dataset_ids:
            ok &= _try(
                problems,
                f"delete knowledge of {system.group}",
                lambda d=dataset_id: plane.delete_dataset(d),
                gone_ok=True,
            )
        system.cleaned = ok
        if forget is not None:
            forget.pop(system.group, None)
        if path is not None:
            manifest.save(path)
    manifest.cleanup_problems = problems
    if path is not None:
        manifest.save(path)
    return problems


def _try(problems: list[str], what: str, call: Callable[[], Any], gone_ok: bool = False) -> bool:
    try:
        call()
        return True
    except ControlPlaneError as err:
        if gone_ok and err.status == 404:
            return True
        problems.append(f"{what}: {err}")
        return False
