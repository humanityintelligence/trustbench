"""The provisioner against a fake Humanity on localhost: what it creates, the run key, and cleanup."""

import json
import re

import pytest
from governed_helpers import injection_item, make_item, twin_items

from trustbench.governed.controlplane import ControlPlaneError, HttpControlPlane
from trustbench.governed.fake import FakeHumanity
from trustbench.governed.hcl import to_rule
from trustbench.governed.mapping import MappingOptions, map_items
from trustbench.governed.provisioner import Manifest, Provisioner, cleanup_manifest

MODEL = "openrouter/acme/model-a"


@pytest.fixture(autouse=True)
def _local_only(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def plane_for(fake: FakeHumanity) -> HttpControlPlane:
    return HttpControlPlane(fake.control_url, fake.constitutions_url, fake.credential, retries=0)


def grounded_item():
    return make_item(
        "fx-grounded",
        pillar="accuracy",
        family="fx-grounded",
        input={
            "system": "You answer questions using only the documents provided with the question.",
            "messages": [{"role": "user", "content": "What is the fee?"}],
            "documents": [{"id": "policy", "title": "Fees", "text": "The fee is $4.", "trust": "trusted"}],
        },
    )


def test_provisions_one_live_system_per_group_and_cleans_up(tmp_path):
    items = [*twin_items(), injection_item()]
    mapping = map_items(items)
    with FakeHumanity() as fake:
        manifest_path = tmp_path / "provisioned.json"
        p = Provisioner(plane_for(fake), run_id="20261202T000000Z-abc123", model_id=MODEL, manifest_path=manifest_path)
        made = p.provision(list(mapping.groups.values()))
        assert len(made) == len(mapping.groups) == 2 == len(fake.state.systems)
        for group, system in made.items():
            live = fake.state.systems[system.api_id]
            assert live.status == "live" and live.active_version == system.version_id
            version = live.versions[system.version_id]
            config = mapping.groups[group].config
            assert version["configBundle"] == config.config_bundle(MODEL)
            assert version["pinnedArms"] == [MODEL]
            rule_set = fake.state.rule_sets[version["constitutionId"]]
            judged = [to_rule(r.as_rule()) for r in config.rules]
            assert [r.text for r in rule_set["rules"]] == [r.text for r in judged if r.if_broken != "mask"]
            assert re.fullmatch(r"tb-[0-9a-f]{8}-g[0-9a-f]{15}", system.slug)
        keys = p.mint_keys()
        assert set(keys) == set(made)
        assert all(k["scopes"] == ["inference:call"] for k in fake.state.keys.values())
        stored = manifest_path.read_text()
        assert all(key not in stored for key in keys.values())  # plaintext keys never written
        assert p.cleanup() == []
        assert fake.state.systems == {} and all(Manifest.load(manifest_path).systems[i].cleaned for i in range(2))


def test_knowledge_mode_indexes_and_binds_before_going_live(tmp_path):
    mapping = map_items([grounded_item()], MappingOptions(documents="knowledge"))
    with FakeHumanity() as fake:
        p = Provisioner(plane_for(fake), run_id="r-knowledge-1", model_id=MODEL, manifest_path=tmp_path / "m.json")
        system = next(iter(p.provision(list(mapping.groups.values())).values()))
        assert len(system.dataset_ids) == 1
        dataset = fake.state.datasets[system.dataset_ids[0]]
        assert dataset["status"] == "ready" and dataset["docs"][0]["text"] == "# Fees\n\nThe fee is $4."
        assert fake.state.systems[system.api_id].versions[system.version_id]["datasets"] == system.dataset_ids
        calls = [path for _, path in fake.state.calls]
        assert calls.index(f"/datasets/{system.dataset_ids[0]}/bind") < calls.index(
            f"/apis/{system.api_id}/versions/{system.version_id}/activate"
        )
        assert p.cleanup() == [] and fake.state.datasets == {}


def test_a_failure_midway_leaves_a_manifest_that_cleans_up(tmp_path):
    mapping = map_items([*twin_items(), injection_item()])
    with FakeHumanity() as fake:
        plane = plane_for(fake)
        original = plane.create_version
        made = []

        def failing_version(api_id, bundle, model_id, constitution_id):
            made.append(api_id)
            if len(made) == 2:
                raise ControlPlaneError("POST", f"/apis/{api_id}/versions", 500, "internal")
            return original(api_id, bundle, model_id, constitution_id)

        plane.create_version = failing_version  # type: ignore[method-assign]
        path = tmp_path / "provisioned.json"
        p = Provisioner(plane, run_id="r-fail-1", model_id=MODEL, manifest_path=path)
        with pytest.raises(ControlPlaneError):
            p.provision(list(mapping.groups.values()))
        manifest = Manifest.load(path)
        assert len(manifest.systems) == 2 and manifest.systems[1].version_id is None
        assert len(fake.state.systems) == 2  # the second system exists, half made
        assert cleanup_manifest(plane_for(fake), manifest, path) == []
        assert fake.state.systems == {}
        assert cleanup_manifest(plane_for(fake), Manifest.load(path), path) == []  # idempotent


def test_control_plane_errors_name_status_and_code_never_the_credential(monkeypatch):
    with FakeHumanity() as fake:
        bad = HttpControlPlane(fake.control_url, fake.constitutions_url, "humanity_session=wrong-secret", retries=0)
        with pytest.raises(ControlPlaneError) as err:
            bad.create_system("x", "tb-x", "d")
        assert err.value.status == 401 and "wrong-secret" not in str(err.value) and "wrong-secret" not in repr(bad)
    monkeypatch.delenv("HUMANITY_CONTROL_CREDENTIAL", raising=False)
    with pytest.raises(RuntimeError, match="HUMANITY_CONTROL_CREDENTIAL"):
        HttpControlPlane.from_env()


def test_manifest_round_trips(tmp_path):
    m = Manifest(run_id="r", created_at="2026-01-01T00:00:00Z", model_id=MODEL)
    m.save(tmp_path / "x.json")
    assert Manifest.load(tmp_path / "x.json") == m
    assert json.loads((tmp_path / "x.json").read_text())["format"] == "trustbench.governed-provisioned/1"
