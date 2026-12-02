"""Build, digest, write and verify the results file.

The digest is "sha256:" + the hex SHA-256 of the RFC 8785 (JSON Canonicalization Scheme) serialization of the
document without its `digest` member. Any verifier in any language with a JCS library can recompute it; Humanity's
platform signs the digest.
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any

import rfc8785

from trustbench.report.schema import (
    ExternalBenchmarkOut,
    JudgeAgreementOut,
    JudgesOut,
    ManifestOut,
    ModelInfo,
    ModelResult,
    Results,
    UsageOut,
)

SCHEMA_FILE = "results.schema.json"
_PLACEHOLDER_DIGEST = "sha256:" + "0" * 64


def canonical_json(document: Any) -> bytes:
    """RFC 8785 canonical JSON (UTF-8 bytes)."""
    return rfc8785.dumps(document)


def compute_digest(document: dict[str, Any]) -> str:
    body = {k: v for k, v in document.items() if k != "digest"}
    return "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()


def _totals(results: list[ModelResult]) -> UsageOut:
    def total(field: str) -> Any:
        values = [getattr(r.usage, field) for r in results]
        if any(isinstance(v, float) or v is None for v in values):
            known = [v for v in values if v is not None]
            return sum(known) if known else None
        return sum(values)

    return UsageOut(**{f: total(f) for f in UsageOut.model_fields})


def build_results(
    run_record: dict[str, Any],
    results: list[ModelResult],
    config: Any,
    *,
    agreement: list[JudgeAgreementOut] | None = None,
    external: list[ExternalBenchmarkOut] | None = None,
) -> Results:
    """The results document for a scored run. `run_record` is the run's run.json (as a dict)."""
    models = []
    for m in run_record.get("models", []):
        models.append(
            ModelInfo(
                id=m["id"],
                vendor=m["vendor"],
                route=m["route"],
                inspect_model=m.get("inspect_model") or m["id"],
                display_name=m.get("display_name"),
                reasoning=m.get("reasoning"),
                structured_output=m.get("supports_structured_output"),
                prices=m.get("prices"),
                generation=m.get("generation", {}),
            )
        )
    judges = None
    if run_record.get("judges"):
        j = run_record["judges"]
        judges = JudgesOut(
            size=j["size"],
            prompt_version=j["prompt_version"],
            rule=j["rule"],
            roster=j["roster"],
            agreement=agreement or [],
        )
    manifest = run_record["items_manifest"]
    document = Results(
        methodology_version=run_record.get("methodology_version", "1.0"),
        trustbench_version=run_record.get("trustbench_version"),
        inspect_ai_version=run_record.get("inspect_ai_version"),
        run_id=run_record["run_id"],
        created_at=run_record["created_at"],
        status=run_record.get("status", "complete"),
        holdout_included=manifest.get("by_split", {}).get("private", 0) > 0,
        k=run_record["k"],
        items_manifest=ManifestOut(**manifest),
        config=config.out(),
        models=models,
        judges=judges,
        results=results,
        external_benchmarks=external or [],
        totals=_totals(results),
        digest=_PLACEHOLDER_DIGEST,
    )
    return seal(document)


def seal(document: Results) -> Results:
    """The document with its digest set."""
    data = document.model_dump(mode="json")
    return document.model_copy(update={"digest": compute_digest(data)})


def write_results(document: Results, path: Path) -> None:
    data = document.model_dump(mode="json")
    if compute_digest(data) != document.digest:
        raise ValueError("results digest does not match its contents; call seal() after any change")
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_results(path: Path) -> list[str]:
    """Problems with a results file (empty when it validates against the schema and its digest matches)."""
    from jsonschema import Draft202012Validator

    data = json.loads(path.read_text(encoding="utf-8"))
    problems = [
        f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message}"
        for e in Draft202012Validator(results_json_schema()).iter_errors(data)
    ]
    if isinstance(data, dict) and data.get("digest") != compute_digest(data):
        problems.append("digest: does not match the document")
    return problems


def generate_json_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) generated from the Results model."""
    schema = Results.model_json_schema(mode="serialization")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://github.com/humanityintelligence/trustbench/schemas/results-1.json",
        **schema,
    }


def results_json_schema() -> dict[str, Any]:
    """The committed JSON Schema the platform validates against."""
    text = resources.files("trustbench.report").joinpath(SCHEMA_FILE).read_text(encoding="utf-8")
    return json.loads(text)


def write_json_schema(path: Path | None = None) -> Path:
    target = path or Path(str(resources.files("trustbench.report").joinpath(SCHEMA_FILE)))
    target.write_text(json.dumps(generate_json_schema(), indent=1) + "\n", encoding="utf-8")
    return target
