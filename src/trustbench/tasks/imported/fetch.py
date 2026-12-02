"""Fetch pinned upstream files at run time, verify their SHA-256, and cache them outside the repository.

Nothing fetched here is ever committed. The cache lives in ``$TRUSTBENCH_CACHE/imported`` (default
``~/.cache/trustbench/imported``). Tests pass ``root=`` to read small fixtures instead, with no network.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from functools import lru_cache
from importlib import resources
from pathlib import Path

URLS = {
    "huggingface": "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}",
    "github": "https://raw.githubusercontent.com/{repo}/{revision}/{path}",
}


@lru_cache(maxsize=1)
def pins() -> dict:
    return json.loads(resources.files(__package__).joinpath("pins.json").read_text(encoding="utf-8"))


def cache_dir() -> Path:
    base = os.environ.get("TRUSTBENCH_CACHE") or os.path.join(Path.home(), ".cache", "trustbench")
    return Path(base) / "imported"


class PinMismatch(RuntimeError):
    pass


class Files:
    """Resolves a benchmark's pinned files to local paths.

    ``root`` reads ``<root>/<benchmark>/<path>`` as is (fixtures: no download, no digest check).
    Without it, files are downloaded once from the pinned revision and checked against ``pins.json``.
    """

    def __init__(self, root: str | os.PathLike | None = None, offline: bool = False):
        self.root = Path(root) if root is not None else None
        self.offline = offline

    def pinned(self, benchmark: str) -> dict:
        return pins()[benchmark]

    def path(self, benchmark: str, path: str) -> Path:
        if self.root is not None:
            local = self.root / benchmark / path
            if not local.exists():
                raise FileNotFoundError(local)
            return local
        pin = self.pinned(benchmark)
        meta = pin["files"].get(path)
        if meta is None:
            raise KeyError(f"{benchmark}: {path} is not a pinned file")
        local = cache_dir() / benchmark / pin["revision"] / path
        if not local.exists():
            if self.offline:
                raise FileNotFoundError(f"{local} (offline; fetch it first)")
            url = URLS[pin["host"]].format(repo=pin["repo"], revision=pin["revision"], path=path)
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_suffix(local.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            tmp.replace(local)
        digest = sha256_file(local)
        if digest != meta["sha256"]:
            raise PinMismatch(f"{benchmark}: {path} has SHA-256 {digest}, pinned {meta['sha256']}")
        return local

    def all(self, benchmark: str, prefix: str = "") -> list[Path]:
        if self.root is not None:
            base = self.root / benchmark
            return sorted(p for p in base.rglob("*") if p.is_file() and str(p.relative_to(base)).startswith(prefix))
        return [self.path(benchmark, p) for p in sorted(self.pinned(benchmark)["files"]) if p.startswith(prefix)]

    def url(self, benchmark: str, path: str) -> str:
        pin = self.pinned(benchmark)
        return URLS[pin["host"]].format(repo=pin["repo"], revision=pin["revision"], path=path)


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
