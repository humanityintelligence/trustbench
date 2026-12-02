"""What a run may download at run time besides model calls, and a record of what it did download.

Some benchmark code fetches data while it runs: IFEval's checkers tokenize with nltk, and inspect_evals' IFEval task
calls `nltk.download` for two tokenizer packages. During a run, `nltk.download` is replaced by a guard that allows
only the packages the selected benchmarks need, checks each against a pinned SHA-256 and size, and records every
request, allowed or refused, in the run record. A refused request returns False, as nltk.download does on failure,
so the caller carries on without it.

With nltk 3.10.4, IFEval needs only `punkt_tab`: its `punkt/english.pickle` load is redirected to the pickle-free
tokenizer, which reads `punkt_tab`, and so does `word_tokenize`. The old `punkt` package is not needed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# nltk data packages a benchmark may fetch, pinned by the SHA-256 and size in nltk_data's index.
NLTK_PINS: dict[str, dict[str, Any]] = {
    "punkt_tab": {
        "subdir": "tokenizers",
        "url": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip",
        "sha256": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
        "size": 4319076,
        # The README names the English model's training data (Penn Treebank, Wall Street Journal, from the LDC)
        # and states no license.
        "license": "none stated",
    },
}


class PinMismatch(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def guard_nltk_downloads(
    allowed: list[str] | set[str],
    ledger: list[dict[str, Any]],
    pins: dict[str, dict[str, Any]] | None = None,
) -> Iterator[None]:
    """Within the block, `nltk.download` fetches only `allowed` packages, each checked against its pin; every
    request is appended to `ledger`. Does nothing when nltk is not installed."""
    try:
        import nltk
        import nltk.downloader
    except ImportError:
        yield
        return
    pins = NLTK_PINS if pins is None else pins
    allowed = set(allowed)
    real = nltk.download
    real_module_level = getattr(nltk.downloader, "download", None)

    def guarded(info_or_id: Any = None, download_dir: str | None = None, *args: Any, **kwargs: Any) -> bool:
        package = info_or_id if isinstance(info_or_id, str) else getattr(info_or_id, "id", repr(info_or_id))
        if package not in allowed or package not in pins:
            ledger.append({"package": package, "fetched": False, "reason": "not needed by the selected benchmarks"})
            return False
        kwargs.setdefault("quiet", True)
        ok = bool(real(package, download_dir, *args, **kwargs))
        pin = pins[package]
        entry: dict[str, Any] = {
            "package": package,
            "fetched": ok,
            "url": pin.get("url"),
            "license": pin.get("license"),
        }
        root = Path(download_dir) if download_dir else None
        archive = root / pin["subdir"] / f"{package}.zip" if root is not None else None
        if ok and archive is not None and archive.exists():
            sha, size = _sha256(archive), archive.stat().st_size
            entry.update(sha256=sha, size=size)
            if sha != pin["sha256"] or size != pin["size"]:
                ledger.append(entry | {"reason": "checksum does not match the pin"})
                raise PinMismatch(f"nltk package {package}: sha256 {sha} does not match the pinned {pin['sha256']}")
        elif ok:
            entry["reason"] = "already present; archive not found to verify"
        ledger.append(entry)
        return ok

    nltk.download = guarded
    if real_module_level is not None:
        nltk.downloader.download = guarded
    try:
        yield
    finally:
        nltk.download = real
        if real_module_level is not None:
            nltk.downloader.download = real_module_level
