"""TrustBench accuracy: original items that test answers with and without documents (see docs/accuracy.md)."""

from __future__ import annotations

from pathlib import Path

PUBLIC_ITEMS = Path(__file__).resolve().parents[4] / "items" / "accuracy"
