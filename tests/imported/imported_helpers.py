"""Which optional extras are installed, and skipping the tests that need one that isn't."""

import importlib.util

import pytest

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_INSPECT_EVALS = importlib.util.find_spec("inspect_evals") is not None
HAS_AGENTDOJO_EXTRA = importlib.util.find_spec("email_validator") is not None
HAS_IFEVAL_CHECKERS = importlib.util.find_spec("instruction_following_eval") is not None

# Benchmarks whose upstream files are Parquet, and those whose data come from inspect_evals.
PARQUET = {"truthfulqa", "gandalf"}
INSPECT_EVALS = {"agentdojo", "tau2"}


def needs_extras(name: str) -> None:
    """Skip a test of benchmark ``name`` when the extra its loader needs isn't installed."""
    if name in PARQUET and not HAS_PYARROW:
        pytest.skip("needs pyarrow (pip install 'trustbench[benchmarks]')")
    if name in INSPECT_EVALS and not HAS_INSPECT_EVALS:
        pytest.skip("needs inspect_evals (pip install 'trustbench[benchmarks]')")
    if name == "agentdojo" and not HAS_AGENTDOJO_EXTRA:
        pytest.skip("needs the agentdojo extra (pip install 'trustbench[agentdojo]')")
