"""Make the project root importable so `import sim_harness` works under pytest."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def _isolate_harness_cache(tmp_path_factory, monkeypatch):
    """Point the harness cache dir at a per-session temp dir for the whole test run.

    ``build_tool_value_cache`` / ``run_scenario`` read and write the per-tool JSON value files
    under ``default_cache_dir()`` (``$SIM_HARNESS_CACHE_DIR`` or the repo's ``cache/``). Without
    this, tests that build the cache or run a scenario would write into the developer's real
    ``cache/tool_values/``. Redirecting the env var keeps the repo cache clean; tests that need a
    specific dir still override it themselves.
    """
    cache_root = tmp_path_factory.mktemp("harness_cache")
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(cache_root))
