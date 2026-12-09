"""Shared test helpers. Every test runs offline: FakeLLM, cached vectors, committed snapshots."""

import os
os.environ.setdefault("MENUSNAP_WARMUP", "0")  # no background researcher call from app startup in tests
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.fakes import cached_embedder, make_fake_llm  # noqa: E402
from menusnap.schemas import Dish  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail loudly if anything tries to reach USDA or an LLM."""
    import usda  # p1/usda.py

    def blocked(*a, **k):
        raise AssertionError("network call in an offline test")

    monkeypatch.setattr(usda.requests, "request", blocked)
    monkeypatch.delenv("USDA_API_KEY", raising=False)
    import litellm
    monkeypatch.setattr(litellm, "completion", blocked)
    monkeypatch.setattr(litellm, "embedding", blocked)


@pytest.fixture(autouse=True)
def clear_research_cache():
    """The researcher caches recipes per dish name for the process; tests start empty and warm
    (8 s researcher timeout; the cold-start test marks the process cold itself)."""
    from menusnap.agents import researcher
    researcher.clear_cache()
    researcher.reset_first_call(True)
    yield
    researcher.clear_cache()
    researcher.reset_first_call(True)


@pytest.fixture(scope="session")
def embedder():
    return cached_embedder()


@pytest.fixture
def fake_llm(embedder):
    return make_fake_llm(embedder)


def dishes_from(rows: list[tuple]) -> list[Dish]:
    """[(name, price), ...] or [(name_original, name_en, price), ...] -> dishes d1, d2, ..."""
    out = []
    for i, row in enumerate(rows):
        if len(row) == 2:
            name, price = row
            out.append(Dish(id=f"d{i + 1}", name_original=name, name_en=name, price=price))
        else:
            orig, en, price = row
            out.append(Dish(id=f"d{i + 1}", name_original=orig, name_en=en, price=price))
    return out


def load_scenarios() -> list[dict]:
    return json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
