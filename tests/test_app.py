"""The web app, with the fake LLM swapped in. The public API always runs the production pipeline (mode C)."""

import pytest
from fastapi.testclient import TestClient

import app as web
from eval.fakes import make_fake_llm
from menusnap.llm import FakeLLM
from menusnap.schemas import ParsedDish, ParsedMenu

TEXT_MENU = "宫保鸡丁 Kung Pao Chicken 15.95\n酸辣汤 Hot and Sour Soup 5.50"
GOALS = {"max_kcal": "900", "min_protein_g": "20", "budget": "30"}


@pytest.fixture
def stages(monkeypatch, embedder):
    """Install a fake LLM and return the list of pipeline stages it was asked to run."""
    base = make_fake_llm(embedder)
    seen = []

    def handler(stage, messages, rf, tools):
        seen.append(stage)
        if stage == "parse":
            return ParsedMenu(dishes=[ParsedDish(name_original="宫保鸡丁", name_en="Kung Pao Chicken", price=15.95),
                                      ParsedDish(name_original="酸辣汤", name_en="Hot and Sour Soup", price=5.5)], legible=True)
        return base.handler(stage, messages, rf, tools)

    monkeypatch.setattr(web, "llm", FakeLLM(handler))
    monkeypatch.setattr(web, "embedder", embedder)
    return seen


@pytest.fixture
def client(stages):
    return TestClient(web.app)


def assert_production_pipeline(body: dict, stages: list[str]) -> None:
    """Mode C ran: optimizer output, critic with verify_order, all deterministic checks passed."""
    assert body["status"] == "ok"
    assert body["mode"] == "C"
    assert "optimizer" in body
    assert body["critic"]["enabled"] and body["critic"]["passed"]
    assert body["critic"]["rounds"] and body["critic"]["rounds"][0]["tool"]["called_by_model"]
    assert "critic_tool" in stages and "critic_verdict" in stages


def test_index_and_static_assets(client):
    page = client.get("/")
    assert page.status_code == 200 and "MenuSnap" in page.text
    assert "How this recommendation was generated" in page.text
    assert 'data-mode' not in page.text  # no experimental mode selector for users
    assert client.get("/static/demo_menu.png").status_code == 200
    assert "宫保鸡丁" in client.get("/api/sample").json()["menu_text"]
    assert client.get("/api/health").json()["ok"]


def test_typed_dishes_run_mode_c_without_mode_parameter(client, stages):
    r = client.post("/api/recommend", data={"menu_text": TEXT_MENU, **GOALS})
    assert r.status_code == 200
    body = r.json()
    assert_production_pipeline(body, stages)
    assert body["menu"]["source"] == "text"
    assert body["recommendation"]["items"]


def test_image_runs_mode_c_without_mode_parameter(client, stages):
    r = client.post("/api/recommend", data={"use_demo_image": "1", **GOALS})
    body = r.json()
    assert_production_pipeline(body, stages)
    assert body["menu"]["source"] == "image"


def test_uploaded_photo_runs_mode_c(client, stages):
    files = {"image": ("menu.png", b"\x89PNG fake bytes", "image/png")}
    body = client.post("/api/recommend", data=GOALS, files=files).json()
    assert_production_pipeline(body, stages)


@pytest.mark.parametrize("mode", ["A", "B", "a", "Z"])
def test_submitted_mode_cannot_bypass_mode_c(client, stages, mode):
    r = client.post("/api/recommend", data={"mode": mode, "menu_text": TEXT_MENU, **GOALS})
    assert r.status_code == 200
    assert_production_pipeline(r.json(), stages)


def test_bad_inputs_are_rejected(client):
    assert client.post("/api/recommend", data={}).status_code == 400
    assert client.post("/api/recommend", data={"menu_text": "pho", "max_kcal": "abc"}).status_code == 400
    assert client.post("/api/recommend", data={"menu_text": "pho", "min_protein_g": "-5"}).status_code == 400
    bad_file = {"image": ("menu.txt", b"hello", "text/plain")}
    assert client.post("/api/recommend", data={}, files=bad_file).status_code == 400
    big = {"image": ("menu.png", b"0" * (web.MAX_IMAGE_BYTES + 1), "image/png")}
    assert client.post("/api/recommend", data={}, files=big).status_code == 413
