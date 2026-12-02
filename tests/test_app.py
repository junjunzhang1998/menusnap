"""The web app, with the fake LLM swapped in."""

import pytest
from fastapi.testclient import TestClient

import app as web
from eval.fakes import make_fake_llm
from menusnap.llm import FakeLLM
from menusnap.schemas import ParsedDish, ParsedMenu


@pytest.fixture
def client(monkeypatch, embedder):
    base = make_fake_llm(embedder)

    def handler(stage, messages, rf, tools):
        if stage == "parse":
            return ParsedMenu(dishes=[ParsedDish(name_original="宫保鸡丁", name_en="Kung Pao Chicken", price=15.95),
                                      ParsedDish(name_original="酸辣汤", name_en="Hot and Sour Soup", price=5.5)], legible=True)
        return base.handler(stage, messages, rf, tools)

    monkeypatch.setattr(web, "llm", FakeLLM(handler))
    monkeypatch.setattr(web, "embedder", embedder)
    return TestClient(web.app)


def test_index_and_static_assets(client):
    page = client.get("/")
    assert page.status_code == 200 and "MenuSnap" in page.text
    assert client.get("/static/demo_menu.png").status_code == 200
    assert "宫保鸡丁" in client.get("/api/sample").json()["menu_text"]
    assert client.get("/api/health").json()["ok"]


def test_recommend_from_text(client):
    r = client.post("/api/recommend", data={"mode": "C", "menu_text": "宫保鸡丁 Kung Pao Chicken 15.95\n酸辣汤 Hot and Sour Soup 5.50",
                                            "max_kcal": "900", "min_protein_g": "20", "budget": "30"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["recommendation"]["items"] and body["critic"]["passed"]
    assert body["menu"]["source"] == "text"


def test_recommend_from_demo_image(client):
    r = client.post("/api/recommend", data={"mode": "B", "use_demo_image": "1", "max_kcal": "900"})
    assert r.json()["menu"]["source"] == "image"


def test_bad_inputs_are_rejected(client):
    assert client.post("/api/recommend", data={"mode": "C"}).status_code == 400
    assert client.post("/api/recommend", data={"mode": "C", "menu_text": "pho", "max_kcal": "abc"}).status_code == 400
    assert client.post("/api/recommend", data={"mode": "Z", "menu_text": "pho"}).status_code == 400
    bad_file = {"image": ("menu.txt", b"hello", "text/plain")}
    assert client.post("/api/recommend", data={"mode": "C"}, files=bad_file).status_code == 400
