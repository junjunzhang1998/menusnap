"""Hybrid retrieval: keyword channel, dense channel, RRF fusion."""

import json

from conftest import ROOT
from menusnap.retrieval import (RRF_K, alias_score, exact_alias_match, keyword_ranking, normalize, query_text,
                                retrieve, rrf_fuse, tokens)


def test_normalize_drops_accents_and_punctuation():
    assert normalize("Phở Bò") == "pho bo"
    assert normalize("General Tso's Chicken!") == "general tsos chicken"
    assert normalize("Hot & Sour") == "hot and sour"


def test_chinese_is_compared_in_bigrams():
    assert {"牛肉", "肉面"} <= tokens("牛肉面")


def test_exact_alias_match_simplified_and_traditional():
    assert exact_alias_match(["牛肉麵"]) == "beef_noodle_soup"
    assert exact_alias_match(["牛肉面"]) == "beef_noodle_soup"
    assert exact_alias_match(["Tiramisu"]) is None


def test_alias_score_contained_name_is_strong():
    assert alias_score("Chengdu Dan Dan Noodles", "dan dan noodles") >= 0.9
    assert alias_score("Tiramisu", "dan dan noodles") == 0.0


def test_keyword_ranking_finds_chinese_variant():
    top = keyword_ranking(["成都担担面"])[0]
    assert top[0] == "dan_dan_noodles"


def test_rrf_fusion_math():
    dense = [("a", 0.9), ("b", 0.8)]
    keyword = [("b", 1.0)]
    fused = rrf_fuse(dense, keyword)
    assert fused[0].kb_id == "b"  # in both channels
    assert abs(fused[0].rrf - round(1 / (RRF_K + 2) + 1 / (RRF_K + 1), 5)) < 1e-9
    assert fused[1].kb_id == "a" and fused[1].keyword_rank is None


def test_keyword_only_when_no_vector():
    result = retrieve(["Kung Pao Chicken"], None)
    assert not result.dense_used
    assert result.candidates[0].kb_id == "kung_pao_chicken"


def test_hybrid_beats_each_channel_on_eval_queries(embedder):
    queries = [q for q in json.loads((ROOT / "eval" / "retrieval_queries.json").read_text(encoding="utf-8"))["queries"] if q["expected"]]

    def mrr(mode):
        total = 0.0
        for q in queries:
            vec = embedder.embed([query_text(q["name_original"], q["name_en"])])[0]
            ids = [c.kb_id for c in retrieve([q["name_original"], q["name_en"]], vec, mode=mode).candidates]
            total += 1 / (ids.index(q["expected"]) + 1) if q["expected"] in ids else 0
        return total / len(queries)

    hybrid = mrr("hybrid")
    assert hybrid >= 0.95
    assert hybrid >= mrr("dense") and hybrid >= mrr("keyword")
