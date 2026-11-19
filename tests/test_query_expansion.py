"""Tests for the trilingual query expansion (deterministic order, substring matching)."""

import json

from src.rag.query_expansion import TrilingualQueryExpander


def _expander(tmp_path):
    civil = {"عمل": ["عمل", "work", "وظيفة"], "عقد": ["عقد", "contract", "contrat"]}
    criminal = {"سكر": ["سكر", "تسمم", "كحول", "مخدرات", "ثمالة"],
                "سرقة": ["سرقة", "اختلاس", "استيلاء", "نهب"]}
    (tmp_path / "legal_synonyms.json").write_text(json.dumps(civil, ensure_ascii=False), "utf-8")
    (tmp_path / "legal_synonyms_criminal.json").write_text(json.dumps(criminal, ensure_ascii=False),
                                                           "utf-8")
    return TrilingualQueryExpander(synonyms_file=str(tmp_path / "legal_synonyms.json"))


def test_expansion_is_deterministic(tmp_path):
    ex = _expander(tmp_path)
    q = "شخص في حالة سكر ارتكب سرقة"
    assert len({ex.expand_query(q, 5) for _ in range(5)}) == 1


def test_expansion_follows_lexicon_order_and_keeps_head_terms(tmp_path):
    ex = _expander(tmp_path)
    added = ex.expand_query("شخص في حالة سكر ارتكب سرقة", 5).split()[6:]
    # sets in file order (criminal sets after the civil ones), head terms included
    assert added == ["سكر", "تسمم", "كحول", "مخدرات", "ثمالة", "سرقة", "اختلاس", "استيلاء",
                     "نهب"]


def test_expansion_matches_inside_words(tmp_path):
    ex = _expander(tmp_path)
    # يعمل (he works) contains عمل, so the set of عمل is triggered
    assert "وظيفة" in ex.expand_query("كان يعمل في شركة", 5)


def test_expansion_caps_added_terms(tmp_path):
    ex = _expander(tmp_path)
    q = "سكر سرقة يعمل عقد"
    assert len(ex.expand_query(q, 2).split()) - len(q.split()) <= 4
