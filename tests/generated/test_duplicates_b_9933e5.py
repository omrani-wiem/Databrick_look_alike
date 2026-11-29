"""Test généré par l'agent Testeur (ne pas éditer à la main).
Lot d'origine (alias) : b_9933e5 | cause racine : duplicates
Règle : dup_rate > 0.02
"""
import json
from pathlib import Path

from rules import evaluate

FIX = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def test_reference_has_no_alert():
    assert evaluate(_load("reference"), _load("reference")) == []


def test_anomalous_batch_raises_duplicates():
    findings = evaluate(_load("b_9933e5"), _load("reference"))
    causes = {f["check"] for f in findings if f["role"] == "candidate_cause"}
    assert "duplicates" in causes
