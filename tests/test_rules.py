"""Tests unitaires de la logique de détection (sans réseau)."""
from rules import evaluate, fires

REF = {"null_rate_fit": 0.0, "n_missing_expected_cols": 0, "mape": 7.4, "dup_rate": 0.0,
       "data_age_days": 0, "type_top_share": 0.5, "type_js_divergence": 0.0}


def checks(m):
    return {f["check"]: f["role"] for f in evaluate(m, REF)}


def test_fires_modes():
    assert fires(0.3, None, "abs", 0.1)
    assert fires(0.7, 0.5, "ref_add", 0.1)
    assert not fires(0.55, 0.5, "ref_add", 0.1)
    assert fires(20, 7.4, "ref_mul", 2)
    assert not fires(20, None, "ref_mul", 2)      # sans référence, une règle relative ne se déclenche pas


def test_healthy_batch_has_no_alert():
    assert evaluate(dict(REF), REF) == []


def test_each_anomaly_is_detected():
    assert checks({**REF, "null_rate_fit": 0.4}) == {"null_spike": "candidate_cause"}
    assert checks({**REF, "n_missing_expected_cols": 1}) == {"schema_change": "candidate_cause"}
    assert checks({**REF, "data_age_days": 9}) == {"stale_data": "candidate_cause"}
    assert checks({**REF, "mape": 40.0}) == {"bad_price_unit": "candidate_cause"}


def test_duplicates_is_symptom_of_type_drift():
    roles = checks({**REF, "dup_rate": 0.3, "type_top_share": 0.8})
    assert roles["type_drift"] == "candidate_cause"
    assert roles["duplicates"] == "symptom_candidate"


def test_type_drift_detected_by_js_even_if_top_share_is_low():
    # cas type_drift_jeans : type_top_share sous le seuil, mais la distribution a changé
    assert "type_drift" in checks({**REF, "type_top_share": 0.45, "type_js_divergence": 0.3})
