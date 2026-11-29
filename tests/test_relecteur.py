"""Tests de la partie déterministe du Relecteur (sans LLM ni git)."""
from agents.relecteur import parse_config, analyse_regles, garde_fous

OLD = 'JS = 0.1\nMAX_RETRIES = 2\nRULES = [("duplicates", "dup_rate", "abs", 0.02), ("type_drift", "type_js_divergence", "abs", JS)]\n'


def cfg(src):
    return parse_config(src)


def test_parse_config_resolves_names_and_ignores_unsafe_calls():
    c = cfg(OLD + 'X = __import__("os").getcwd()\n')
    assert c["RULES"][1][3] == 0.1 and "X" not in c


def test_threshold_loosened_gives_needs_changes():
    st = {"old_cfg": cfg(OLD), "new_cfg": cfg(OLD.replace("0.02", "0.05"))}
    st.update(analyse_regles(st))
    st.update({"impact": {"lots": [], "reference_false_positive": [], "available": True}, "changed_files": ["config.py"]})
    assert garde_fous(st)["det_verdict"] == "needs_changes"


def test_regression_on_known_batch_blocks_even_if_llm_approves():
    st = {"old_cfg": cfg(OLD), "new_cfg": cfg(OLD), "rule_changes": [], "const_changes": [],
          "impact": {"lots": [{"alias": "b_x", "expected": "duplicates", "detected": [], "ok": False}],
                     "reference_false_positive": [], "available": True},
          "changed_files": ["config.py"],
          "llm_review": {"verdict": "approve", "summary": "", "risks": [], "suggestions": []}}
    out = garde_fous(st)
    assert out["verdict"] == "block" and out["det_verdict"] == "block"
