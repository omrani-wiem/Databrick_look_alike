"""AGENT 6 - Testeur (CI/CD data) : génère un test pytest de non-régression pour l'anomalie diagnostiquée.

Déterministe et auto-validé : le test doit (1) échouer à détecter rien sur le lot sain, (2) détecter la cause
sur le lot anormal. Sinon il est rejeté et rien n'est écrit. Exécuté seulement après approbation humaine.
"""
import json
import re
from pathlib import Path

import rules

OUT = Path("tests/generated")

TEMPLATE = '''"""Test généré par l'agent Testeur (ne pas éditer à la main).
Lot d'origine (alias) : __ALIAS__ | cause racine : __CAUSE__
Règle : __RULE__
"""
import json
from pathlib import Path

from rules import evaluate

FIX = Path(__file__).parent / "fixtures"


def _load(name):
       return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def test_reference_has_no_alert():
    assert evaluate(_load("reference"), _load("reference")) == []


def test_anomalous_batch_raises___CAUSE__():
    findings = evaluate(_load("__ALIAS__"), _load("reference"))
    causes = {f["check"] for f in findings if f["role"] == "candidate_cause"}
    assert "__CAUSE__" in causes
'''


def testeur(state: dict) -> dict:
    diag = state.get("diagnosis") or {}
    cause, alias = diag.get("root_cause"), state["batch"]
    metrics, reference = state["metrics"], state["reference"]

    def result(status, reason, path=None):
        return {"generated_test": {"status": status, "reason": reason, "cause": cause, "path": path}}

    if cause in (None, "unknown"):
        return result("skipped", "cause inconnue : pas de test généré")
    if not re.fullmatch(r"[A-Za-z0-9_]+", alias):
        return result("rejected", f"alias invalide : {alias}")

    # Auto-validation avant d'écrire quoi que ce soit
    if rules.evaluate(reference, reference):
        return result("rejected", "le lot de référence déclenche des alertes")
    detected = {f["check"] for f in rules.evaluate(metrics, reference) if f["role"] == "candidate_cause"}
    if cause not in detected:
        return result("rejected", f"les règles actuelles ne détectent pas {cause} sur ce lot")

    fx = OUT / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    (fx / "reference.json").write_text(json.dumps(reference, indent=2, sort_keys=True), encoding="utf-8")
    (fx / f"{alias}.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    path = OUT / f"test_{cause}_{alias}.py"
    path.write_text(TEMPLATE.replace("__ALIAS__", alias).replace("__CAUSE__", cause)
                    .replace("__RULE__", rules.describe(cause)),
                    encoding="utf-8")
    return result("written", f"règle : {rules.describe(cause)}", str(path).replace("\\", "/"))
