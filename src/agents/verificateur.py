"""AGENT 4 - Vérificateur : chaque preuve citée existe et est exacte. Déterministe."""
from schemas import Verification

close = lambda a, t: a is not None and abs(a - t) <= 1e-2 * max(1.0, abs(t))


def verificateur(state: dict) -> dict:
    d, m, rm = state["diagnosis"], state["metrics"], state["reference"]
    errors = []

    if not d["evidence"]:
        errors.append("Aucune preuve citée")
    for e in d["evidence"]:
        if e["metric"] not in m:
            errors.append(f"Métrique inconnue : {e['metric']}")
        elif not close(e["value"], m[e["metric"]]):
            errors.append(f"Valeur fausse pour {e['metric']} : cité {e['value']}, réel {m[e['metric']]}")
        elif e["metric"] in rm and not close(e["reference"], rm[e["metric"]]):
            errors.append(f"Référence fausse pour {e['metric']} : réelle {rm[e['metric']]}")
        # métrique absente de la référence : référence libre (comme ton ancien vérificateur corrigé)

    names = {f["check"] for f in state["findings"]}
    causes = {f["check"] for f in state["findings"] if f["role"] == "candidate_cause"}
    if d["root_cause"] != "unknown" and d["root_cause"] not in causes:
        errors.append(f"Cause racine {d['root_cause']} absente des alertes candidate_cause {sorted(causes)}")
    for s in d["symptoms"]:
        if s not in names:
            errors.append(f"Symptôme sans alerte correspondante : {s}")

    return {"verification": Verification(ok=not errors, errors=errors).model_dump()}
