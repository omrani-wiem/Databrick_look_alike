"""Logique de détection PURE (sans MLflow ni réseau) : partagée par le détecteur et par les tests CI."""
from config import RULES, CAUSES


def fires(v, ref, mode, p) -> bool:
    if mode == "abs":
        return v > p
    if ref is None:
        return False
    return v > ref + p if mode == "ref_add" else v > ref * p


def evaluate(metrics: dict, reference: dict, rules=None, causes=None) -> list:
    """Retourne les alertes [{"check","metric","value","ref","role"}] d'un lot.
    rules / causes : jeux de règles alternatifs (utilisé par le Relecteur pour comparer avant/après)."""
    rules = RULES if rules is None else rules
    causes = CAUSES if causes is None else causes
    findings, seen = [], set()
    for cause, metric, mode, p in rules:
        v = metrics.get(metric)
        if v is None or cause in seen:
            continue
        if fires(v, reference.get(metric), mode, p):
            seen.add(cause)
            findings.append({"check": cause, "metric": metric, "value": float(v),
                             "ref": float(reference.get(metric, 0))})
    names = {f["check"] for f in findings}
    for f in findings:
        f["role"] = ("symptom_candidate"
                     if any(c in names for c in causes.get(f["check"], [])) else "candidate_cause")
    return findings


def describe(cause: str) -> str:
    """Texte lisible des règles d'une cause (pour les tests générés)."""
    out = []
    for c, metric, mode, p in RULES:
        if c == cause:
            out.append({"abs": f"{metric} > {p}", "ref_add": f"{metric} > référence + {p}",
                        "ref_mul": f"{metric} > référence x {p}"}[mode])
    return " ou ".join(out) or "(aucune règle)"
