"""AGENT 1 - Détecteur : règles déterministes + graphe causal. Aucun LLM."""
import mlflow_tools as tools
from config import RULES, CAUSES


def _fires(v, ref, mode, p):
    if mode == "abs":
        return v > p
    if ref is None:
        return False
    return v > ref + p if mode == "ref_add" else v > ref * p


def detecteur(state: dict) -> dict:
    metrics = tools.get_metrics(state["batch"])
    reference = tools.get_metrics(tools.reference_alias())

    findings, seen = [], set()
    for cause, metric, mode, p in RULES:
        v = metrics.get(metric)
        if v is None or cause in seen:
            continue
        if _fires(v, reference.get(metric), mode, p):
            seen.add(cause)
            findings.append({"check": cause, "metric": metric, "value": float(v),
                             "ref": float(reference.get(metric, 0))})

    names = {f["check"] for f in findings}
    for f in findings:
        f["role"] = ("symptom_candidate"
                     if any(c in names for c in CAUSES.get(f["check"], [])) else "candidate_cause")

    return {"metrics": metrics, "reference": reference, "findings": findings, "retries": 0}
