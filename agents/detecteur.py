"""AGENT 1 - Détecteur : règles déterministes + graphe causal. Aucun LLM."""
import mlflow_tools as tools
from rules import evaluate


def detecteur(state: dict) -> dict:
    metrics = tools.get_metrics(state["batch"])
    reference = tools.get_metrics(tools.reference_alias())
    return {"metrics": metrics, "reference": reference,
            "findings": evaluate(metrics, reference), "retries": 0}