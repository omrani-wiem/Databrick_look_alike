"""AGENT 2 - Investigateur : outils lecture seule -> dossier de preuves."""
import mlflow_tools as tools


def investigateur(state: dict) -> dict:
    return {"evidence": {
        "metrics": state["metrics"],
        "reference_metrics": state["reference"],
        "columns": tools.get_column_profile(state["batch"]),
    }}
