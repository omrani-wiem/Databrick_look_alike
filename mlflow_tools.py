"""Outils LECTURE SEULE sur l'expérience MLflow aveugle (alias + métriques + profil de colonnes)."""
import json
import mlflow
from mlflow.tracking import MlflowClient

from config import EXPERIMENT_BLIND

mlflow.set_tracking_uri("databricks")   # DATABRICKS_HOST / DATABRICKS_TOKEN depuis .env
_client = MlflowClient()
_cache = {}


def _runs():
    if "runs" not in _cache:
        exp = _client.get_experiment_by_name(EXPERIMENT_BLIND)
        if exp is None:
            raise ValueError(f"Expérience introuvable : {EXPERIMENT_BLIND} (lance databricks/04_publish_blind_runs.py)")
        _cache["runs"] = _client.search_runs([exp.experiment_id], max_results=500)
    return _cache["runs"]


def _find(alias: str):
    for r in _runs():
        if r.data.tags.get("mlflow.runName") == alias:
            return r
    raise ValueError(f"Aucun run pour l'alias {alias}")


def list_aliases() -> list:
    return sorted(r.data.tags["mlflow.runName"] for r in _runs())


def reference_alias() -> str:
    for r in _runs():
        if r.data.tags.get("is_reference") == "true":
            return r.data.tags["mlflow.runName"]
    raise ValueError("Aucun run de référence (tag is_reference=true)")


def get_metrics(alias: str) -> dict:
    return {k: float(v) for k, v in _find(alias).data.metrics.items()}


def get_column_profile(alias: str) -> dict:
    """{'n_rows', 'columns', 'null_rate'} loggé par le notebook 04."""
    try:
        p = _client.download_artifacts(_find(alias).info.run_id, "column_profile.json")
        return json.load(open(p))
    except Exception:
        return {}
