"""Configuration. Adaptée à ton projet (notebooks 02/03 du dépôt)."""
import os
from dotenv import load_dotenv

load_dotenv(override=True)

# MLflow : le notebook databricks/04_publish_blind_runs.py crée cette expérience "aveugle"
# (un run par alias, métriques + profil de colonnes, AUCUN nom de scénario).
EXPERIMENT_BLIND = os.getenv("MLFLOW_EXPERIMENT_BLIND", "/Users/omraniwiem62@gmail.com/lookalike_blind")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")   # repli : openai/gpt-oss-20b
MAX_RETRIES = 2
JS_THRESHOLD = 0.10   # à calibrer avec la cellule de calibration du notebook 04

# (cause, métrique, mode, paramètre)   -- mêmes règles que ton détecteur
#   abs     : v > param
#   ref_add : v > ref + param
#   ref_mul : v > ref * param
RULES = [
    ("null_spike",     "null_rate_fit",           "ref_add", 0.05),
    ("schema_change",  "n_missing_expected_cols", "abs",     0),
    ("stale_data",     "data_age_days",           "abs",     2),
    ("duplicates",     "dup_rate",                "abs",     0.02),
    ("type_drift",     "type_top_share",          "ref_add", 0.08),
    ("type_drift",     "type_js_divergence",      "abs",     JS_THRESHOLD),  # corrige type_drift_jeans
    ("bad_price_unit", "mape",                    "ref_mul", 2),
]

# Graphe causal : symptôme -> causes possibles
CAUSES = {"duplicates": ["type_drift"]}

ROOT_CAUSES = ["null_spike", "schema_change", "stale_data", "duplicates",
               "type_drift", "bad_price_unit", "unknown"]

# Action de remédiation autorisée par cause
CAUSE_TO_ACTION = {
    "schema_change": "rename_column", "duplicates": "deduplicate",
    "bad_price_unit": "flag_and_rescale_prices", "stale_data": "reingest_data",
    "type_drift": "rebalance_sample", "null_spike": "impute_nulls", "unknown": "no_action",
}
