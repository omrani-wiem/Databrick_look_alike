# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Publier les runs aveugles (CALCUL LOURD ICI, une seule fois)
# MAGIC Crée l'expérience `lookalike_blind` : 1 run par alias (métriques + `type_js_divergence` + `column_profile.json`).
# MAGIC Aucun nom de scénario, aucun paramètre. L'agent local ne lit QUE cette expérience.

# COMMAND ----------

import json, numpy as np, pandas as pd, mlflow
from scipy.spatial.distance import jensenshannon

VOL = "/Volumes/workspace/default/lookalike"
EXP_SRC = "/Users/omraniwiem62@gmail.com/lookalike_knn_price"
EXP_BLIND = "/Users/omraniwiem62@gmail.com/lookalike_blind"

alias = json.load(open(f"{VOL}/ground_truth/alias_secret.json"))
inv = {a: n for n, a in alias.items()}

# COMMAND ----------

# Même logique que ton notebook 03 (cellule 14)
all_runs = mlflow.search_runs(experiment_names=[EXP_SRC],
                              filter_string="tags.scenario_run IN ('final','stress')")
all_runs["real"] = all_runs["params.batch"]
b1 = all_runs[all_runs.real.isin(alias.keys())].copy(); b1["batch"] = b1.real.map(alias)
b2 = all_runs[all_runs.real.isin(inv.keys())].copy();   b2["batch"] = b2.real   # déjà un alias
blind = pd.concat([b1, b2])
blind = blind[~blind.run_id.str.startswith(("5069b076", "e54e7f19", "0244ffb3"))]
blind = blind[["run_id", "batch"] + [c for c in blind.columns if c.startswith("metrics.")]]
blind = blind.sort_values("run_id").drop_duplicates("batch", keep="last")
print(len(blind), "lots (attendu : 12)")

# COMMAND ----------

# Distance de Jensen-Shannon entre la distribution des types du lot et celle du lot sain
ref_types = pd.read_parquet(f"{VOL}/incoming/batch_clean.parquet", columns=["type"])["type"]

def type_js(a):
    cur = pd.read_parquet(f"{VOL}/incoming/batch_{a}.parquet", columns=["type"])["type"]
    cats = sorted(set(cur.dropna()) | set(ref_types.dropna()))
    p = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    q = ref_types.value_counts(normalize=True).reindex(cats, fill_value=0).values
    return float(jensenshannon(p, q, base=2) ** 2)      # divergence entre 0 et 1

def profile(a):
    df = pd.read_parquet(f"{VOL}/incoming/batch_{a}.parquet")
    return {"n_rows": len(df), "columns": list(df.columns),
            "null_rate": df.isna().mean().round(3).to_dict()}

# CALIBRATION : regarde les valeurs, puis fixe JS_THRESHOLD dans config.py (en local)
cal = pd.DataFrame({"alias": blind.batch, "js": [type_js(a) for a in blind.batch]})
cal["real (évaluation seulement)"] = cal.alias.map(inv)
display(cal.sort_values("js"))

# COMMAND ----------

mlflow.set_experiment(EXP_BLIND)
client = mlflow.tracking.MlflowClient()
exp_id = mlflow.get_experiment_by_name(EXP_BLIND).experiment_id

# idempotent : on supprime les runs existants de l'expérience aveugle
for r in client.search_runs([exp_id]):
    client.delete_run(r.info.run_id)

for _, row in blind.iterrows():
    a = row["batch"]
    metrics = {c.replace("metrics.", ""): float(row[c]) for c in blind.columns
               if c.startswith("metrics.") and pd.notna(row[c])}
    metrics["type_js_divergence"] = type_js(a)
    with mlflow.start_run(run_name=a):
        if inv[a] == "clean":
            mlflow.set_tag("is_reference", "true")      # le lot de référence est connu de l'agent
        mlflow.log_metrics(metrics)
        mlflow.log_dict(profile(a), "column_profile.json")
print("Expérience aveugle publiée :", EXP_BLIND)

# COMMAND ----------

# Vérité terrain pour l'évaluation LOCALE (eval.py) : à télécharger, ne JAMAIS la mettre dans MLflow
BASE = {"null_spike_10": "null_spike", "stale_3": "stale_data", "bad_price_unit_5": "bad_price_unit",
        "duplicates_5": "duplicates", "type_drift_jeans": "type_drift"}
truth = {a: (None if inv[a] == "clean" else BASE.get(inv[a], inv[a])) for a in blind.batch}
json.dump(truth, open(f"{VOL}/ground_truth/truth_by_alias.json", "w"), indent=2)
print(json.dumps(truth, indent=2))
# -> télécharge /Volumes/.../truth_by_alias.json (Catalog > Volumes > ground_truth) vers ton dossier local
