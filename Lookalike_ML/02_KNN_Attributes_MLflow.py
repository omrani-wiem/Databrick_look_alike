# Databricks notebook source
import pandas as pd
import numpy as np

dbutils.widgets.text("batch", "clean")
dbutils.widgets.text("scenario_run", "final")   # final | blind | stress
batch = dbutils.widgets.get("batch")
scenario_run = dbutils.widgets.get("scenario_run")

df = spark.read.parquet(f"/Volumes/workspace/default/lookalike/incoming/batch_{batch}.parquet").toPandas()

print("Batch :", batch, "| Dataset :", df.shape)
display(df.head())

# COMMAND ----------

# Contrôles qualité du lot (brut, avant tout retraitement) — tracés dans le run MLflow d'entraînement
EXPECTED_COLS = ["Price", "Product Description", "Product ID", "Product Name", "Store", "Tags",
                 "Vendor", "Size", "Product Image Link", "enhanced_description", "row_id", "tags_clean",
                 "type", "color", "sleeve", "fit", "pattern", "material", "collar", "model_key", "group"]

dq_params = {"columns": ",".join(df.columns)}
dq_metrics = {
    "n_rows": len(df),
    "n_cols": df.shape[1],
    "dup_rate": float(df.astype(str).duplicated().mean()),  # Size contient des listes -> stringify
    "n_missing_expected_cols": sum(c not in df.columns for c in EXPECTED_COLS),
}

for c in ["type", "color", "fit", "sleeve", "pattern", "material", "collar", "Price", "tags_clean"]:
    if c in df.columns:
        dq_metrics[f"null_rate_{c}"] = float(df[c].isna().mean())

if "type" in df.columns:
    dq_metrics["type_top_share"] = float(df["type"].value_counts(normalize=True).max())

if "ingested_at" in df.columns:
    dq_metrics["data_age_days"] = float((pd.Timestamp.now() - pd.to_datetime(df["ingested_at"]).max()).days)

print("Contrôles qualité du lot :")
for k, v in dq_metrics.items():
    print(f"  {k:<28} {v:.4f}" if isinstance(v, float) else f"  {k:<28} {v}")

# COMMAND ----------

split_df = spark.table("workspace.silver.data_split").toPandas()

train_idx = split_df.loc[split_df["split"] == "train", "row_id"].values
test_idx = split_df.loc[split_df["split"] == "test", "row_id"].values

print("Train :", len(train_idx))
print("Test :", len(test_idx))

# COMMAND ----------

big = df.groupby("Product Description").size().sort_values(ascending=False).head(5)
for desc, n in big.items():
    sub = df[df["Product Description"] == desc]
    print(n, "lignes | prix min/max:", sub["Price"].min(), sub["Price"].max())
    print("   desc:", desc[:100].replace("\n", " "))
    print("   noms:", sub["Product Name"].head(3).tolist())

# COMMAND ----------

TYPE_RULES = [
    ("co-ords",    r"co-?\s?ords?"),
    ("jogsuit",    r"jogsuit"),
    ("t-shirt",    r"t-?\s?shirts?|\btee\b"),
    ("overshirt",  r"overshirt"),
    ("shirt",      r"shirts?"),
    ("polo",       r"\bpolo\b"),
    ("jeans",      r"\bjeans?\b|denim"),
    ("hoodie",     r"hoodie|sweatshirt"),
    ("sweater",    r"sweater"),
    ("jacket",     r"jackets?|bomber|blazer|gill?et|puffer"),
    ("jogger",     r"jogger"),
    ("pyjama",     r"pyjama"),
    ("shorts",     r"\bshorts?\b"),
    ("trousers",   r"pants?|trousers?|chino|cargo|bootcut"),
    ("innerwear",  r"boxers?|trunks?|briefs?"),
    ("footwear",   r"sneakers?|trainers?|espadrilles?|moccasins?|loafers?|sandals?|slides?"),
    ("accessory",  r"sunglasses|bracelet|chain"),
    ("ethnic",     r"kurta|suit"),
]

# Définitions nécessaires pour COLOR_RX (initialement définies dans la cellule de préparation des attributs)
import re

COLORS = ["black","white","navy","blue","grey","gray","green","red","pink","brown","olive","yellow",
          "maroon","beige","cream","orange","mustard","purple","peach","teal","mint","lilac","sand",
          "khaki","charcoal","burgundy","tan","wine","rust","coffee","silver","lavender","ivory"]
COLOR_RX = re.compile(r"\b(" + "|".join(COLORS) + r")\b")

def get_type(name, tags):
    text = f"{name} {tags}".lower()
    for label, rx in TYPE_RULES:
        if re.search(rx, text):
            return label
    return "other"

df["type"] = [get_type(n, t) for n, t in zip(df["Product Name"].astype(str), df["tags_clean"])]
print(df["type"].value_counts().to_dict())
print("\n'other' restants :", (df["type"] == "other").sum())
print(df.loc[df["type"] == "other", "Product Name"].head(30).tolist())

# COMMAND ----------

import re
import shutil
from sklearn.model_selection import GroupShuffleSplit

PROJ = "/Volumes/workspace/default/lookalike"

def model_key(name):
    n = COLOR_RX.sub("", name.lower())
    return re.sub(r"\s+", " ", n).strip()
df["model_key"] = df["Product Name"].astype(str).apply(model_key)

# descriptions "spécifiques" = utilisées par au plus 5 noms de modèle distincts
nk = df.groupby("Product Description")["model_key"].nunique()
specific = set(nk[nk <= 5].index)
print("Descriptions génériques ignorées pour le groupement :", (nk > 5).sum())

# union-find : même model_key OU même description spécifique => même groupe
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    parent[find(a)] = find(b)

for mk, d in zip(df["model_key"], df["Product Description"]):
    find(("m", mk))
    if d in specific:
        union(("m", mk), ("d", d))
df["group"] = pd.factorize(pd.Series([str(find(("m", mk))) for mk in df["model_key"]]))[0]

gs = df.groupby("group").size()
print("Groupes :", len(gs), "| lignes/groupe :", gs.describe().round(1).to_dict())
print("5 plus gros groupes :", gs.sort_values(ascending=False).head(5).tolist())

# split par groupes ; première graine (42, 43, ...) donnant 18-22 % de lignes test
for seed in range(42, 62):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(df, groups=df["group"]))
    if 0.18 <= len(te) / len(df) <= 0.22:
        break
train_idx, test_idx = tr, te
print(f"\nGraine retenue : {seed}")
print("Train :", len(train_idx), "lignes |", df.iloc[train_idx]["group"].nunique(), "groupes")
print("Test  :", len(test_idx), "lignes |", df.iloc[test_idx]["group"].nunique(), "groupes",
      f"({len(test_idx)/len(df):.1%})")

# contrôles de fuite : tous doivent valoir 0
print("Groupes communs        :", len(set(df.iloc[train_idx]["group"]) & set(df.iloc[test_idx]["group"])))
print("model_key communs      :", len(set(df.iloc[train_idx]["model_key"]) & set(df.iloc[test_idx]["model_key"])))
print("Descr. spécif. communes:", len((set(df.iloc[train_idx]["Product Description"]) &
                                       set(df.iloc[test_idx]["Product Description"])) & specific))

print("\nPrix train :", df.iloc[train_idx]["Price"].describe().round(0).to_dict())
print("Prix test  :", df.iloc[test_idx]["Price"].describe().round(0).to_dict())
print("\nTypes train/test (%) :")
print(pd.concat([df.iloc[train_idx]["type"].value_counts(normalize=True).round(3).rename("train"),
                 df.iloc[test_idx]["type"].value_counts(normalize=True).round(3).rename("test")], axis=1))

np.savez("/tmp/split.npz", train_idx=train_idx, test_idx=test_idx)
shutil.copyfile("/tmp/split.npz", f"{PROJ}/split.npz")
df.attrs = {}
df.to_parquet("/tmp/df_attrs.parquet")
shutil.copyfile("/tmp/df_attrs.parquet", f"{PROJ}/df_attrs.parquet")
print(f"Sauvegardé dans {PROJ}")

# COMMAND ----------

# DBTITLE 1,Entraînement KNN (embeddings CLIP) + MLflow
import mlflow
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error
from mlflow.models import infer_signature

# KNN par attributs : similarité Jaccard sur les tags épurés du LOT (tags_clean)
class JaccardKNNRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_neighbors=5, sep="|"):
        self.n_neighbors = n_neighbors
        self.sep = sep

    @staticmethod
    def _tags(X):
        # accepte un DataFrame (contrat MLflow) ou une simple itération de chaînes
        if isinstance(X, pd.DataFrame):
            X = X["tags_clean"] if "tags_clean" in X.columns else X.iloc[:, 0]
        return [str(x) for x in X]

    def _sets(self, X):
        return [set(t for t in x.split(self.sep) if t) for x in X]

    def fit(self, X, y):
        X, y = self._tags(X), np.asarray(y, dtype=float)
        self.tag_sets_ = self._sets(X)
        self.y_ = y
        vocab = sorted(set().union(*self.tag_sets_)) if self.tag_sets_ else []
        self.vocab_ = {t: i for i, t in enumerate(vocab)}
        rows, cols = [], []
        for r, ts in enumerate(self.tag_sets_):
            for t in ts:
                rows.append(r); cols.append(self.vocab_[t])
        self.M_ = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                     shape=(len(self.tag_sets_), len(vocab)))
        return self

    def predict(self, X):
        sets = self._sets(self._tags(X))
        rows, cols = [], []
        for r, ts in enumerate(sets):
            for t in ts:
                if t in self.vocab_:
                    rows.append(r); cols.append(self.vocab_[t])
        Q = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), len(self.vocab_)))
        inter = (Q @ self.M_.T).toarray()
        sz_q = np.asarray(Q.sum(axis=1)).ravel()
        sz_m = np.asarray(self.M_.sum(axis=1)).ravel()
        denom = sz_q[:, None] + sz_m[None, :] - inter
        J = np.where(denom > 0, inter / np.maximum(denom, 1e-9), 0.0)
        k = min(self.n_neighbors, len(self.y_))
        top = np.argpartition(-J, k - 1, axis=1)[:, :k]
        preds = np.empty(len(sets))
        for i in range(len(sets)):
            idx = top[i]
            w = np.where(J[i, idx] < 1.0, 1.0 / np.maximum(1.0 - J[i, idx], 1e-9) ** 2, 1e12)
            preds[i] = self.y_.mean() if w.sum() <= 0 else (w * self.y_[idx]).sum() / w.sum()
        return preds

# Features = tags_clean du lot, cible = Price
K = 5
X_tags = df["tags_clean"].astype(str).to_numpy()
y = df["Price"].to_numpy()

knn = JaccardKNNRegressor(n_neighbors=K).fit(X_tags[tr], y[tr])
y_pred = knn.predict(X_tags[te])
ytr, yte = y[tr], y[te]

mae = mean_absolute_error(yte, y_pred)
mape = np.mean(np.abs((yte - y_pred) / yte)) * 100
precision_20 = np.mean(np.abs(yte - y_pred) <= 0.20 * np.abs(yte)) * 100
print(f"KNN Jaccard k={K} (poids 1/(1-J)²) : MAE = {mae:.1f} | MAPE = {mape:.2f}% | Précision ±20% = {precision_20:.1f}%")

# Refit final sur toutes les lignes (train + test) pour l'artefact à déployer
knn_final = JaccardKNNRegressor(n_neighbors=K).fit(X_tags, y)

# Suivi MLflow
mlflow.set_experiment("/Users/omraniwiem62@gmail.com/lookalike_knn_price")
mlflow.end_run()  # ferme tout run orphelin resté actif dans la session
with mlflow.start_run(run_name=f"knn_jaccard_k{K}_{batch}"):
    mlflow.set_tag("scenario_run", dbutils.widgets.get("scenario_run"))
    mlflow.log_params({
        "n_neighbors": K,
        "weights": "1/(1-J)^2",
        "features": "tags_clean_jaccard",
        "n_train": len(tr),
        "n_test": len(te),
        "n_final_fit": len(y),
        "batch": batch,
        "split": "groupes model_key/description, graine 42",
        **dq_params,
    })
    mlflow.log_metrics({"mae": float(mae), "mape": float(mape), "precision_20": float(precision_20), **dq_metrics})
    signature = infer_signature(pd.DataFrame({"tags_clean": X_tags[te][:100]}), knn.predict(X_tags[te][:100]))
    model_info = mlflow.sklearn.log_model(
        knn_final,
        name="knn_price",
        signature=signature,
        input_example=pd.DataFrame({"tags_clean": X_tags[:3]}),
    )
    print("Run MLflow :", mlflow.active_run().info.run_id)
    print("Modèle loggé :", model_info.model_uri)

# COMMAND ----------

# Définition de y_true à partir de yte (les vrais prix de la portion de test)
try:
    y_true = yte
    print("y_true a été défini avec succès à partir de yte !")
except NameError:
    # Au cas où 'yte' n'est pas chargé non plus, on le reconstruit depuis les prix (df['Price']) et les indices de test 'te'
    if 'df' in globals() and 'te' in globals():
        y_true = df["Price"].values[te]
        print("y_true a été recréé à partir de df['Price'] et te !")
    else:
        print("Erreur : assurez-vous d'avoir bien exécuté les cellules précédentes chargeant 'df' et le split 'sp'")



from sklearn.metrics import mean_absolute_error
import numpy as np

if 'y_pred' in globals():
    mae = mean_absolute_error(y_true, y_pred)

    mape = np.mean(
        np.abs((y_true - y_pred) / y_true)
    ) * 100

    precision_20 = np.mean(
        np.abs(y_true - y_pred) <= 0.20 * np.abs(y_true)
    ) * 100

    print("MAE :", mae)
    print("MAPE :", mape)
    print("Précision ±20% :", precision_20, "%")
else:
    print("y_pred est absent : exécutez d'abord la cellule d'entraînement du modèle KNN qui produit les prédictions y_pred")

# COMMAND ----------

predictions_df = pd.DataFrame({
    "row_id": df.iloc[test_idx]["row_id"].to_numpy(),
    "actual_price": y_true,
    "predicted_price": y_pred,
    "k": 5
})

spark_predictions = spark.createDataFrame(predictions_df)

if dbutils.widgets.get("scenario_run") == "final":
    spark_predictions.write \
        .format("delta") \
        .mode("overwrite") \
        .saveAsTable("workspace.gold.knn_predictions")
    print("Prédictions écrites dans workspace.gold.knn_predictions")
else:
    print("scenario_run =", dbutils.widgets.get("scenario_run"), "→ écriture gold ignorée")

# COMMAND ----------

spark.table("workspace.gold.knn_predictions").count()

# COMMAND ----------

spark.sql("SELECT COUNT(*) FROM workspace.gold.knn_predictions").show()
spark.sql("DESCRIBE HISTORY workspace.gold.knn_predictions").show()

# COMMAND ----------

v0 = spark.sql("SELECT * FROM workspace.gold.knn_predictions VERSION AS OF 0")
v1 = spark.sql("SELECT * FROM workspace.gold.knn_predictions VERSION AS OF 1")
print(v0.count(), v1.count())

# écart de prédiction entre les deux versions
from pyspark.sql import functions as F
d = v0.alias("a").join(v1.alias("b"), "row_id") \
      .select(F.abs(F.col("a.predicted_price") - F.col("b.predicted_price")).alias("delta"))
d.agg(F.avg("delta"), F.max("delta")).show()

# COMMAND ----------

# redondant avec la cellule DQ (data_age_days y est déjà loggé) ; garde pour l'exécution de job complet
if mlflow.active_run() is not None:
    if "ingested_at" in df.columns:
        age_days = (pd.Timestamp.now() - pd.to_datetime(df["ingested_at"]).max()).days
        mlflow.log_metric("data_age_days", age_days)
    else:
        mlflow.log_metric("data_age_days", 0)

# COMMAND ----------

import mlflow
runs_df = mlflow.search_runs(search_all_experiments=True)
cols = [c for c in runs_df.columns if c.startswith(("params.batch", "metrics."))]
print(runs_df[cols].sort_values("params.batch").to_string())

# COMMAND ----------

import mlflow, pandas as pd, json

runs = mlflow.search_runs(
    experiment_names=["/Users/omraniwiem62@gmail.com/lookalike_knn_price"],
    filter_string="tags.scenario_run = 'final'")
runs["batch"] = runs["params.batch"]
M = lambda c: f"metrics.{c}"

ref = runs[runs.batch == "clean"].iloc[0]

CHECKS = [  # (nom, métrique, règle, anomalie associée)
    ("null_spike",     "null_rate_fit",           lambda v: v > ref[M("null_rate_fit")] + 0.05),
    ("schema_change",  "n_missing_expected_cols", lambda v: v > 0),
    ("stale_data",     "data_age_days",           lambda v: v > 2),
    ("duplicates",     "dup_rate",                lambda v: v > 0.02),
    ("type_drift",     "type_top_share",          lambda v: v > ref[M("type_top_share")] + 0.08),
    ("bad_price_unit", "mape",                    lambda v: v > ref[M("mape")] * 2),
]

def detect(row):
    findings = []
    for name, metric, rule in CHECKS:
        v = row.get(M(metric))
        if pd.notna(v) and rule(v):
            findings.append({"check": name, "metric": metric,
                             "value": float(v), "ref": float(ref.get(M(metric), 0))})
    return findings

truth = json.load(open("/Volumes/workspace/default/lookalike/ground_truth/truth.json"))   # depuis le Volume
rows = []
for _, r in runs.iterrows():
    if r.batch not in truth:      # lots non couverts par la vérité terrain (ex. stress)
        continue
    pred = {x["check"] for x in detect(r)}
    gt = r.batch if truth[r.batch]["anomaly"] else None
    rows.append({"batch": r.batch,
                 "detected": sorted(pred), "truth": gt,
                 "recall_ok": (gt in pred) if gt else None,
                 "exact": pred == ({gt} if gt else set()),
                 "extra": sorted(pred - {gt}) if gt else sorted(pred)})
res = pd.DataFrame(rows)   # nommé res pour ne pas écraser df (données du lot)
print(res)
print("Rappel :", res.recall_ok.dropna().mean())     # 6/6
print("Exact  :", res.exact.mean())                  # 6/7
print("Faux positifs sur clean :", len(res[res.batch=='clean'].extra.iloc[0]))