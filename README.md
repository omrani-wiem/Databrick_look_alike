# Agents DataOps : investigation d'anomalies sur un pipeline Databricks

Système de 5 agents (LangGraph) qui détecte, diagnostique et propose de corriger des anomalies de données sur un pipeline de prévision de prix (KNN par attributs, articles de mode SNITCH) exécuté sur Databricks.

**Principe : le LLM explique et propose, il ne décide jamais.** La détection est déterministe, le diagnostic est validé par Pydantic puis par un vérificateur de preuves, et aucune correction n'est exécutée sans validation humaine.

> Prototype inspiré du sujet « Plateforme multi-agents IA pour automatiser le DataOps sur Databricks » : un seul pipeline, mais la boucle complète détection → diagnostic → vérification → correction → validation humaine.

## Résultats

Évaluation **en aveugle** sur 12 lots (11 anomalies + 1 lot sain), 2 répétitions par lot.

| Mesure | v1 (1 agent) | v2 (5 agents) |
|---|---|---|
| Cause racine correcte | 11/12 | **12/12** (24/24 exécutions) |
| Preuves citées conformes | 24/24 | 21/22 |
| Faux positif sur le lot sain | 0 | 0 |
| Latence par lot anormal | non mesurée | 8 à 12 s |
| Plan de correction proposé | non | oui, avec validation humaine |

Le détecteur seul (7 lots) : rappel 6/6, correspondance exacte 6/7, 0 faux positif. Quatre anomalies sur sept ne changent pas la MAPE du modèle : seuls les contrôles qualité les révèlent.

## Architecture

```
Databricks (calcul lourd)                       VS Code (local, léger)
-------------------------                       ----------------------
Lot de données (Volume UC)
        |
        v
Job Databricks : KNN Jaccard + contrôles qualité
        |  métriques loggées dans MLflow
        v
Notebook 04 : expérience MLflow "aveugle"  ---->  Agents LangGraph
(1 run par alias : métriques,                      1. detecteur       règles + graphe causal
 type_js_divergence, column_profile.json)          2. investigateur   outils lecture seule
                                                   3. diagnostiqueur  LLM -> Diagnosis (Pydantic)
                                                   4. verificateur    chaque preuve est exacte ?
                                                        | rejet : retour au 3 (2 essais max)
                                                   5. correcteur      LLM -> PlanCorrection
                                                   6. humain          interrupt : approuver / rejeter
```

| Agent | Nature | Rôle |
|---|---|---|
| Détecteur | Code déterministe | Applique les règles aux métriques ; marque chaque alerte `candidate_cause` ou `symptom_candidate` (graphe causal) |
| Investigateur | Outils lecture seule | Métriques du lot et de la référence, profil des colonnes |
| Diagnostiqueur | LLM + Pydantic | Cause racine, symptômes, preuves citées, confiance |
| Vérificateur | Code déterministe | Compare chaque preuve aux métriques MLflow (tolérance 1 %), contrôle la cohérence avec les alertes |
| Correcteur | LLM + table d'actions | Plan de remédiation ; l'action est imposée par la cause |
| Validation humaine | `interrupt` LangGraph | Aucune action sans accord |

## Pipeline de données

- Jeu de données : `drag88/snitch_image_binary_with_proddesc` (8 832 articles).
- Attributs extraits du titre et des tags : type, couleur, manche, coupe, motif, matière, col.
- Split par groupes (Union-Find sur la clé de modèle et la description) pour éviter les fuites entre variantes.
- Modèle : KNN (k=5) sur l'indice de Jaccard des tags nettoyés, poids 1/(1-J)². MAPE 7,40 % sur le lot sain (baseline « moyenne par type » : 15,73 %).
- Données dans Unity Catalog : tables Delta bronze / silver / gold, fichiers dans un Volume.

## Anomalies injectées (vérité terrain cachée)

| Lot | Anomalie | Contrôle qui la révèle |
|---|---|---|
| null_spike | 40 % de valeurs nulles sur `fit` | `null_rate_fit` |
| schema_change | colonne `color` renommée `colour` | `n_missing_expected_cols` |
| bad_price_unit | 15 % des prix ×100 | MAPE du modèle |
| duplicates | 20 % de lignes dupliquées | `dup_rate` |
| stale_data | données vieilles de 9 jours | `data_age_days` |
| type_drift | 70 % d'un même type (échantillon avec remise) | `type_top_share`, `type_js_divergence` |
| stress | null 10 %, retard 3 j, prix 5 %, doublons 5 % | idem |
| type_drift_jeans | dérive de 50 % vers un autre type | `type_js_divergence` |

## Évaluation en aveugle

- Les lots sont renommés avec des alias opaques (`b_xxxxxx`).
- La vérité terrain et la table de correspondance sont dans un dossier du Volume que les outils de l'agent ne lisent jamais.
- L'agent local ne lit que l'expérience MLflow `lookalike_blind` : métriques et alias, aucun nom de scénario, aucun paramètre.
- Un test vérifie qu'aucune colonne ne contient un nom de scénario.
- La comparaison avec la vérité terrain se fait uniquement dans `eval.py`, après l'exécution.

## Structure du projet

```
Lookalike_ML/                      # Databricks
  01_catalog_to_delta.ipynb        # Volume -> tables Delta
  02_KNN_Attributes_MLflow.ipynb   # modèle + contrôles qualité + détecteur v1
  03_blind_batches.ipynb           # lots aveugles + agent v1
  04_publish_blind_runs.py         # publie l'expérience MLflow aveugle (v2)

data_brick_agent/                  # VS Code
  config.py                        # règles, seuils, graphe causal, table d'actions
  schemas.py  state.py             # Pydantic, état partagé
  mlflow_tools.py                  # lecture seule de l'expérience aveugle
  graph.py                         # assemblage LangGraph
  agents/                          # detecteur, investigateur, diagnostiqueur,
                                   # verificateur, correcteur, humain, llm
  run.py                           # un lot en ligne de commande
  eval.py                          # évaluation en aveugle
  app.py                           # interface Streamlit (sans authentification)
```

## Installation et utilisation

**1. Databricks** : exécuter les notebooks 01 à 03, puis `04_publish_blind_runs.py` (calcule `type_js_divergence`, publie l'expérience aveugle, écrit `truth_by_alias.json` dans le Volume).

**2. Local** :

```bash
pip install -r requirements.txt
cp .env.example .env     # DATABRICKS_HOST, DATABRICKS_TOKEN, GROQ_API_KEY
```

**3. Lancer** :

```bash
python run.py b_xxxxxx                       # un lot, avec validation humaine dans le terminal
python eval.py truth_by_alias.json 2 20      # évaluation : 2 répétitions, 20 s de pause (quota Groq)
streamlit run app.py                         # interface web locale
```

## Limites

- Le graphe causal (`duplicates` est un symptôme de `type_drift`) a été écrit **après** avoir observé l'échec : `type_drift` n'est plus un test indépendant. `type_drift_jeans` l'était, et il échouait en v1 (`type_top_share` sous le seuil).
- Le seuil de la distance de Jensen-Shannon a été fixé en regardant les valeurs des lots, y compris celui qu'il doit détecter.
- Seuils calibrés sur les lots observés ; anomalies d'intensité forte ; seulement 4 lots de stress pour sonder la sensibilité (limites observées : nulls < 5 %, retard <= 2 j, doublons < 2 %).
- 12 lots et 2 répétitions : les résultats prouvent que la méthode fonctionne, pas qu'elle généralise.
- Les noms de métriques décrivent presque la cause (`null_rate_fit`) : une part du score vient du nommage, non testé avec des noms neutres.
- Le vérificateur de preuves a été corrigé après coup (il rejetait à tort les métriques absentes de la référence).
- Un échec de preuve sur 22 : le LLM a écrit `dup_rate` au lieu de `duplicates` dans les symptômes ; le vérificateur l'a rejeté deux fois et l'exécution s'est arrêtée sans plan.
- Température 0, mais le champ `symptoms` varie légèrement entre répétitions ; la cause racine est stable.
- Le modèle loggé référence une classe définie dans le notebook (à packager pour le servir).
- Les corrections sont proposées, jamais exécutées : leur qualité réelle n'est pas mesurée.

## Pistes d'amélioration

Normaliser les noms de symptômes ; noms de métriques neutres et anomalies jamais vues pour un test indépendant ; seuils adaptatifs ; déclenchement automatique dans le workflow Databricks ; déploiement avec Databricks Asset Bundles et évaluation en CI ; exécution contrôlée des corrections approuvées ; mesure du coût en tokens.

## Stack

Python, Databricks (Unity Catalog, Volumes, Delta, Jobs, MLflow), LangGraph, Pydantic, Groq (`openai/gpt-oss-120b`, repli `20b`), pandas, scikit-learn, SciPy, CLIP, FAISS, Streamlit.