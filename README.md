# Agent d'investigation d'anomalies sur un pipeline Databricks

Agent LangGraph qui détecte, diagnostique et explique des anomalies de données sur un pipeline de prévision de prix (KNN par attributs, articles de mode SNITCH) exécuté sur Databricks. Le LLM explique, il ne décide jamais : la détection est déterministe, le diagnostic est validé par Pydantic, et une validation humaine est prévue avant toute action.

## Architecture

```
Lot de données (Volume UC)
        |
        v
 Job Databricks (notebook KNN Jaccard + contrôles qualité)
        |  métriques + contrôles loggés dans MLflow
        v
 Agent LangGraph
   1. detect        : règles déterministes + graphe causal (rôle des alertes)
   2. investigate   : outils lecture seule (métriques MLflow, profil des colonnes)
   3. report        : LLM -> Diagnosis (Pydantic) : cause racine, symptômes, preuves
   4. human         : validation avant toute action (interrupt LangGraph)
```

## Pipeline de données

- Jeu de données : `drag88/snitch_image_binary_with_proddesc` (8 832 articles).
- Attributs extraits du titre et des tags : type, couleur, manche, coupe, motif, matière, col.
- Split par groupes (Union-Find sur clé de modèle et description) pour éviter les fuites entre variantes.
- Modèle retenu : KNN (k=5) basé sur l'indice de Jaccard des tags nettoyés, poids 1/(1-J)^2. MAPE 7,40 % sur le lot sain (baseline moyenne par type : 15,73 %).

## Anomalies injectées (vérité terrain cachée)

| Lot | Anomalie | Contrôle qui la révèle |
|---|---|---|
| null_spike | 40 % de valeurs nulles sur `fit` | null_rate_fit |
| schema_change | colonne `color` renommée `colour` | n_missing_expected_cols |
| bad_price_unit | 15 % des prix multipliés par 100 | MAPE du modèle |
| duplicates | 20 % de lignes dupliquées | dup_rate |
| stale_data | données vieilles de 9 jours | data_age_days |
| type_drift | 70 % d'un même type (échantillon avec remise) | type_top_share (+ dup_rate) |
| stress | null_spike 10 %, stale 3 j, prix 5 %, doublons 5 % | idem |
| type_drift_jeans | dérive sur un autre type, 50 % | idem |

Quatre anomalies sur sept sont muettes dans la métrique du modèle : seuls les contrôles qualité les révèlent.

## Évaluation en aveugle

- Les lots sont renommés avec des alias opaques (`b_xxxxxx`). La vérité terrain et la table de correspondance sont dans un dossier que les outils de l'agent ne lisent jamais.
- Vue des runs MLflow en liste blanche (métriques et alias uniquement) pour éviter toute fuite via les noms de runs.
- Les runs aveugles réutilisent les métriques de lots déjà exécutés, copiés sous alias.

## Résultats

| Étape | Résultat |
|---|---|
| Détecteur seul, 7 lots | rappel 6/6, correspondance exacte 6/7, 0 faux positif sur le lot sain |
| Lots de stress (4) | tous détectés ; limites : nulls < 5 %, retard <= 2 j, doublons < 2 % |
| Agent, prompt initial (11 lots) | cause racine 10/11 ; échec : type_drift (cause et symptôme inversés) |
| Règle causale dans le prompt | sans effet sur type_drift et type_drift_jeans |
| Graphe causal dans le code, 12 lots | cause racine 11/12 ; preuves citées conformes 24/24 ; 0 faux positif |

 Le modèle loggé référence une classe définie dans le notebook (à packager pour le servir).

## Stack

Python, Databricks (Unity Catalog, Volumes, Jobs, MLflow), LangGraph, Pydantic, Groq (LLM), pandas, scikit-learn, CLIP, FAISS.
