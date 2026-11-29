### Interface 
![Investigation 1](image/investigation1.png)

![Investigation 2](image/investigation2.png)

![Investigation 3](image/investigation3.png)

![Investigation 4](image/image.png)

# Agents DataOps : investigation d'anomalies sur un pipeline Databricks

Système de 7 agents (LangGraph) qui détecte, diagnostique, propose de corriger et teste des anomalies de données sur un pipeline de prévision de prix (KNN par attributs, articles de mode SNITCH) exécuté sur Databricks. Un septième agent, le Relecteur, contrôle les changements de règles (`git diff`) dans un graphe séparé.

**Principe : le LLM explique et propose, il ne décide jamais.** La détection est déterministe, le diagnostic est validé par Pydantic puis par un vérificateur de preuves, et aucune correction n'est exécutée sans validation humaine.

>  un seul pipeline, détection → diagnostic → vérification → correction → validation humaine.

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
                                                   7. testeur         (si approuvé) test pytest de non-régression
                                                        |
                                                        v
                                                   tests/generated/  ---->  GitHub Actions (pytest à chaque push)
```

| Agent | Nature | Rôle |
|---|---|---|
| Détecteur | Code déterministe | Applique les règles aux métriques ; marque chaque alerte `candidate_cause` ou `symptom_candidate` (graphe causal) |
| Investigateur | Outils lecture seule | Métriques du lot et de la référence, profil des colonnes |
| Diagnostiqueur | LLM + Pydantic | Cause racine, symptômes, preuves citées, confiance |
| Vérificateur | Code déterministe | Compare chaque preuve aux métriques MLflow (tolérance 1 %), contrôle la cohérence avec les alertes |
| Correcteur | LLM + table d'actions | Plan de remédiation ; l'action est imposée par la cause |
| Validation humaine | `interrupt` LangGraph | Aucune action sans accord |
| Testeur (CI/CD data) | Code déterministe, auto-validé | Après approbation, génère `tests/generated/test_<cause>_<alias>.py` ; le test doit passer sur le lot sain et détecter la cause sur le lot anormal, sinon il est rejeté |
| Relecteur (graphe séparé) | Code déterministe + LLM | Relit un `git diff` : règles modifiées (assouplies ou durcies), rejeu des nouvelles règles sur les lots déjà approuvés, puis revue des risques par le LLM ; verdict `approve`, `needs_changes` ou `block` avec un plancher déterministe que le LLM ne peut pas abaisser |

### Relecteur : comment il décide

```
git diff -> collect_diff -> analyse_regles -> impact_lots -> relecteur (LLM) -> garde_fous -> rapport
```

- Une règle supprimée ou un seuil assoupli (moins d'alertes) donne au moins `needs_changes`.
- Une cause qui n'est plus détectée sur un lot déjà approuvé (régression), ou une alerte sur le lot de référence, donne `block`.
- Les risques cités par le LLM sur un fichier absent du diff sont supprimés. Sans LLM (`--no-llm`, clé absente, quota), la revue déterministe reste valable.
- Le code de sortie est 1 si le plancher déterministe est `block`, ce qui fait échouer la CI sur une régression et jamais sur une variation du LLM.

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
pytest -q                                    # tests de règles + tests générés (aucun accès Databricks requis)
python review.py                             # revue des changements non commités (--base origin/main, --no-llm)
```

## Pistes d'amélioration

Normaliser les noms de symptômes ; déploiement assisté (Databricks Asset Bundles, après approbation humaine) ; noms de métriques neutres et anomalies jamais vues pour un test indépendant ; seuils adaptatifs ; déclenchement automatique dans le workflow Databricks ; évaluation rejouée en CI ; exécution contrôlée des corrections approuvées ; mesure du coût en tokens.

## Stack

Python, Databricks (Unity Catalog, Volumes, Delta, Jobs, MLflow), LangGraph, Pydantic, Groq (`openai/gpt-oss-120b`, repli `20b`), pandas, scikit-learn, SciPy, CLIP, FAISS, Streamlit.