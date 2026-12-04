# Rapport final d'audit — Mise en place et évaluation du RAG hybride

**Projet :** SportSee P10 — assistant NBA · **Périmètre :** comparaison de la baseline documentaire Étape 1 et du CSV Après transmis · **Date :** 4 décembre 2026.

> **Synthèse.** Les 30 réponses du fichier `ragas_scores.csv` ont un statut `ok` et aucune métrique manquante. Après, la fidélité moyenne est **0.901667**, la pertinence **0.262423**, la précision contextuelle **0.000000** et le rappel contextuel **0.000000**. Par rapport aux chiffres « Avant » publiés dans le rapport Étape 1, les deltas globaux sont respectivement **−0,029167**, **+0,030048**, **−0,016667** et **0,000000**. Les métriques de récupération restent nulles après. Point de prudence majeur : malgré la description Étape 3 « hybride RAG+SQL », les 30 observations du CSV Après sont toutes routées `rag`; `sql_generated` et `sql_error` sont entièrement vides. Ces mesures ne valident donc pas le parcours SQL hybride.

## 1. Résumé exécutif et chiffres clés

- Jeu fourni : **30 questions**, réparties en simple **7**, complexe **7**, bruitée **8**, hors-périmètre/numérique **8**. Le fichier `questions_metier.csv` et le CSV de scores Après concordent pour le nombre d'observations et les catégories.
- Après : **30/30 `ok`**, **0 erreur**, **0 NaN pour chacune des quatre métriques**. Toutes les valeurs de `route_used` sont `rag` (**30/30**); aucune requête SQL n'est enregistrée.
- **Pertinence réponse** : 0.262423, en hausse de +0.030048 par rapport au chiffre Avant publié. Mais médiane **0,000000** : quelques valeurs élevées masquent une majorité de scores nuls.
- **Fidélité** : 0.901667, en baisse de -0.029166. Elle est élevée pour les abstentions, mais ne prouve pas l'exactitude.
- **Précision et rappel contextuels** : tous deux **0,000000** après; le déficit de preuve retrouvée demeure. La seule précision non nulle du tableau Avant concernait le bruité (0,062500), et elle disparaît dans les scores Après.
- De nombreux résultats numériques Après contiennent des valeurs incorrectes par rapport à `reference`; une réponse formulée de manière fluide ou pertinente n'est pas une réponse correcte.

## 2. Étape 1 — Rappel de l'architecture et de la baseline

### 2.1 Architecture initiale

Le prototype initial est un RAG documentaire : ingestion de sources PDF, XLSX et TXT, extraction PDF avec possibilité d'OCR si l'extraction textuelle échoue, conversion des feuilles Excel en textes structurés, normalisation, déduplication SHA-256 et découpage configuré par défaut à **3 000 caractères** avec chevauchement **300 caractères**. Les documents/chunks sont validés par modèles Pydantic (`Document`, `Chunk`, `RAGAnswer`); l'indexeur revalide les entrées.

Les embeddings sont configurés via Gemini (`gemini-embedding-001`, dimension déclarée 3072) ou un chemin E5 local optionnel. FAISS utilise un index de produit scalaire sur vecteurs normalisés; recherche dense top-k, **k=3 par défaut**. L'audit Étape 1 ne trouve pas de preuve d'un BM25 ou reranker dans le chemin mesuré. La génération répond en français, doit s'appuyer sur les contextes et s'abstenir en leur absence. `evaluate_ragas.py` peut appeler un agent Pydantic AI typé avec repli sur Gemini. Logfire est instrumenté de façon facultative (« if-token-present »), avec spans ingestion, embeddings, recherche, génération/évaluation; son instrumentation ne prouve pas que des traces ont été persistées pour le run.

L'évaluation RAGAS porte sur **30 questions** et quatre métriques de 0 à 1 : `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`. Elles mesurent respectivement le soutien par contexte, la pertinence à la question, la pertinence/qualité du classement des contextes et la couverture de la référence. Elles ne sont pas interchangeables avec une vérification de vérité métier.

### 2.2 Résultats Avant — chiffres du rapport Étape 1

Les nombres ci-dessous reprennent les résultats annoncés explicitement dans `RAPPORT_ETAPE_1_AUDIT_RAG.md` (moyennes à six décimales; échantillon complet **n=30**, sans NaN selon ce rapport).

| Métrique | Avant (moyenne) | Médiane Avant | NaN Avant |
|---|---:|---:|---:|
| Fidélité (`faithfulness`) | 0.930833 | 1.000000 | 0/30 |
| Pertinence de réponse (`answer_relevancy`) | 0.232375 | 0.000000 | 0/30 |
| Précision contextuelle (`context_precision`) | 0.016667 | 0.000000 | 0/30 |
| Rappel contextuel (`context_recall`) | 0.000000 | 0.000000 | 0/30 |
| Statut technique | 30 `ok` / 30 | — | — |

| Catégorie | n | Fidélité | Pertinence réponse | Précision contexte | Rappel contexte |
|---|---:|---:|---:|---:|---:|
| simple | 7 | 0.857143 | 0.000000 | 0.000000 | 0.000000 |
| complexe | 7 | 0.928571 | 0.117950 | 0.000000 | 0.000000 |
| bruitée | 8 | 0.968750 | 0.000000 | 0.062500 | 0.000000 |
| hors-périmètre/numérique | 8 | 0.959375 | 0.768200 | 0.000000 | 0.000000 |

Le diagnostic publié était celui d'un décalage corpus/preuve : les questions sur des opinions ou discussions Reddit remontent des tableaux, dictionnaires ou listes d'équipes; les questions Excel obtiennent parfois des lignes fragmentaires. La forte fidélité est compatible avec des réponses d'abstention prudentes, non avec un bon taux de réponse.

## 3. Étape 2 — Intégration données structurées et routage hybride (code audité)

Le code fourni documente une voie d'import Excel vers SQLite. `load_excel_to_db.py` lit « Données NBA » à partir de la ligne d'en-tête prévue et la feuille `Equipe` si disponible. Il remappe explicitement les colonnes (`PTS`→`points`, `AST`→`assists`, `REB`→`rebounds`, etc.), nettoie les valeurs, valide chaque ligne avec un modèle Pydantic dynamique (champs supplémentaires interdits) et journalise les lignes rejetées dans un CSV. Les tables relationnelles sont créées à partir du DDL; insertion avec `INSERT OR IGNORE` pour favoriser l'idempotence.

`sql_tool.py` expose `NBASQLAgent`: le modèle reçoit le schéma SQLite découvert et des exemples few-shot, génère une requête SQLite, puis `validate_sql` n'autorise qu'une instruction `SELECT` ou `WITH ... SELECT`, plafonne `LIMIT` et bloque notamment les instructions d'écriture. L'exécution ouvre la base en lecture seule, active `query_only`, ajoute un authorizer SQLite et limite le nombre de lignes. Les sorties incluent la SQL générée, les lignes, les erreurs éventuelles et une réponse formatée.

Dans `GeminiChat(1).py`/`GeminiChat(2).py`, une heuristique lexicale (`combien`, `total`, `points`, `passes`, `meilleur`, etc.) dirige les questions numériques vers SQL. Si SQL échoue ou ne retourne pas de lignes, le parcours retombe sur le RAG. Les requêtes narratives restent en RAG. Cette architecture réalise un **routage exclusif** SQL-ou-RAG au niveau du chat, plutôt qu'une fusion systématique des preuves SQL et documentaires.

## 4. Étape 3 — Résultats Après

### 4.1 Fichiers et colonnes

`ragas_scores.csv` contient **30 lignes × 14 colonnes** : `status`, `error`, `category`, `question`, `answer`, `contexts`, `reference`, `route_used`, `sql_generated`, `sql_error`, et les quatre métriques RAGAS (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`). `ragas_scores_par_categorie.csv` contient **4 lignes × 6 colonnes** : `category`, `questions` et les quatre moyennes. Sa valeur « questions » donne 8 bruitées, 7 complexes, 8 hors-périmètre/numériques et 7 simples.

| Métrique | Moyenne Après | Médiane | Minimum | Maximum | NaN |
|---|---:|---:|---:|---:|---:|
| Fidélité | 0.901667 | 1.000000 | 0.000000 | 1.000000 | 0/30 |
| Pertinence réponse | 0.262423 | 0.000000 | 0.000000 | 0.876318 | 0/30 |
| Précision contexte | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0/30 |
| Rappel contexte | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0/30 |

La moyenne et l'agrégé par catégorie concordent aux six décimales affichées. Dans les 30 lignes, les statuts sont tous `ok`; `error`, `sql_generated` et `sql_error` sont vides (**30 NaN chacun**). Toutes les lignes ont `route_used=rag`. Ces NaN de colonnes de diagnostic SQL ne sont pas des NaN de métriques.

### 4.2 Comparatif global et deltas

Le delta est défini comme **Après − Avant**; valeur positive signifie une hausse du score, pas nécessairement une meilleure exactitude métier.

| Métrique | Avant | Après | Δ Après − Avant |
|---|---:|---:|---:|
| Fidélité (`faithfulness`) | 0.930833 | 0.901667 | -0.029166 |
| Pertinence de réponse (`answer_relevancy`) | 0.232375 | 0.262423 | 0.030048 |
| Précision contextuelle (`context_precision`) | 0.016667 | 0.000000 | -0.016667 |
| Rappel contextuel (`context_recall`) | 0.000000 | 0.000000 | 0.000000 |

![Comparatif global des métriques RAGAS](comparatif_avant_apres_ragas.png)

La pertinence de réponse augmente légèrement, mais la médiane demeure nulle. La fidélité baisse de 0,029167; la précision contextuelle, déjà faible, tombe de 0,016667 à zéro; le rappel ne change pas et reste nul. Au regard de la capacité à trouver des preuves, aucune amélioration mesurée n'est visible.

### 4.3 Comparatif par catégorie et deltas

| Catégorie (n) | Métrique | Avant | Après | Δ Après − Avant |
|---|---|---:|---:|---:|
| simple (n=7) | Fidélité | 0.857143 | 0.857143 | 0.000000 |
| simple (n=7) | Pertinence de réponse | 0.000000 | 0.117400 | 0.117400 |
| simple (n=7) | Précision contextuelle | 0.000000 | 0.000000 | 0.000000 |
| simple (n=7) | Rappel contextuel | 0.000000 | 0.000000 | 0.000000 |
| complexe (n=7) | Fidélité | 0.928571 | 0.971429 | 0.042858 |
| complexe (n=7) | Pertinence de réponse | 0.117950 | 0.125188 | 0.007238 |
| complexe (n=7) | Précision contextuelle | 0.000000 | 0.000000 | 0.000000 |
| complexe (n=7) | Rappel contextuel | 0.000000 | 0.000000 | 0.000000 |
| bruitée (n=8) | Fidélité | 0.968750 | 0.968750 | 0.000000 |
| bruitée (n=8) | Pertinence de réponse | 0.000000 | 0.100650 | 0.100650 |
| bruitée (n=8) | Précision contextuelle | 0.062500 | 0.000000 | -0.062500 |
| bruitée (n=8) | Rappel contextuel | 0.000000 | 0.000000 | 0.000000 |
| hors-périmètre/numérique (n=8) | Fidélité | 0.959375 | 0.812500 | -0.146875 |
| hors-périmètre/numérique (n=8) | Pertinence de réponse | 0.768200 | 0.671171 | -0.097029 |
| hors-périmètre/numérique (n=8) | Précision contextuelle | 0.000000 | 0.000000 | 0.000000 |
| hors-périmètre/numérique (n=8) | Rappel contextuel | 0.000000 | 0.000000 | 0.000000 |

![Comparatif par catégorie](comparatif_avant_apres_ragas.png)

Lecture des deltas :
- **Simple (7)** : fidélité pratiquement inchangée (écart d'arrondi inférieur à 0,000001; Avant publié à 6 décimales), pertinence +0,117400; récupération nulle.
- **Complexe (7)** : fidélité +0,042858 et pertinence +0,007238; précision/rappel restent nuls.
- **Bruité (8)** : fidélité inchangée; pertinence +0,100650, mais précision contextuelle −0,062500, de 0,062500 à zéro.
- **Hors-périmètre/numérique (8)** : détérioration la plus nette : fidélité −0,146875 et pertinence −0,097029; précision/rappel nuls. La moyenne de pertinence reste cependant plus élevée que dans les autres catégories.

### 4.4 Exemples concrets (questions, réponses et références Après)

**Réponse numériquement pertinente, mais factuellement erronée — Randle.** À « Dans un commentaire sur le tir de Randle, quel pourcentage à trois points est mentionné ? », le système répond **32,3 %** (scores F/AR/CP/CR = **0,000000 / 0,821802 / 0 / 0**). La référence attend l'affirmation du commentaire : **45 %**, comparé à 33 % en carrière. La statistique Excel récupérée ne répond pas à l'attribution du commentaire. Le score élevé d'answer relevancy ne suffit pas à établir la justesse.

**Erreur de classement Excel — points.** À « D'après la feuille Excel, quel joueur a marqué le plus de points et combien ? », la réponse donne Jalen Brunson et Kevin Durant à **1 690**; la référence est **Shai Gilgeous-Alexander (OKC), 2 485**. Scores **0,500000 / 0,741758 / 0 / 0**.

**Autres échecs numériques directs.** Le système répond Tyler Herro **3 018** pour le deuxième total de points (attendu Anthony Edwards, 2 180; AR 0,722684); Rudy Gobert **785** rebonds au lieu d'Ivica Zubac **1 008** (AR 0,793294); Nikola Jokić **714** passes au lieu de Trae Young **882** (AR 0,819188); Brook Lopez **152 contres en 80 matchs** au lieu de Victor Wembanyama **175 en 46 matchs** (AR 0,781082). Le meilleur 3P% avec au moins 100 tentatives est donné comme Danté Exum 43,4 %, au lieu de Seth Curry 45,6 % (F/AR 0,5/0,770951). Toutes les réponses de ces exemples affichent précision et rappel contextuels **0**.

**Réponse prudente mais échec de preuve — Orlando Magic.** À la question sur l'équipe trouvée impressionnante malgré un mauvais tir, la réponse dit qu'aucun contexte ne permet de l'identifier, alors que la référence est « the Magic » (Orlando). Scores **1 / 0 / 0 / 0**. Cette abstention est cohérente avec les contextes reçus mais ne satisfait pas la demande.

**Pertinence apparente élevée sur question hors domaine, avec abstention.** À la question sur le match des Oilers d'Edmonton avant d'accueillir les Panthers, la réponse indique qu'aucun contenu hockey n'est présent, conformément au contexte NBA mais pas à la référence (Kings, Golden Knights, Stars à l'extérieur). AR **0,805200**, fidélité **1**, récupération **0/0**. Ce cas illustre la prudence face au corpus inadéquat et la faiblesse des scores sémantiques comme seul critère de réussite.

**Garde-fou utile mais base insuffisante.** À la question sur la prédiction Wolves contre Lakers, la réponse s'abstient correctement faute de contexte; la référence attend une prédiction de victoire des Wolves en six matchs. Scores **1 / 0 / 0 / 0**. Le produit a besoin à la fois de documents couvrant les discussions et d'un comportement explicite d'abstention bien évalué.

## 5. Analyse critique — limites, biais et risques

1. **Le run Après n'atteste pas le chemin SQL.** Malgré les scripts d'intégration et le but annoncé, `ragas_scores.csv` ne contient aucune observation SQL : 30/30 RAG, SQL générée et erreurs SQL absentes. Les chiffres évaluent donc un parcours documentaire, pas une comparaison expérimentale RAG+SQL fonctionnelle. Il faut publier les sorties SQL réelles et scorer celles-ci avant de conclure à un gain Étape 3.
2. **Routage NL→SQL fragile.** L'heuristique lexicale manque des formulations numériques sans mots-clés et peut diriger vers SQL des formulations ambiguës (« meilleur »). Elle ne comprend pas le besoin de source d'une demande (statistique d'un tableau vs affirmation rapportée d'un commentateur). Le fallback RAG peut donner une réponse plausible sur des données de tableau mal alignées plutôt qu'un message d'échec explicite.
3. **Sécurité de requête à tester en profondeur.** La validation, la lecture seule, le LIMIT et l'authorizer sont des protections utiles; elles n'éliminent pas tous les risques de requêtes coûteuses, de schéma prompt-injecté, ni les erreurs logiques. Ajouter timeout/progress handler, limites de complexité, allowlist de tables/colonnes et tests adversariaux.
4. **Couverture et taille d'échantillon.** Le jeu n'a que 30 questions, quatre catégories et peu de variations de formulation. Le résultat ne garantit ni robustesse, ni couverture de saisons, équipes, opérations de calcul, demandes multi-tours, abstention ou injection. Les références de certaines questions calculées (somme, maximum brut, seuil minimal) doivent être auditées avec la provenance et la règle exacte.
5. **Biais du juge RAGAS.** Les scores dépendent du modèle juge, de son prompt, de ses embeddings et versions. Faithfulness peut avantager les abstentions; answer relevancy peut récompenser des réponses proches lexicalement même si le chiffre ou l'attribution est faux. Le rappel/précision à zéro, répétés ici, sont alarmants mais demandent une revue par échantillon humain et des assertions exactes dédiées.
6. **Quotas et latence API.** L'export baseline décrit des mécanismes de retry et un export partiel antérieur mentionnait des HTTP 503. L'export Après courant est sans erreur technique, mais l'absence d'erreur sur 30 requêtes ne caractérise pas le comportement sous charge. Le parcours hybride peut appeler un LLM pour SQL puis un autre pour reformuler; mesurer latence p50/p95, quotas, coût et retries.
7. **Données, en-têtes et OCR.** L'import Excel repose sur des en-têtes/positions attendus, dont l'alias inhabituel « 15:00:00 », le mapping des colonnes et des types; vérifier le dictionnaire de données, unités et saison. Journaliser rejets, lignes importées et empreinte du classeur. Les références forum dépendent d'OCR; les artefacts de reconnaissance peuvent modifier joueurs, chiffres ou contexte. Conserver l'extrait de source vérifiable.
8. **Sécurité TLS.** Le rapport Étape 1 note que `ssl_bypass.py` désactive globalement la vérification TLS et que la configuration associée l'active. C'est un risque majeur pour l'intégrité/confidentialité des appels API; supprimer cette désactivation pour la production et réparer la chaîne de certificats.
9. **Traçabilité/comparabilité.** Aucun manifeste de run suffisamment complet n'est fourni pour attester modèle effectif, version de dépendances, identifiant des données/index, réglages, cache ou configuration juge. En plus, les exports CSV portent des noms semblables, avec des révisions différentes; geler et hasher les jeux de données et fichiers de scores.

## 6. Recommandations et plan de mise en production

### Priorité 0 — rendre l'évaluation réellement comparative
- Geler la liste de 30 questions, catégories, références et versions de corpus sous contrôle de version; corriger/faire valider humainement les ground truths, en particulier les références Excel et les requêtes impliquant des critères/statistiques.
- Pour chaque question Après, enregistrer **route**, SQL générée, erreur, rows/résultat, contexte documentaire, réponse finale, abstention, durée, coût et modèle/version. Affirmer le statut SQL seulement si le champ de routage le confirme.
- Rejouer les mêmes questions avec baseline RAG et système hybride versionnés; rapporter n, erreurs, NaN, taux d'abstention, latences p50/p95 et résultats exacts pour les agrégations numériques, en plus des quatre métriques RAGAS. Faire une revue humaine en aveugle des erreurs.

### Priorité 1 — garantir l'exactitude tabulaire
- Remplacer la détection lexicale simple par un routeur explicite (classification structurée avec seuil et décision d'abstention), et préserver le signal de provenance demandé : fait de forum → RAG; agrégat statistique → SQL.
- Répondre par valeurs SQL typées avec noms de colonnes, unités, filtre/saison et formulation déterministe; valider chaque requête contre des cas gold et ajouter tests pour égalités, ex æquo, nulls, restrictions, sommes et seuils.
- Protéger l'exécution avec timeout/limites, liste d'accès, base immutable read-only, bornes de sortie, journalisation et tests de prompt injection; ne pas transformer une erreur SQL en réponse inventée.

### Priorité 2 — améliorer le RAG documentaire
- Compléter le corpus avec OCR vérifié des discussions Reddit et métadonnées de source/page/commentaire; tester des métriques d'extraction OCR sur chiffres/noms propres.
- Comparer recherche hybride BM25+dense, reranker, filtres de provenance et ajustement top-k/chunking; mesurer precision/recall retrieval sur passages annotés avant de changer le modèle génératif.
- Maintenir l'abstention quand aucune source ne soutient la réponse, mais distinguer « aucune preuve dans le corpus » de « hors sujet » et tester les deux.

### Priorité 3 — exploitation et gouvernance
- Fixer et consigner versions SDK/modèles/prompts/embeddings/SQLite; produire manifeste et hash de run, conserver logs RAGAS et traces Logfire avec règles de confidentialité.
- Supprimer le contournement TLS global, gérer les certificats approuvés et secrets via gestionnaire dédié; surveiller quotas, coûts, erreurs et latences.
- Conditionner la mise en production à un jeu de validation représentatif, seuils d'exactitude tabulaire définis, taux d'erreurs SQL nul sur les tests de sécurité, revue humaine, et procédure de rollback.

## 7. Conclusion

Le CSV Après montre une exécution techniquement complète, une petite progression de pertinence moyenne, mais pas de gain de retrieval et des régressions vérifiables sur des réponses numériques. En particulier, `context_precision=0` et `context_recall=0` sur toutes les observations et plusieurs réponses SQL-attendues factuellement fausses interdisent de conclure à une qualité métier suffisante. Le code démontre un début d'intégration SQLite et de routage hybride; l'export d'évaluation fourni, lui, montre uniquement le chemin RAG. Une nouvelle évaluation instrumentée, intégrant des résultats SQL réels et une validation exacte contre les données sources, est requise avant mise en production.

## Annexe A — convention et réserves des chiffres

- « Avant » et ses valeurs par catégorie sont repris du rapport Étape 1 demandé comme source baseline; le delta est calculé sur ces valeurs publiées à six décimales.
- « Après » est calculé depuis `ragas_scores.csv` (moyennes des 30 lignes). Le CSV agrégé fourni a été rapproché des moyennes de ces lignes.
- **Incohérence d'archive à résoudre :** un fichier supplémentaire `ragas_scores(1).csv` est présent en entrée et comporte lui aussi 30 lignes `ok` sans NaN de métriques, mais ses scores calculés (moyennes: F=0.932222, AR=0.647965, CP=0.572361, CR=0.319444) diffèrent des valeurs de baseline déclarées dans le rapport et de l'agrégé par catégorie reçu. Il n'a pas été substitué silencieusement au chiffre « Avant » du rapport; son rattachement à un run doit être clarifié.
- Les deltas sont des écarts de scores observés, pas des tests de significativité statistique. Une variation affichée proche de zéro peut provenir de l'arrondi de la baseline.
