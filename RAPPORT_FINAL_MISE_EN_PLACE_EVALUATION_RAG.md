# Rapport final d’audit — Mise en place et évaluation du RAG hybride

**Projet :** SportSee P10 — assistant NBA · **Périmètre :** comparaison de l’étape 1 historique, du run baseline RAG avec code final et du run hybride SQL+RAG · **Date de mise à jour :** 7 décembre 2026.

> **Synthèse.** Les deux nouveaux exports comportent chacun **30 lignes**, toutes `ok`, et aucun NaN parmi les quatre métriques. La baseline RAG finale (30/30 routes `rag`) obtient F/AR/CP/CR = **0.814048 / 0.626856 / 0.470324 / 0.283333**. Le run hybride (16 `rag`, 9 `sql`, 5 `sql_fallback_rag`) obtient **0.887963 / 0.747997 / 0.694583 / 0.347222**. Face à la baseline code final, les deltas sont **+0.073915 / +0.121142 / +0.224259 / +0.063889**. Le run hybride contient une erreur SQL `ILIKE` sur SQLite et passe en fallback RAG. **L’étape 1 est historique et de protocole différent**; elle sert de repère descriptif, pas de comparaison contrôlée équivalente.

## 1. Résumé exécutif et chiffres clés

- Jeu évalué : **30 questions** par run; répartition : simple **7**, complexe **7**, bruitée **8**, hors-périmètre/numérique **8**. Les deux runs finaux se rejoignent sur l’ensemble des 30 questions (appariement par libellé de question).
- Les deux CSV détaillés ont **30/30 statuts `ok`**, **0 statut erreur** et **0 NaN sur chaque métrique**. Ce statut technique `ok` n’implique pas l’absence d’erreur SQL : une ligne hybride porte une erreur SQL enregistrée et a tout de même un résultat scoré après fallback.
- Routes : baseline finale **30 `rag`**. Run hybride : **16 `rag`**, **9 `sql`**, **5 `sql_fallback_rag`**. Des requêtes SQL sont renseignées sur 14 lignes (les 9 routes SQL et 5 fallbacks); une seule erreur SQL explicite.
- Comparée à la baseline finale, la moyenne hybride progresse sur les quatre métriques; ce gain est surtout porté par la **précision contextuelle (+0,224259)** et la **pertinence (+0,121141)**. Ces scores RAGAS ne démontrent pas, à eux seuls, que chaque réponse est exacte ni que les bonnes règles de calcul/tabulation ont été appliquées.
- Le contraste le plus net est sur les demandes hors-périmètre/numériques : les moyennes hybrides passent de CP/CR **0,000000 / 0,000000** à **1,000000 / 0,322917** et la pertinence de **0,194499** à **0,692281**. La fidélité progresse aussi de **0,512500** à **0,885417**. À l’inverse, pour les questions simples, le score moyen baisse en fidélité (0,857143→0,714286), pertinence (0,822681→0,652769) et rappel (0,428571→0,285714); la précision reste à 0,535714.
- Les moyennes de la baseline RAG code final sont déjà très supérieures aux chiffres historiques Étape 1 sur AR/CP/CR. Cette différence ne peut être attribuée à un changement de code seul : **protocole, exécution et versions du run historique ne sont pas établis comme identiques**.

## 2. Étape 1 — Rappel de l’architecture et de la baseline

### 2.1 Architecture initiale

Le prototype initial est un RAG documentaire : ingestion de sources PDF, XLSX et TXT, extraction PDF avec possibilité d’OCR si l’extraction textuelle échoue, conversion des feuilles Excel en textes structurés, normalisation, déduplication SHA-256 et découpage configuré par défaut à **3 000 caractères** avec chevauchement **300 caractères**. Les documents/chunks sont validés par modèles Pydantic (`Document`, `Chunk`, `RAGAnswer`); l’indexeur revalide les entrées.

Les embeddings sont configurés via Gemini (`gemini-embedding-001`, dimension déclarée 3072) ou un chemin E5 local optionnel. FAISS utilise un index de produit scalaire sur vecteurs normalisés; recherche dense top-k, **k=3 par défaut**. L’audit Étape 1 ne trouve pas de preuve d’un BM25 ou reranker dans le chemin mesuré. La génération répond en français, doit s’appuyer sur les contextes et s’abstenir en leur absence. `evaluate_ragas.py` peut appeler un agent Pydantic AI typé avec repli sur Gemini. Logfire est instrumenté de façon facultative; la présence d’instrumentation ne prouve pas que des traces aient été persistées pour un run donné.

L’évaluation utilise quatre métriques RAGAS de 0 à 1 : `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`. Elles mesurent respectivement le soutien par contexte, la pertinence à la question, la précision des contextes récupérés et la couverture de la référence; elles ne remplacent pas une vérification métier indépendante.

### 2.2 Résultats de l’Étape 1 historique — repère, protocole distinct

Les chiffres historiques ci-dessous sont repris de `RAPPORT_ETAPE_1_AUDIT_RAG.md`. Le rapport les rattache à un export complet de **30 questions**, toutes `ok`, sans NaN métriques. Cette étape est explicitement un prototype RAG sans SQL dans le parcours d’évaluation. Les exports nouveaux sont deux runs finals soumis par l’utilisateur; faute de manifeste attestant mêmes modèles/juges, versions, cache, index, prompts et conditions d’exécution, les comparaisons avec Étape 1 sont **indicatives uniquement**.

| Métrique | Moyenne historique | Médiane historique | NaN historique rapporté |
|---|---:|---:|---:|
| Fidélité (`faithfulness`) | 0.930833 | 1.000000 | 0/30 |
| Pertinence de réponse (`answer_relevancy`) | 0.232375 | 0.000000 | 0/30 |
| Précision contextuelle (`context_precision`) | 0.016667 | 0.000000 | 0/30 |
| Rappel contextuel (`context_recall`) | 0.000000 | 0.000000 | 0/30 |

Les scores historiques par catégorie sont présentés dans le tableau comparatif de la section 4.3. Le diagnostic du rapport Étape 1 relevait un décalage entre les questions de discussion Reddit et les contextes documentaires/tabulaires retournés, et insistait sur le fait qu’une fidélité élevée pouvait refléter une abstention ou une réponse fidèle au mauvais contexte plutôt qu’une réponse correcte.

## 3. Étape 2 — Intégration des données structurées et routage hybride (code audité)

Le code fourni documente une voie d’import Excel vers SQLite. `load_excel_to_db.py` lit les feuilles attendues, remappe les colonnes statistiques (par ex. `PTS`, `AST`, `REB`), nettoie et valide les lignes, puis les insère dans les tables définies. `sql_tool.py` expose un agent SQL : le modèle reçoit le schéma SQLite et des exemples, génère une requête; la validation vise à limiter l’exécution à `SELECT`/`WITH ... SELECT`, imposer un `LIMIT` et bloquer les modifications. L’exécution est prévue en lecture seule avec authorizer SQLite.

Le routage est décrit comme une heuristique lexicale dirigeant les questions numériques/statistiques vers SQL et les questions narratives vers RAG. En cas d’échec ou de résultat vide, le parcours peut retomber sur RAG. Le mécanisme est donc un routage/fallback entre sources, pas nécessairement une fusion systématique des preuves SQL et documentaires.

## 4. Étape 3 — Résultats des nouveaux runs

### 4.1 Fichiers, couverture, statuts et routes

`baseline_ragas_scores.csv` et `ragas_scores.csv` contiennent chacun **30 lignes × 14 colonnes** : les métadonnées de réponse, catégorie/question, `route_used`, champs SQL et quatre scores RAGAS. Leurs fichiers agrégés par catégorie contiennent chacun **4 lignes × 6 colonnes**. Dans les deux exports détaillés, toutes les métriques ont **0 NaN / 30** et les statuts sont **30 `ok`**. Les colonnes `error` sont vides sur les 30 lignes; pour la baseline : `sql_generated` est manquant sur 30/30 lignes et `sql_error` est manquant sur 30/30 lignes. Pour le run hybride, `sql_generated` est présent sur **14/30** observations et `sql_error` sur **1/30**.

La distribution de routes est :

| Run | `rag` | `sql` | `sql_fallback_rag` | Statuts `ok` | NaN métriques |
|---|---:|---:|---:|---:|---:|
| Baseline RAG code final | 30 | 0 | 0 | 30/30 | 0/30 pour chaque métrique |
| Hybride SQL+RAG | 16 | 9 | 5 | 30/30 | 0/30 pour chaque métrique |

Dans les 9 routes `sql`, une SQL est enregistrée par ligne; dans les 5 routes de fallback, une SQL est également enregistrée. Sur ces cinq fallbacks, **une** porte une erreur explicite. Dans les 16 routes `rag`, aucune SQL n’est enregistrée. Le `status=ok` semble donc indiquer que l’évaluation/réponse s’est terminée, et non que l’étape SQL a réussi.

### 4.2 Moyennes globales et interprétation des deltas

Le tableau combine les trois étapes. Les deltas Étape 1→baseline finale sont affichés pour référence, mais la comparaison historique n’est pas contrôlée; Δ hybride−baseline compare les deux nouveaux runs sur leurs 30 questions appariées. Delta positif signifie hausse du score, pas automatiquement meilleure qualité métier.

| Métrique | Étape 1 historique* | Baseline RAG code final (n=30) | Hybride SQL+RAG (n=30) | Δ baseline − étape 1 | Δ hybride − baseline |
|---|---:|---:|---:|---:|---:|
| Fidélité (`faithfulness`) | 0.930833 | 0.814048 | 0.887963 | -0.116785 | +0.073915 |
| Pertinence réponse (`answer_relevancy`) | 0.232375 | 0.626856 | 0.747997 | +0.394481 | +0.121142 |
| Précision contexte (`context_precision`) | 0.016667 | 0.470324 | 0.694583 | +0.453657 | +0.224259 |
| Rappel contexte (`context_recall`) | 0.000000 | 0.283333 | 0.347222 | +0.283333 | +0.063889 |


![Comparatif global des métriques RAGAS](comparatif_global_ragas.png)

Le gain du run hybride par rapport à la baseline RAG code final est cohérent sur les quatre agrégats. Il ne faut pas en déduire un « taux de réponses justes » : `faithfulness` juge l’ancrage de la réponse dans le contexte, et la pertinence peut être haute même lorsqu’un chiffre, une attribution ou l’interprétation d’un commentaire est erroné. Les moyennes agrégées masquent aussi les performances différentes de SQL, RAG et fallback.

### 4.3 Comparatif par catégorie

*L’Étape 1 historique est incluse pour conserver le repère, avec sa réserve de protocole différent. Les deltas affichés sont ceux du run hybride moins la baseline code final.*

| Catégorie (n) | Métrique | Étape 1 historique* | Baseline RAG code final | Hybride SQL+RAG | Δ hybride − baseline |
|---|---|---:|---:|---:|---:|
| Simple (7) | Fidélité | 0.857143 | 0.857143 | 0.714286 | -0.142857 |
| Simple (7) | Pertinence réponse | 0.000000 | 0.822681 | 0.652769 | -0.169912 |
| Simple (7) | Précision contexte | 0.000000 | 0.535714 | 0.535714 | +0.000000 |
| Simple (7) | Rappel contexte | 0.000000 | 0.428571 | 0.285714 | -0.142857 |
| Complexe (7) | Fidélité | 0.928571 | 0.903061 | 0.952381 | +0.049320 |
| Complexe (7) | Pertinence réponse | 0.117950 | 0.832887 | 0.831026 | -0.001861 |
| Complexe (7) | Précision contexte | 0.000000 | 0.626984 | 0.588095 | -0.038889 |
| Complexe (7) | Rappel contexte | 0.000000 | 0.357143 | 0.404762 | +0.047619 |
| Bruité (8) | Fidélité | 0.968750 | 1.000000 | 0.986111 | -0.013889 |
| Bruité (8) | Pertinence réponse | 0.000000 | 0.707588 | 0.814388 | +0.106800 |
| Bruité (8) | Précision contexte | 0.062500 | 0.746354 | 0.621354 | -0.125000 |
| Bruité (8) | Rappel contexte | 0.000000 | 0.375000 | 0.375000 | +0.000000 |
| Hors-périmètre / numérique (8) | Fidélité | 0.959375 | 0.512500 | 0.885417 | +0.372917 |
| Hors-périmètre / numérique (8) | Pertinence réponse | 0.768200 | 0.194499 | 0.692281 | +0.497782 |
| Hors-périmètre / numérique (8) | Précision contexte | 0.000000 | 0.000000 | 1.000000 | +1.000000 |
| Hors-périmètre / numérique (8) | Rappel contexte | 0.000000 | 0.000000 | 0.322917 | +0.322917 |

![Comparatif des scores RAGAS par catégorie](comparatif_categories_ragas.png)

Lecture des deltas hybride−baseline :
- **Simple (n=7)** : Δ hybride−baseline F/AR/CP/CR = **-0.143 / -0.170 / +0.000 / -0.143**.
- **Complexe (n=7)** : Δ hybride−baseline F/AR/CP/CR = **+0.049 / -0.002 / -0.039 / +0.048**.
- **Bruité (n=8)** : Δ hybride−baseline F/AR/CP/CR = **-0.014 / +0.107 / -0.125 / +0.000**.
- **Hors-périmètre / numérique (n=8)** : Δ hybride−baseline F/AR/CP/CR = **+0.373 / +0.498 / +1.000 / +0.323**.

Le gain sur la catégorie hors-périmètre/numérique est compatible avec l’apport du chemin SQL sur les demandes tabulaires; il ne prouve pas que toutes les réponses numériques soient exactes. Les questions simples/narratives ne profitent pas de façon uniforme du routage hybride; certains cas sont orientés vers SQL alors que leur preuve est dans un commentaire ou un document.

### 4.4 Comparatif par route et cas représentatifs

Moyennes calculées depuis les lignes détaillées et les routes observées :

| Route | n | F | AR | CP | CR | SQL générée | Erreur SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline RAG code final | 30 | 0.814048 | 0.626856 | 0.470324 | 0.283333 | 0 | 0 |
| Hybride · rag | 16 | 0.878472 | 0.808913 | 0.664844 | 0.427083 | 0 | 0 |
| Hybride · sql | 9 | 0.842593 | 0.677836 | 1.000000 | 0.287037 | 9 | 0 |
| Hybride · sql_fallback_rag | 5 | 1.000000 | 0.679355 | 0.240000 | 0.200000 | 5 | 1 |

![Moyennes des quatre métriques par route](scores_par_route_ragas.png)

Les tailles de groupes sont petites (n=5 pour `sql_fallback_rag`, n=9 pour `sql`); les moyennes par route ne sont donc pas des estimations stables et les groupes ne sont pas comparables sans tenir compte de la nature des questions. Les scores de la route hybride `rag` ne sont pas la même population que les 30 questions de la baseline RAG.

**Erreur SQL `ILIKE` — question sur le tir de Randle.** La question « Dans un commentaire sur le tir de Randle, quel pourcentage à trois points est mentionné ? » est classée `sql_fallback_rag`. La requête générée utilise `report_type ILIKE ... OR payload ILIKE ...`, opérateur non pris en charge par SQLite, et renvoie `OperationalError: near "ILIKE": syntax error`. Après fallback, la réponse ne trouve aucun pourcentage pertinent dans les contextes et mentionne le 50/35/92 de Jalen Brunson; la référence attend l’affirmation d’un commentateur selon laquelle Randle est à 45 % (33 % en carrière). Scores hybride F/AR/CP/CR = **1,000000 / 0,000000 / 0,000000 / 0,000000**. C’est à la fois un défaut de dialecte SQL, un routage de demande de commentaire vers SQL, et un fallback qui ne récupère pas la bonne preuve.

**Question améliorée selon les quatre scores — 3P% avec seuil.** « En exigeant au moins 100 tentatives (3PA), quel joueur a le meilleur pourcentage à trois points (3P%) dans l’Excel ? » passe de F/AR/CP/CR **0,000000 / 0,086863 / 0,000000 / 0,000000** (baseline) à **0,750000 / 0,697382 / 1,000000 / 0,500000** (hybride; route `sql`). Δ moyen non pondéré des quatre métriques **+0,715130**, le plus grand dans ce petit jeu apparié. Ce score agrégé descriptif n’est pas une métrique officielle et ne constitue pas à lui seul une validation de la réponse contre l’Excel.

**Question dégradée selon les quatre scores — Randle.** Pour la question citée ci-dessus, la baseline a F/AR/CP/CR **1,000000 / 0,916147 / 0,000000 / 0,000000** et l’hybride **1,000000 / 0,000000 / 0,000000 / 0,000000** (Δ moyen **−0,229037**). La référence permet de voir que les contextes et la réponse restent insuffisants dans les deux runs; le score d’answer relevancy de baseline n’était donc pas synonyme de justesse.

**Questions les plus améliorées/dégradées par métrique (appariement par question).** Les variations ci-dessous sont des deltas de scores, pas des changements certifiés d’exactitude.

| Métrique | Question la plus améliorée (Δ) | Question la plus dégradée (Δ) |
|---|---|---|
| Fidélité | Sans seuil de tentatives, quelle est la meilleure 3P% inscrite dans l'Excel et quels joueurs sont ex æquo ? (**+1.000000**) | Quelle équipe l'auteur du fil dit-il avoir trouvée impressionnante malgré un tir médiocre ? (**-0.500000**) |
| Pertinence réponse | Dans le débat audiences/marketing, un commentaire dit que les matchs sont quasi impossibles à regarder toute la saison: quelle conséquence il avance? (**+0.804041**) | Dans un commentaire sur le tir de Randle, quel pourcentage à trois points est mentionné ? (**-0.916147**) |
| Précision contexte | Quel joueur a le plus de rebonds totaux selon la colonne REB de l'Excel ? (**+1.000000**) | Quelle efficacité relative (rTS) le texte attribue-t-il à Reggie Miller pendant sa période 1991–2002 ? (**-0.500000**) |
| Rappel contexte | Pourquoi l'auteur du fil sur la finale potentielle juge-t-il étonnant que le duel soit traité de « snoozefest » ? (**+0.500000**) | Quels deux joueurs l'auteur cite-t-il comme duo d'ailiers du Magic ? (**-0.500000**) |


**Exemple de réponse narrative affectée par le mauvais chemin.** « Selon un commentaire, combien de fois les Timberwolves avaient-ils battu OKC cette saison-là ? » est routée `sql`; par rapport à la baseline, la pertinence passe de **0,900261** à **0,562278**, le rappel de **0,500000** à **0,000000** et la fidélité de **1,000000** à **0,500000**. Cela illustre la fragilité du signal lexical, bien que la question évoque un commentaire plutôt qu’un calcul tabulaire.

## 5. Analyse critique — limites, biais et risques

1. **Comparabilité de l’Étape 1.** Les scores Étape 1 proviennent du rapport historique, d’un protocole différent et d’un export antérieur. Les modèles, prompts, dépendances, index, cache, versions du juge RAGAS et conditions d’exécution ne sont pas attestés identiques. Les colonnes de comparaison historiques sont descriptives et ne permettent pas d’isoler causalement l’effet du nouveau code.
2. **Biais NL→SQL et intention de source.** Un routeur lexical peut confondre une question mentionnant un nombre/joueur avec une demande de statistique issue du classeur. Il peut envoyer en SQL une question portant explicitement sur un commentaire (« Randle », « combien de fois »), tandis qu’une question tabulaire pourrait manquer les mots-clés. La détection doit distinguer la provenance demandée (statistique Excel vs propos d’un auteur) et disposer d’une abstention/voie de clarification.
3. **Dialecte SQL et fallback.** L’erreur réellement observée est `ILIKE` (incompatible SQLite), sur une des cinq routes `sql_fallback_rag`; l’échec SQL n’a pas fait échouer le statut global et a produit une réponse RAG scorée. Tester les requêtes générées contre le dialecte réel, valider/préparer les requêtes, enregistrer résultat vide vs erreur, et faire un fallback explicite qui ne présente pas une réponse non étayée comme une réussite.
4. **Exactitude métier non déduite des scores.** RAGAS mesure des propriétés sémantiques liées à la question et au contexte, pas nécessairement l’égalité exacte d’un résultat SQL, l’application correcte d’un filtre ou la fidélité de citation. Ajouter des assertions déterministes sur valeurs/noms/agrégats et une revue humaine aveugle; les références d’opinions forum doivent préserver l’attribution (« le post affirme ») plutôt que valider l’opinion comme fait.
5. **Variance du juge LLM.** Une variation de l’ordre de **0,05** est une réserve plausible pour l’interprétation de scores LLM, mais **elle n’est pas estimée par ces CSV** : il n’y a qu’un score par question/run et aucun rerun du juge avec graine/modèle fixé ou juges indépendants. À titre de prudence, des écarts individuels inférieurs à environ 0,05 ne doivent pas être surinterprétés; même les deltas de moyennes demandent répétitions et intervalles d’incertitude avant une conclusion robuste.
6. **Taille et composition du test.** Trente questions et quatre catégories donnent des sous-groupes de 7 ou 8; les moyennes par route hybride sont encore plus petites (5–16). Ce jeu ne garantit ni robustesse aux paraphrases, ni couverture des saisons, égalités, données manquantes, filtres ou cas limites.
7. **Comparaison appariée, mais runs non contrôlés.** Les libellés des 30 questions se rejoignent; cependant, sans manifeste complet ni répétitions, les différences peuvent également refléter variabilité de génération/jugement, cache ou environnement. Un delta observé n’est pas un test statistique de significativité.
8. **Sécurité de requête et exploitation.** La lecture seule, validation SQL, LIMIT et authorizer décrits dans le code sont des protections utiles, à tester avec timeout/progress handler, allowlist de tables/colonnes, limites de complexité et requêtes adversariales. Mesurer latence p50/p95, coûts, quotas et retries; les exports ne contiennent pas ces informations.
9. **Corpus, schéma et OCR.** L’import Excel repose sur un mapping de colonnes/types; contrôler unités, saisons et rejets. Les questions forum dépendent de l’OCR et de la provenance; archiver extraits vérifiables et tester les noms/chiffres OCR. Les contextes métier/statistiques ne remplacent pas un corpus des discussions ciblées.
10. **Traçabilité.** Conserver, pour chaque run, hash des questions/références, code, dépendances, modèles/prompts/juge, index, DB, paramètres, cache, requête SQL, sortie et route. Cela permettra de distinguer amélioration du système et variabilité de jugement.

## 6. Recommandations et plan de mise en production

### Priorité 0 — consolider une comparaison reproductible
- Geler les 30 questions, catégories et références; joindre un manifeste de run avec versions/modèles/prompts/judge, cache, base, index et paramètres.
- Rejouer plusieurs fois les mêmes questions pour chaque mode; répéter aussi le scoring avec le juge fixé et/ou plusieurs évaluateurs. Calculer dispersion/intervalles, plutôt que conclure sur un seul run.
- Publier pour chaque observation route, SQL, erreur, lignes retournées, contexte, réponse, abstention, latence/coût et exactitude gold; comparer réponse tabulaire à des assertions métier exactes.

### Priorité 1 — fiabiliser le routage et la voie SQL
- Remplacer la détection uniquement lexicale par un routeur explicite et testable, qui prend en compte intention, source demandée et type de preuve; « commentaire/post indique » doit privilégier le RAG documentaire.
- Générer du SQLite valide (remplacer `ILIKE`, appliquer échappement et paramètres), vérifier le schéma et les colonnes autorisées, distinguer erreur SQL d’un résultat vide et tracer chaque fallback.
- Répondre par valeurs typées avec noms de colonnes, unités et filtres; créer des tests pour maxima, seuils, sommes, égalités, nulls et agrégations par équipe.

### Priorité 2 — renforcer RAG et garde-fous
- Compléter/contrôler le corpus de discussions Reddit, améliorer OCR et métadonnées page/commentaire; évaluer recall/precision de récupération sur des passages annotés.
- Comparer recherche dense et hybride BM25+dense, reranking et filtres de provenance. Maintenir une abstention explicite quand la preuve manque; ne pas confondre absence de contexte et réponse négative factuelle.
- Tester validation SQL, lecture seule, timeouts, LIMIT, allowlist, prompt injection et conditions d’erreur en CI.

### Priorité 3 — gouvernance et mise en production
- Exiger un jeu de validation plus représentatif et équilibré, seuils d’exactitude métier, réussite des tests SQL/sécurité et revue humaine avant déploiement.
- Mesurer latence/coût/quotas; tracer les versions, hashes et taux d’erreur; configurer le rollback.
- Reprendre les réserves de sécurité Étape 1 concernant `ssl_bypass.py`/vérification TLS et supprimer tout contournement global en production; corriger la chaîne de certificats.

## 7. Conclusion

Sur les deux nouveaux runs appariés, l’hybride dépasse la baseline RAG code final sur les quatre moyennes RAGAS (**+0,073915 F, +0,121141 AR, +0,224259 CP, +0,063889 CR**). La distribution des routes confirme une réelle participation SQL dans 9 observations et cinq fallback RAG, contrairement au run baseline entièrement RAG. Un défaut concret de dialecte (`ILIKE`) a été observé, et le routage a également envoyé des questions de commentaire vers SQL. Les gains, particulièrement sur la catégorie numérique, sont prometteurs mais ne certifient pas l’exactitude métier ni la robustesse. L’étape 1 historique reste un repère à protocole distinct. Répétitions contrôlées, assertions de vérité terrain, vérification du routage et validation humaine restent nécessaires avant toute conclusion de mise en production.

## Annexe A — conventions et limites des chiffres

- Étape 1 historique : moyennes globales et catégories transcrites du `RAPPORT_ETAPE_1_AUDIT_RAG.md`; le rapport historique indique n=30 et aucun NaN métrique. Les valeurs de médiane historiques sont reprises du même rapport.
- Baseline RAG code final : calculée depuis `baseline_ragas_scores.csv` (30 lignes); moyenne arithmétique des lignes, par catégorie et par route.
- Hybride SQL+RAG : calculé depuis `ragas_scores.csv` (30 lignes); même traitement. Les CSV agrégés par catégorie concordent avec les valeurs calculées depuis les lignes détaillées aux décimales exportées.
- Δ hybride−baseline est une différence de moyennes pour les deux nouveaux runs appariés sur les libellés de question; Δ baseline−Étape 1 est une référence descriptive seulement, car le protocole historique est différent.
- Les scores sont rapportés à six décimales. Les écarts observés ne sont pas des tests de significativité; la variabilité du juge d’environ 0,05 est mentionnée comme réserve, non comme statistique calculée sur ces exports.
- Le CSV comparatif regroupe les lignes globales, par catégorie et par route; les valeurs historiques non disponibles par route sont laissées vides.
