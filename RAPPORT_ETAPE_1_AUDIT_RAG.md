# Rapport d’Audit et d’Évaluation — Étape 1 (Baseline RAG)

**Projet :** SportSee P10 — assistant documentaire NBA  
**Périmètre :** prototype RAG sans SQL Tool intégré au parcours d’évaluation  
**Date de référence des fichiers transmis :** 2 décembre 2026  
**Statut du rapport :** première partie du *Rapport de mise en place et d’évaluation du système RAG*, destinée à être complétée aux étapes 2 et 3.

> **Conclusion principale.** L’export complet scoré disponible (`ragas_scores(1).csv`) contient 30 questions, toutes marquées `ok` et sans valeur manquante pour les quatre métriques. Les moyennes sont : fidélité 0,9308, pertinence de réponse 0,2324, précision contextuelle 0,0167 et rappel contextuel 0,0000. Ces valeurs mettent en évidence une génération souvent prudente, mais une récupération de contexte très faible au regard des références. Les 30 questions scorées et les quatre catégories concordent avec `questions_metier.csv` et `ragas_scores_par_categorie.csv`.
>
> **Réserve de traçabilité importante.** Le fichier principal explicitement nommé `ragas_scores.csv` est un autre export, limité à cinq questions simples : trois statuts `ok`, deux `error`, et plusieurs métriques `NaN`. Il expose deux échecs HTTP 503 de génération Gemini. Il ne doit pas être confondu avec l’export complet suffixé `(1)`. Les résultats quantitatifs de ce rapport s’appuient sur l’export complet; l’export principal est décrit distinctement ci-dessous.

## 1. Résumé exécutif et objectifs

L’étape 1 établit une baseline reproductible pour le prototype RAG documentaire de SportSee : lire des sources NBA, retrouver des passages via embeddings/FAISS, produire une réponse Gemini et la confronter aux références à l’aide de RAGAS. Le jeu de questions vise des cas simples, complexes, bruités et hors-périmètre/numériques.

Le constat est net : la moyenne de **faithfulness** est haute (0,9308), avec une médiane de 1,0, mais **answer relevancy** est faible (0,2324; médiane 0), la **context precision** est quasi nulle (0,0167; médiane 0) et le **context recall** est nul (0; médiane 0). Les contextes RAG inspectés montrent un décalage de corpus : questions sur des commentaires Reddit / discussions NBA obtiennent principalement des lignes tabulaires Excel, le dictionnaire de données ou des listes d’équipes. Pour les questions numériques, certains résultats contiennent des tableaux mais le contexte top-k est fragmentaire et la réponse peut extrapoler ou ambiguïser des colonnes.

La fidélité élevée ne signifie donc pas ici que les bonnes informations ont été récupérées. Plusieurs réponses disent explicitement que le contexte ne permet pas de répondre; une réponse fidèle à un mauvais contexte ou une abstention peut obtenir une fidélité haute tout en échouant à répondre à la question. Les métriques de retrieval et la pertinence des réponses sont plus représentatives des limites observées dans cette baseline.

### Objectifs d’audit

1. Vérifier le volume, les statuts, les valeurs manquantes et les agrégats des exports RAGAS.
2. Contrôler la concordance entre les 30 questions métier, leurs catégories et le CSV agrégé.
3. Auditer les composants du prototype transmis : ingestion, contrats Pydantic, embeddings, index FAISS, génération Gemini, observabilité et sécurité réseau.
4. Illustrer quantitativement et qualitativement les défaillances du retrieval et du périmètre documentaire.
5. Définir les actions concrètes des étapes 2 (SQL/données structurées) et 3 (évaluation avant/après).

## 2. Périmètre des sources et traitement des exports

Les fichiers audités sont `ragas_scores.csv`, `ragas_scores_par_categorie.csv`, `questions_metier.csv`, `README.md`, `pyproject.toml`, `Makefile`, ainsi que les sources `config.py`, `data_loader.py`, `vector_store.py`, `structured_rag.py`, `observability.py`, `evaluate_ragas.py`, `ssl_bypass.py`, `models.py`, `indexer.py` et l’arborescence du dépôt. Un script Python d’inspection a lu les CSV avec pandas, calculé statut/NaN/moyennes/médianes et examiné la cohérence des agrégats.

| Fichier | Lignes | Statut / couverture | Utilisation dans ce rapport |
|---|---:|---|---|
| `questions_metier.csv` | 30 | 30 questions | Répartition du jeu de test |
| `ragas_scores(1).csv` | 30 | 30 `ok`; 0 NaN pour chacune des 4 métriques | Export complet retenu comme baseline chiffrée |
| `ragas_scores_par_categorie.csv` | 4 | 4 catégories agrégées | Recoupement des moyennes par catégorie |
| `ragas_scores.csv` | 5 | 3 `ok`, 2 `error`; NaN présents | Export partiel/relance distinct, non combiné au précédent |

Le fichier suffixed `(1)` est bien présent dans les sources, même s’il ne figurait pas dans la liste initiale des noms demandés; il contient le seul résultat complet scoré pour les 30 questions. Le CSV agrégé est exactement cohérent avec les moyennes de cet export complet, aux arrondis CSV près. Les lignes des deux exports de scores ne sont **pas** fusionnées : elles couvrent des occurrences et états d’exécution différents et une fusion introduirait des doublons non justifiés.

## 3. Audit de l’architecture et du prototype stabilisé

### 3.1 Environnement et dépendances

`pyproject.toml` déclare Python `>=3.10`, le paquet `sportsee-rag` version `0.1.0` et les dépendances principales : Streamlit, LangChain, FAISS CPU, PyPDF2/PyMuPDF, pandas, openpyxl, NumPy, RAGAS `0.2.15`, datasets, Pydantic v2, `pydantic-ai`, Logfire, `google-genai`, `google-generativeai` et intégration LangChain-Google. Les extras `dev` ajoutent pytest, couverture et outils de style/typage; l’extra `db` est prévu pour le chemin Excel/SQLite.

Le `Makefile` propose installation, ingestion/indexation, tests, évaluation RAGAS et interface Streamlit. Certaines commandes concernent les étapes de données/SQL et ne signifient pas que SQL participe aux métriques de baseline. `make evaluate` appelle `src.evaluation.evaluate_ragas`; `make app` exécute `app/GeminiChat.py`.

### 3.2 Ingestion, normalisation et contrats Pydantic

`data_loader.py` prend en charge `.txt`, `.pdf` et `.xlsx` sous le répertoire brut. Le PDF est extrait page par page par PyMuPDF, avec tentative OCR si l’extraction texte ne donne rien et si les dépendances OCR sont accessibles. Les classeurs sont convertis feuille par feuille, une ligne à la fois, sous forme de champs nommés et de valeurs textuelles. Les fichiers produits comportent source, page et métadonnées.

Le texte est normalisé (espaces, caractères de contrôle, lignes), les petits extraits d’une même source peuvent être regroupés, les documents/chunks identiques sont éliminés par empreinte SHA-256 et la taille de chunk est bornée par `CHUNK_SIZE=3000` caractères avec chevauchement `CHUNK_OVERLAP=300` par défaut. Les limites de phrases ou de mots sont privilégiées près de la borne. Les paramètres restent configurables; ils sont en **caractères**, non en tokens.

`models.py` définit des modèles Pydantic v2 : `Document`, `Chunk` et `RAGAnswer`. Les contrats conservent des alias historiques de contenu, vérifient notamment texte non vide et métadonnées source/page, et définissent les règles de cohérence des sources et de l’abstention. L’indexeur revalide les entrées avant indexation.

### 3.3 Embeddings, FAISS et retrieval

`config.py` charge `.env` et fixe, entre autres, Gemini génération/judge à `gemini-3.5-flash-lite` par défaut, le modèle d’embedding Gemini à `gemini-embedding-001` avec dimension configurée 3072, le fournisseur Gemini par défaut, top-k à 3 et les chemins de données/index. Il autorise aussi l’embedding local E5 (`intfloat/multilingual-e5-base`, dimension 768). Le nom et la dimension doivent rester cohérents avec l’index déjà enregistré.

`vector_store.py` normalise les vecteurs et crée un `faiss.IndexFlatIP` en produit scalaire sur embeddings normalisés. Le code enregistre l’index binaire et un fichier JSON de documents/métadonnées, conserve un cache local d’embeddings et contrôle le modèle et la dimension au chargement. `search()` récupère les `top_k` chunks les plus proches (3 par défaut). Il s’agit d’une recherche vectorielle dense; les sources livrées ne démontrent pas que BM25 ou un reranker participe au chemin d’inférence analysé.

Les exemples exportés montrent que la recherche sélectionne des chunks dont les tokens/entités se recoupent avec la question, sans préserver toujours la nature de la preuve demandée. Une question sur l’avis d’un auteur concernant Orlando Magic peut remonter une liste d’équipes (« Orlando Magic ») ou des statistiques de Franz Wagner/Paolo Banchero, ce qui n’apporte ni l’opinion ni le passage Reddit attendu.

### 3.4 Génération, Pydantic AI et client Gemini

`structured_rag.py` impose une réponse française concise, basée sur le contexte et sans faits inventés; si le contexte est insuffisant, le modèle doit le signaler. La réponse peut être validée en `RAGAnswer` avec les chunks source, `grounded` et `abstained`. Dans `evaluate_ragas.py`, la génération typée Pydantic AI est activée par défaut (`RAG_EVAL_PYDANTIC_AI`, sauf valeur explicitement désactivante); l’agent retourne réponse et sources, avec repli possible sur le client Gemini si la création échoue. L’application Streamlit utilise également le client Gemini et l’affichage de sources.

Les valeurs de configuration ne prouvent pas le modèle réellement utilisé pour chaque export. Le petit `ragas_scores.csv` porte dans ses erreurs un appel HTTP 503 au modèle `gemini-3.1-flash-lite`, alors que le `config.py` fourni par défaut indique `gemini-3.5-flash-lite`. Cet écart entre exécution et configuration renforce le besoin d’attacher aux résultats le manifeste de run exact (variables d’environnement effectives, versions, modèle et index).

### 3.5 Logfire et traces

`observability.py` configure Logfire une fois, tente l’envoi si un token existe (`send_to_logfire="if-token-present"`) et ne fait pas échouer le pipeline si le SDK ou la configuration échoue. Les spans couvrent notamment chargement, découpage, embeddings, recherche et génération/évaluation, avec intention de ne pas tracer le texte des questions dans les attributs. Une instrumentation présente ne prouve pas que le run ayant produit le CSV avait un token ou des traces persistées.

### 3.6 Note de sécurité TLS

Le fichier `ssl_bypass.py` est toujours présent et actif : il désactive la vérification des certificats TLS de façon globale pour plusieurs couches clientes, modifie les variables d’environnement et filtre certains avertissements. `config.py` appelle cette politique au chargement et définit `DISABLE_SSL_VERIFY=True`. C’est un risque majeur : possibilité d’interception ou d’usurpation des échanges, notamment des appels Gemini et de tout trafic touché par ces patchs. À réserver à un environnement de test approuvé; avant une mise en service, enlever le bypass et installer/régler correctement la chaîne CA/certificats. Ne jamais compenser un problème de certificat par une désactivation globale en production.

## 4. Méthodologie d’évaluation

### 4.1 Jeu de test

`questions_metier.csv` comporte 30 questions, une colonne `ground_truth_expected` et une catégorie. La distribution est :

| Catégorie | Questions | Intention générale |
|---|---:|---|
| `simple` | 7 | Questions factuelles associées au corpus métier |
| `complexe` | 7 | Plusieurs éléments, interprétation ou combinaison de signaux |
| `bruitée` | 8 | Formulation familière/paraphrasée ou bruit de formulation |
| `hors-périmètre/numérique` | 8 | Demandes numériques/tabulaires ou hors du périmètre d’une recherche documentaire textuelle |
| **Total** | **30** | |

Cette composition permet de vérifier que les gains ne se limitent pas à une catégorie. Les références attendues comportent parfois une provenance textuelle et une formulation explicative; leur exactitude et leur adéquation à l’export source restent à revalider avant les comparaisons futures.

### 4.2 Métriques

Le script d’évaluation utilise quatre métriques RAGAS :

- **Faithfulness** : adéquation des affirmations de la réponse aux contextes fournis; ce n’est pas une mesure autonome d’exactitude par rapport au monde réel.
- **Answer relevancy** : pertinence de la réponse vis-à-vis de la question.
- **Context precision** : qualité/pertinence du classement des contextes récupérés par rapport à la réponse de référence.
- **Context recall** : couverture de l’information attendue par les contextes retrouvés, évaluée par rapport à la référence.

Les notes sont comprises entre 0 et 1. `context_recall` exige une référence; l’implémentation laisse une cellule NaN si aucune référence n’est fournie. Les métriques RAGAS peuvent aussi dépendre du modèle juge, des embeddings et des versions. Les valeurs de ce rapport sont des agrégats tels qu’exportés; la forte fidélité peut ici refléter l’abstention correcte face à un contexte inadéquat.

### 4.3 Conditions d’exécution observables

`evaluate_ragas.py` charge les références/catégories, interroge le store FAISS avec `SEARCH_K`, produit des réponses via Pydantic AI ou repli Gemini, puis appelle RAGAS et écrit les résultats. Le script inclut cache, reprise, limitation de débit, retries sur quota et traitement des erreurs par question. Les fichiers fournis n’incluent pas un manifeste d’exécution indiquant avec certitude date/heure du run des 30 lignes, version installée réellement, fournisseur/model embedding effectivement actif, contenu précis de l’index, valeur d’environnement effective des modèles, paramètres non par défaut ou usage du cache. Par conséquent, les chiffres sont la baseline observée des exports reçus, pas une reproduction bit-à-bit du run.

## 5. Résultats quantitatifs

### 5.1 Résultats globaux — export complet de 30 questions

| Métrique | Moyenne | Médiane | Cellules NaN | Lecture immédiate |
|---|---:|---:|---:|---|
| Faithfulness | **0,930833** | **1,000000** | 0 / 30 | Les réponses évaluées sont généralement cohérentes avec les contextes reçus; ne prouve pas que ces contextes répondent au besoin. |
| Answer relevancy | **0,232375** | **0,000000** | 0 / 30 | Faible pertinence moyenne; médiane nulle. |
| Context precision | **0,016667** | **0,000000** | 0 / 30 | Presque aucun contexte récupéré n’est jugé utile/ranké correctement en moyenne. |
| Context recall | **0,000000** | **0,000000** | 0 / 30 | Les contextes fournis ne couvrent pas les éléments de référence selon la métrique. |
| **Statut des réponses** | **30 `ok` / 30** | — | — | Génération complète dans cet export; « ok » décrit le statut technique, non la qualité sémantique. |

La médiane de faithfulness à 1,0 coexiste avec une médiane de pertinence de réponse à 0,0 et des médianes de récupération nulles. C’est compatible avec des réponses d’abstention : elles n’inventent pas à partir des mauvais contextes, mais ne répondent pas à l’intention métier.

### 5.2 Comparaison par catégorie

| Catégorie | N | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---:|---:|---:|---:|---:|
| `simple` | 7 | 0,857143 | 0,000000 | 0,000000 | 0,000000 |
| `complexe` | 7 | 0,928571 | 0,117950 | 0,000000 | 0,000000 |
| `bruitée` | 8 | 0,968750 | 0,000000 | 0,062500 | 0,000000 |
| `hors-périmètre/numérique` | 8 | 0,959375 | 0,768200 | 0,000000 | 0,000000 |

Les moyennes du tableau concordent avec `ragas_scores_par_categorie.csv`. La catégorie numérique a la meilleure pertinence moyenne (0,7682) et une fidélité de 0,9594, probablement parce que plusieurs questions sur les tableaux ont obtenu des réponses apparemment pertinentes. Néanmoins, la précision et le rappel contextuels restent nuls : cet apparent succès de surface n’est pas une preuve de retrieval complet ou de calcul fiable. La catégorie simple a une fidélité moyenne de 0,8571, mais les trois autres métriques à zéro. La catégorie bruitée a la seule précision non nulle, 0,0625, faible et accompagnée d’un rappel nul.

### 5.3 Export principal de cinq questions — séparé

`ragas_scores.csv`, sans suffixe, possède 5 lignes de catégorie `simple` : 3 `ok`, 2 `error`. Les comptes NaN sont de 2 pour `faithfulness`, 2 pour `answer_relevancy`, 3 pour `context_precision`, et 2 pour `context_recall`. Ses moyennes Pandas (les NaN étant exclus) sont respectivement 1,0, 0,0, 0,0, 0,0; la précision contextuelle ne repose que sur **deux** valeurs non manquantes. Ces moyennes d’un export partiel avec erreurs ne sont pas la baseline retenue. Les deux erreurs sont des réponses indisponibles avec contextes vides, associées à `ModelHTTPError` 503 (« high demand ») pour `gemini-3.1-flash-lite`. L’export complet de 30 lignes, sans suffixe et suffixé n’étant pas identiques, devrait être renommé/archivé avec un identifiant de run pour éviter toute ambiguïté.

## 6. Analyse qualitative des causes racines

### Exemple 1 — question simple sur une discussion Reddit : Orlando Magic

- **Question :** « Quelle équipe l’auteur du fil dit-il avoir trouvée impressionnante malgré un tir médiocre ? »
- **Référence attendue :** l’auteur dit que « the Magic » a poussé les champions en titre dans leurs retranchements malgré une adresse médiocre.
- **Contexte top-k observé dans l’export complet :** lignes d’analyse de saison/tableaux d’équipes et éléments « Unnamed » issus d’Excel; pas le texte du commentaire Reddit cité dans la référence.
- **Réponse :** « Les contextes fournis ne contiennent aucune information permettant de savoir quelle équipe… »
- **Scores (F / AR / CP / CR) :** **1,00 / 0,00 / 0,00 / 0,00**.
- **Diagnostic :** abstention fidèle à la preuve disponible, mais défaut de corpus/récupération. Le score de fidélité ne pénalise pas l’absence de la preuve attendue.

### Exemple 2 — formulation bruitée et entité correcte, preuve incorrecte

- **Question :** « Je retrouve plus le fil: c’était quoi déjà l’équipe “magic” que l’auteur trouvait impressionnante, même avec des tirs pas terribles? »
- **Contexte récupéré :** dictionnaire/liste des noms d’équipes, mentionnant `ORL | Orlando Magic`; aucune assertion de l’auteur, ni commentaire sur des tirs.
- **Réponse :** « …il n’y a aucune information concernant une équipe “magic” que l’auteur trouvait impressionnante malgré des tirs pas terribles. »
- **Scores :** **1,00 / 0,00 / 0,50 / 0,00**.
- **Diagnostic :** la proximité lexicale permet de retrouver Orlando Magic mais pas la relation sémantique et l’énoncé demandés. Le contexte inclut une entité pertinente, d’où précision partielle non nulle, mais il ne couvre pas la référence; rappel nul.

### Exemple 3 — requête complexe sur l’attaque et la défense de Randle

- **Question :** « Comment les commentaires décrivent-ils à la fois l’attaque et la défense de Randle ? »
- **Contexte récupéré :** ligne statistique structurée de Julius Randle (MIN), notamment des valeurs 115 et 111,6 correspondant aux ratings offensif/défensif dans la ligne exportée; pas de commentaires textuels.
- **Réponse :** l’assistant précise qu’aucun commentaire textuel n’est fourni, mais mentionne les ratings offensif 115 et défensif 111,6.
- **Scores :** **0,75 / 0,825651 / 0,00 / 0,00**.
- **Diagnostic :** réponse assez pertinente dans la forme et ancrée aux valeurs récupérées, mais la question porte sur des commentaires et pas sur les statistiques. Le système mélange la preuve numérique disponible et l’intention textuelle attendue.

### Exemple 4 — question numérique/tableur et ambiguïté de résultat

- **Question :** « Dans le classeur Excel, qui est deuxième au total de points, avec combien ? »
- **Contexte récupéré :** lignes de joueurs brutes au format `1: nom | 2: code équipe | … | 8: … | … | 26: …`, sans libellés de colonne explicitement attachés à chaque champ dans les extraits top-k.
- **Réponse :** Tyler Herro est proposé avec « 1840 points (ou 3018 selon la métrique) », puis le modèle sélectionne 1840 comme interprétation du champ points.
- **Scores :** **0,80 / 0,681552 / 0,00 / 0,00**.
- **Diagnostic :** la réponse reconnaît l’ambiguïté mais émet deux valeurs et choisit l’une sans preuve suffisante dans le contexte. La préparation en ligne/texte et l’absence d’en-têtes métier dans le chunk rendent le classement et l’agrégation fragile; cette demande relève d’un calcul déterministe/SQL.

### Synthèse des causes

1. **Décalage entre questions et corpus.** Des références renvoient à des discussions/commentaires et des documents OCR Reddit, alors que les contextes observés proviennent souvent des tableaux NBA/Excel, listes d’équipes ou dictionnaires. La source cible peut être absente du corpus indexé, ou mal sélectionnée.
2. **Passage tabulaire aplati.** La conversion Excel en chaînes `colonne: valeur` convient à la sérialisation mais le tableau top-k exporté présente souvent des rangs numérotés, des valeurs sans noms de colonnes, ou de très longs chunks. Cela complique l’interprétation de statistiques, l’identification du champ `PTS` et le classement global.
3. **Top-k dense limité et sans reranking démontré.** La recherche vectorielle récupère des entités pertinentes, mais pas forcément la relation, la période, le discours ou le type de preuve visé. Avec `top_k=3`, une pertinence partielle peut évincer le passage décisif.
4. **Abstention comme source de scores dissociés.** La consigne de ne pas inventer encourage une abstention adaptée, générant une fidélité élevée, alors que la réponse reste hors cible et le recall nul.
5. **Fragilité d’exécution/traçabilité.** Les 503 du fichier partiel montrent une disponibilité de modèle qui varie; absence de manifeste du run, changement apparent du modèle entre config et erreur, et fichiers homonymes rendent les comparaisons incertaines.

## 7. Limites de l’audit

- Les CSV décrivent les sorties enregistrées, mais les sources livrées ne permettent pas d’inspecter le contenu exact de l’index FAISS ou la liste intégrale des documents sources indexés. Les analyses de contextes sont fondées sur les chaînes réellement exportées dans `contexts`.
- Les deux exports de score ne sont pas des versions identiques : un export complet de 30 lignes suffixé `(1)`, et un export de 5 lignes non suffixé. L’origine précise et la chronologie de ces deux runs ne sont pas établies par un manifeste fourni.
- Les valeurs par catégorie sont vérifiées arithmétiquement contre l’export complet, mais leur validité sémantique reste dépendante des références, du juge RAGAS et des modèles employés.
- Le rapport ne prétend pas que chaque réponse d’une catégorie est incorrecte ou que la moyenne de fidélité mesure la vérité métier. Il documente des scores calculés et des cas représentatifs.

## 8. Recommandations concrètes

### Étape 2 — SQL Tool, ingestion Excel et qualité du retrieval

1. **Modéliser les données tabulaires explicitement.** Définir noms métier, types, unités et dictionnaire de colonnes; conserver une table structurée plutôt que compter sur une paraphrase de lignes Excel en texte. Valider avec Pydantic et produire un rapport de lignes rejetées.
2. **Implémenter le SQL Tool avec des garde-fous.** Utiliser une base locale contrôlée (la configuration actuelle prévoit SQLite par défaut), requêtes read-only, allow-list de tables/colonnes, paramètres, plafond de lignes (`SQL_MAX_LIMIT` configuré à 100), validation syntaxique et journalisation. Les classements, filtres de tentatives et sommes doivent être déterministes, puis expliqués par le LLM sans recalcul libre.
3. **Router par intention et capacité.** Distinguer question documentaire (RAG), calcul tabulaire (SQL), question hybride, et requête hors corpus; expliciter l’abstention si la source manque. Éviter de répondre à une question sur un commentaire avec des statistiques uniquement parce que l’entité est retrouvée.
4. **Réparer la correspondance corpus/références.** Vérifier que les PDF/OCR ou transcriptions Reddit mentionnés par les questions sont effectivement ingérés, qu’ils figurent dans les métadonnées et que leur contenu est extractible. Vérifier par source, page, date et couverture d’entités avant de régler seulement les hyperparamètres du retrieval.
5. **Améliorer la recherche de passages.** Envisager une combinaison BM25+dense, filtres de métadonnées, normalisation linguistique, reranking, chunks adaptés au type de source et mesure de `Recall@k`/MRR/NDCG avec passages pertinents annotés. Pour Excel, attacher systématiquement les libellés de colonnes et privilégier un outil de calcul plutôt que le texte seul.
6. **Stabiliser les exécutions.** Exporter un manifeste dans chaque run : hash du jeu et de l’index/corpus, date, versions, modèles generation/judge/embeddings, dimensions, top-k, variables de configuration non secrètes, statut cache et compte d’erreurs. Utiliser des noms de sortie versionnés, éviter le suffixage `(1)` comme identifiant d’expérience.
7. **Supprimer le bypass TLS.** Corriger les certificats/CA et tester le client Gemini avec vérification activée avant toute utilisation hors sandbox.

### Étape 3 — comparaison Before/After

1. Geler `questions_metier.csv`, ses références et catégories, avec une version/hachage immuable; corriger les références erronées ou ambiguës avant le test comparatif et consigner toute modification.
2. Rejouer les mêmes questions sur le baseline RAG et sur le RAG+SQL, avec conditions fixées, cache désactivé ou explicitement tracé, paramètres documentés et erreurs conservées.
3. Comparer les scores globaux et par catégorie (moyenne, médiane, distribution, taux d’erreur et abstention) plutôt que seulement une note moyenne; inclure retrieval metrics et tests exacts pour requêtes SQL numériques.
4. Faire une revue humaine aveugle d’échantillons d’erreurs : pertinence de source, exactitude de valeur et qualité de citation. Ajouter cas de tests déterministes (seuil minimum de tentatives, joueur en tête, égalités, calculs rebonds) et contrôles de régression.
5. Présenter un tableau Before/After avec intervalles/dispersion lorsque l’échantillon le justifie et expliquer les cas non comparables. Ne pas attribuer toute amélioration au SQL si le corpus, les prompts, le modèle, le juge ou les références changent simultanément.

## 9. Conclusion — baseline et suite du rapport

L’étape 1 a produit une chaîne intégrée et testable — ingestion, validation de schéma, embeddings, persistance FAISS, récupération, génération Gemini, traces Logfire facultatives et évaluation RAGAS — mais la baseline indique que le maillon prioritaire est la **sélection/couverture de preuves**. La génération a souvent la prudence attendue, mais ne peut compenser un corpus incomplet ou des contextes tabulaires mal adaptés à la question. Les valeurs complètes établissent un point de départ utile à condition de conserver la séparation entre l’export complet et l’export partiel.

Ce document sert de section initiale au rapport final. Les étapes 2 et 3 devront compléter, sans réécrire a posteriori la baseline, le schéma SQL, le routage, les résultats d’ingestion structurée et le tableau comparatif avant/après.
