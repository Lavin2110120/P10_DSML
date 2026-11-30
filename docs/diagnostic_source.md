# Diagnostic du classeur et des fichiers d’origine

## Fichiers Python et SQL d’origine

- `load_excel_to_db.py` : charge les feuilles via pandas, normalise les noms, valide au moyen de Pydantic généré par introspection DB puis insère ligne par ligne avec PostgreSQL `ON CONFLICT DO NOTHING`. Défauts : DATABASE_URL et Excel exigés même pour lister, option `--list-sheets` implicite, chemin Excel sans valeur portable par défaut, mapping statique vers feuilles absentes (`Joueurs`, `Matchs`, `Stats`, `Rapports`), aucune ingestion d’`Equipe`/`Données NBA`, colonnes ignorées silencieusement, lignes invalides peu détaillées, nombre annoncé comme inséré même si conflit, dépendance à une DB active pour les modèles et absence de matérialisation des relations joueur/saison.
- `nba_db_createdb.sql` : crée le schéma et 6 tables (`teams`, `seasons`, `players`, `matches`, `stats`, `reports`) avec contraintes et quelques index. Défauts : les CREATE TABLE n’étaient pas idempotents ; structure non alignée au classeur : deux seules feuilles exploitables sont `Equipe` et `Données NBA`; lignes joueur/stat mélangées, clé de saison et identifiants absents; `points` commentaire indique métrique PTS mais fichier source contient statistiques agrégées; « 15:00 » est mal interprété/à clarifier; rapports dérivés, matches et conférence ne sont pas dans la source.

## Profil feuille par feuille

Les types ci-dessous sont ceux de pandas, après choix de la ligne d’en-tête pertinente : pour `Données NBA`, la vraie ligne de titres est la deuxième ligne Excel. Les huit colonnes vides terminales sont conservées dans le profil brut mais écartées par l’ingestion. Exemples au plus cinq par colonne.

### Données NBA — 569 lignes, 53 colonnes

| Colonne | dtype | NaN % | Exemples (max. 5) |
|---|---|---:|---|
| Player | object | 0.00% | Shai Gilgeous-Alexander, Anthony Edwards, Nikola Jokić, Giannis Antetokounmpo, Jayson Tatum |
| Team | object | 0.00% | OKC, MIN, DEN, MIL, BOS |
| Age | int64 | 0.00% | 26, 23, 30, 30, 27 |
| GP | int64 | 0.00% | 76, 79, 70, 67, 72 |
| W | int64 | 0.00% | 63, 48, 46, 40, 53 |
| L | int64 | 0.00% | 13, 31, 24, 27, 19 |
| Min | float64 | 0.00% | 34.2, 36.3, 36.7, 34.2, 36.4 |
| PTS | int64 | 0.00% | 2485, 2180, 2072, 2037, 1930 |
| FGM | int64 | 0.00% | 859, 719, 784, 791, 662 |
| FGA | int64 | 0.00% | 1657, 1612, 1365, 1320, 1462 |
| FG% | float64 | 0.00% | 51.9, 44.7, 57.6, 60.1, 45.2 |
| 15:00:00 | int64 | 0.00% | 160, 324, 140, 13, 252 |
| 3PA | int64 | 0.00% | 433, 814, 329, 60, 727 |
| 3P% | float64 | 0.00% | 37.5, 39.5, 41.7, 22.2, 34.3 |
| FTM | int64 | 0.00% | 600, 419, 364, 436, 360 |
| FTA | int64 | 0.00% | 669, 498, 448, 710, 439 |
| FT% | float64 | 0.00% | 89.8, 83.7, 80.0, 61.7, 81.4 |
| OREB | int64 | 0.00% | 68, 63, 203, 147, 50 |
| DREB | int64 | 0.00% | 312, 387, 693, 650, 576 |
| REB | int64 | 0.00% | 380, 450, 889, 797, 626 |
| AST | int64 | 0.00% | 486, 356, 714, 436, 432 |
| TOV | int64 | 0.00% | 182, 253, 231, 208, 209 |
| STL | int64 | 0.00% | 129, 95, 126, 60, 79 |
| BLK | int64 | 0.00% | 76, 47, 42, 80, 36 |
| PF | int64 | 0.00% | 167, 150, 161, 154, 158 |
| FP | int64 | 0.00% | 4112, 3429, 4501, 3846, 3456 |
| DD2 | int64 | 0.00% | 6, 7, 59, 55, 31 |
| TD3 | int64 | 0.00% | 0, 0, 34, 11, 2 |
| +/- | float64 | 0.00% | 12.1, 3.7, 8.5, 5.0, 7.4 |
| OFFRTG | float64 | 0.00% | 122.4, 116.2, 125.6, 118.9, 119.6 |
| DEFRTG | float64 | 0.00% | 105.7, 111.4, 115.1, 111.7, 109.8 |
| NETRTG | float64 | 0.00% | 16.7, 4.8, 10.5, 7.2, 9.8 |
| AST% | float64 | 0.00% | 29.9, 20.9, 39.8, 33.9, 26.6 |
| AST/TO | float64 | 0.00% | 2.66, 1.44, 3.11, 2.1, 2.6 |
| AST RATIO | float64 | 0.00% | 18.7, 14.8, 28.7, 19.2, 18.9 |
| OREB% | float64 | 0.00% | 2.5, 2.1, 8.3, 6.7, 1.7 |
| DREB% | float64 | 0.00% | 11.2, 13.1, 25.2, 26.6, 20.6 |
| REB% | float64 | 0.00% | 6.9, 7.7, 17.3, 17.2, 11.2 |
| TO RATIO | float64 | 0.00% | 7.0, 10.3, 9.2, 9.1, 9.2 |
| EFG% | float64 | 0.00% | 56.9, 54.7, 62.7, 60.7, 53.7 |
| TS% | float64 | 0.00% | 63.7, 59.5, 66.3, 62.5, 58.2 |
| USG% | float64 | 0.00% | 33.6, 30.7, 28.5, 34.6, 30.1 |
| PACE | float64 | 0.00% | 101.91, 98.27, 101.99, 100.18, 98.14 |
| PIE | float64 | 0.00% | 19.9, 14.0, 20.6, 21.0, 15.8 |
| POSS | int64 | 0.00% | 5514, 5883, 5471, 4772, 5368 |
| Unnamed: 45 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 46 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 47 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 48 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 49 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 50 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 51 (colonne vide de remplissage) | float64 | 100.00% | — |
| Unnamed: 52 (colonne vide de remplissage) | float64 | 100.00% | — |

Clés candidates : `Player` 0 NULL, 0 doublon(s); `Team` correspond à la FK d’équipe et référence 30 codes. Clé composée Player+Team : 0 doublon(s).

### Analyse — 130 lignes, 8 colonnes

| Colonne | dtype | NaN % | Exemples (max. 5) |
|---|---|---:|---|
| Analyse de la saison de NBA | object | 61.54% | Code, MIA, OKC, LAC, BKN |
| Unnamed: 1 | object | 63.85% | Nom complet de l'équipe, Miami Heat, Oklahoma City Thunder, Los Angeles Clippers, Brooklyn Nets |
| Unnamed: 2 | object | 63.85% | Nombre de joueur par équipe, 19, 18, 17, 20 |
| Unnamed: 3 | object | 63.85% | Nombre de point total par équipe, 9828, 9880, 9050, 7999 |
| Unnamed: 4 | object | 87.69% | Pourcentage de réussite aux tirs à 3 points, 37.5, 39.5, 41.7, 22.2 |
| Unnamed: 5 | object | 87.69% | Pourcentage de réussite aux lancers francs, 89.8, 83.7, 80, 61.7 |
| Unnamed: 6 | object | 87.69% | Rebonds offensifs, 68, 63, 203, 147 |
| Unnamed: 7 | object | 87.69% | Estimation de l’impact du joueur, 19.9, 14, 20.6, 21 |

Feuille de résultats avec sections et blocs différents ; profil NaN par colonne reflète les espaces entre blocs. Pas une source de faits atomiques pour les tables transactionnelles.

### Analyse Vide — 130 lignes, 8 colonnes

| Colonne | dtype | NaN % | Exemples (max. 5) |
|---|---|---:|---|
| Analyse de la saison de NBA | object | 73.08% | Code, MIA, OKC, LAC, BKN |
| Unnamed: 1 | object | 98.46% | Nom complet de l'équipe, Nombre de point total |
| Unnamed: 2 | object | 98.46% | Nombre de joueur par équipe, FGM |
| Unnamed: 3 | object | 98.46% | Nombre de point total par équipe, Pourcentage de tirs réussis |
| Unnamed: 4 | object | 99.23% | Pourcentage de réussite aux tirs à 3 points |
| Unnamed: 5 | object | 99.23% | Pourcentage de réussite aux lancers francs |
| Unnamed: 6 | object | 99.23% | Rebonds offensifs |
| Unnamed: 7 | object | 99.23% | Estimation de l’impact du joueur |

Feuille de gabarit partiellement vide, non ingérée.

### Equipe — 30 lignes, 2 colonnes

| Colonne | dtype | NaN % | Exemples (max. 5) |
|---|---|---:|---|
| Code | object | 0.00% | ATL, BKN, BOS, CHA, CHI |
| Nom complet de l'équipe | object | 0.00% | Atlanta Hawks, Brooklyn Nets, Boston Celtics, Charlotte Hornets, Chicago Bulls |

Clé candidate `Code` : 0 NULL, 0 doublon(s); noms d’équipe dupliqués : 0.

### Dictionnaire des données — 45 lignes, 2 colonnes

| Colonne | dtype | NaN % | Exemples (max. 5) |
|---|---|---:|---|
| Dictionnaire des données | object | 0.00% | Player, Team, Age, GP, W |
| Unnamed: 1 | object | 0.00% | Nom du joueur, Équipe du joueur (code à 3 lettres), Âge du joueur, Nombre de matchs joués (Games Played), Nombre de victoires de l'équipe lors des matc |

Métadonnées descriptives et non données NBA transactionnelles.

## Résultats clés de cohérence

- `Equipe` : 30 lignes, codes uniques ; `Données NBA` : 569 joueurs-lignes et aucun doublon de joueur ou de paire joueur-équipe.
- 0 valeur `Team` de `Données NBA` absente de la liste `Equipe` dans ce classeur ; pas d’orphelin FK connu.
- Pas de dates ni de booléens dans les feuilles transactionnelles.
- `Données NBA` possède 45 champs utiles de stats, tous sans NaN dans ces 569 enregistrements ; huit colonnes terminales vides. La colonne source « 15:00 » apparaît comme type heure Excel et est traduite en `min_after_15` ; source/dictionnaire décrit des minutes après 15:00, unité et sens devant être confirmés.
- Le classeur ne donne ni identifiant `player_id`, ni `season_id`, ni libellé de saison, ni `match_date`, domicile/extérieur, scores, conférence ou clé de match. Le schéma est donc conservé comme référentiel plus large; ces champs ne peuvent pas être inventés. La valeur saison par défaut d’ingestion est `NBA_SEASON=2024-25`, ajustable.
