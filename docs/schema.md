# Schéma NBA — P10_DSML

PostgreSQL, schéma `nba`. Le script `database/nba_db_createdb.sql` crée le schéma, six tables, contraintes, commentaires français et index de manière répétable (`CREATE ... IF NOT EXISTS`). Il ne migre pas les tables déjà créées avec une ancienne définition : pour une base de développement à remettre à zéro, supprimer explicitement le schéma avant réexécution.

## Tables et relations

| Table | Rôle, colonnes principales | Clés et contraintes |
|---|---|---|
| `teams` | Référentiel : `team_code CHAR(3)`, `team_name VARCHAR(80)`, `conference VARCHAR(10)` optionnelle | PK `team_code`, unique `team_name`, conférence Est/Ouest si renseignée |
| `seasons` | `season_id` identité, `label` (ex. `2024-25`), `season_type` par défaut `regular` | PK `season_id`, `label` unique |
| `players` | `player_id` identité, `name`, `team_code`, `age` | PK `player_id`, `name` unique, FK équipe, âge 18–50 si renseigné |
| `matches` | Match: `match_id`, `season_id`, `match_date`, `home_team`, `away_team`, scores optionnels | PK; FK saison et deux FK équipe; équipes différentes; unicité saison/date/domicile/extérieur; scores non négatifs |
| `stats` | Stats saisonnières `player_id`, `season_id`, métriques de matchs/tirs/rebonds/efficacité | PK `stat_id`; FK joueur (cascade suppression) et saison; paire joueur/saison unique; contraintes non négatives / taux de tir 0–100 là où spécifiées |
| `reports` | `report_id`, `season_id`, `report_type`, `generated_at`, `payload JSONB` | PK; FK saison; horodatage par défaut `now()` |

### Colonnes `stats`

`games_played`, `wins`, `losses`, `minutes`, `points`, `fgm`, `fga`, `fg_pct`, `min_after_15`, `tpa`, `tp_pct`, `ftm`, `fta`, `ft_pct`, `off_reb`, `def_reb`, `tot_reb`, `ast`, `turnovers`, `stl`, `blk`, `pf`, `fantasy_pts`, `double_doubles`, `triple_doubles`, `plus_minus`, `off_rating`, `def_rating`, `net_rating`, `ast_pct`, `ast_to`, `ast_ratio`, `off_reb_pct`, `def_reb_pct`, `tot_reb_pct`, `to_ratio`, `efg_pct`, `ts_pct`, `usg_pct`, `pace`, `pie`, `possessions`, outre `stat_id`, `player_id`, `season_id`.

Index explicites : `players(team_code)`, matchs par saison/date et par équipe domicile/extérieur, stats par saison et points décroissants, rapports par saison/type. PK/UNIQUE/FOREIGN KEY ont également leurs index de support PostgreSQL.

## Correspondance et intégration du classeur fourni

- `Equipe` → `nba.teams`: `Code` → `team_code`, `Nom complet de l'équipe` → `team_name`.
- `Données NBA` → `nba.players` et `nba.stats`: une ligne Excel porte ensemble identité du joueur (Player, Team, Age) et statistiques. Le chargeur résout/crée `player_id` et `season_id`, puis insère la ligne dans `stats`. Il n’y a pas de table `stats` d’origine dans le Excel, ni de clés joueur/saison fournies.
- Normalisation snake_case ASCII, puis correspondance dédiée : `Player` → `name`, `Team` → `team_code`, `GP` → `games_played`, `PTS` → `points`, `FG%` → `fg_pct`, `3PA` → `tpa`, `3P%` → `tp_pct`, `+/-` → `plus_minus`, `OFFRTG`/`DEFRTG`/`NETRTG` → ratings, `POSS` → `possessions`, `15:00` → `min_after_15`, etc. Les colonnes entièrement vides sont ignorées.
- `Analyse`, `Analyse Vide`, `Dictionnaire des données` : résultats dérivés/gabarit/documentation et métadonnées, non insérés. `matches`/`reports` attendent des données qui ne figurent pas dans le classeur.
- Le classeur n'indique pas de saison; `NBA_SEASON` est paramétrable et vaut par défaut `2024-25`. La conférence doit être renseignée séparément; dates, booléens, scores et données domicile/extérieur ne sont pas présents.

## Requêtes d’analyse usuelles

### Comparaison domicile / extérieur par saison

```sql
SELECT s.label,
       AVG(m.home_score) AS moyenne_domicile,
       AVG(m.away_score) AS moyenne_exterieur,
       AVG(m.home_score - m.away_score) AS ecart_moyen
FROM nba.matches AS m
JOIN nba.seasons AS s USING (season_id)
WHERE m.home_score IS NOT NULL AND m.away_score IS NOT NULL
GROUP BY s.label
ORDER BY s.label;
```

### Top scoreurs d’une saison

```sql
SELECT p.name, t.team_name, st.points, se.label
FROM nba.stats AS st
JOIN nba.players AS p USING (player_id)
JOIN nba.teams AS t USING (team_code)
JOIN nba.seasons AS se USING (season_id)
WHERE se.label = '2024-25'
ORDER BY st.points DESC NULLS LAST
LIMIT 15;
```

### Moyenne de points à domicile par conférence

Les colonnes `conference` et `home_score` doivent d’abord être alimentées, car elles ne sont pas dans la source Excel.

```sql
SELECT t.conference, AVG(m.home_score) AS moyenne_points_domicile, COUNT(*) AS matchs
FROM nba.matches AS m
JOIN nba.teams AS t ON t.team_code = m.home_team
JOIN nba.seasons AS s USING (season_id)
WHERE s.label = '2024-25' AND m.home_score IS NOT NULL
GROUP BY t.conference
ORDER BY moyenne_points_domicile DESC;
```

### Agrégation multicritères par équipe (données du classeur)

```sql
SELECT t.team_name, COUNT(DISTINCT p.player_id) AS joueurs,
       AVG(st.points) AS points_moyens_joueur,
       AVG(st.fg_pct) AS fg_pct_moyen,
       SUM(st.tot_reb) AS rebonds_total
FROM nba.stats st
JOIN nba.players p USING (player_id)
JOIN nba.teams t USING (team_code)
JOIN nba.seasons s USING (season_id)
WHERE s.label = '2024-25'
GROUP BY t.team_name
HAVING COUNT(DISTINCT p.player_id) >= 10
ORDER BY points_moyens_joueur DESC;
```

## Création et ingestion (PowerShell depuis la racine)

1. Créer `nba_db` dans pgAdmin (Databases > Create > Database), puis ouvrir Query Tool connecté à cette base et exécuter `database/nba_db_createdb.sql`.
2. Créer l’environnement `.env` à partir de `.env.example`, y renseigner le mot de passe et vérifier `DATABASE_URL`. Déposer le classeur dans `data/raw/regular NBA.xlsx` ou donner `EXCEL_PATH`.
3. Installer les dépendances (`pandas`, `openpyxl`, `pydantic`, `python-dotenv`, `SQLAlchemy`, `psycopg2-binary`) puis lancer :

```powershell
Copy-Item .env.example .env
# Éditer .env dans un éditeur et remplacer MOT_DE_PASSE.
py -m pip install pandas openpyxl pydantic python-dotenv SQLAlchemy psycopg2-binary
py .\src\ingestion\load_excel_to_db.py --sheets
py .\src\ingestion\load_excel_to_db.py --excel ".\data\raw\regular NBA.xlsx" --dry-run
py .\src\ingestion\load_excel_to_db.py
```

La première commande d’ingestion complète les équipes et joueurs, ajoute la saison configurée si absente et évite les doublons de stats avec `ON CONFLICT DO NOTHING`.
