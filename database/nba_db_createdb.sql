-- Schéma SQLite pour les statistiques saisonnières du classeur NBA.
-- SQLite-specific: foreign keys are enabled per connection; AUTOINCREMENT
-- is used with INTEGER PRIMARY KEY to allocate monotonically increasing IDs.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS teams (
    team_id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_code TEXT NOT NULL UNIQUE CHECK (length(team_code) = 3),
    team_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS seasons (
    season_id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL UNIQUE,
    season_type TEXT NOT NULL DEFAULT 'regular' CHECK (season_type IN ('regular', 'playoffs', 'other'))
);

CREATE TABLE IF NOT EXISTS players (
    player_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    team_id INTEGER NOT NULL REFERENCES teams(team_id)
);

CREATE TABLE IF NOT EXISTS matches (
    match_id INTEGER PRIMARY KEY AUTOINCREMENT,
    season_id INTEGER NOT NULL REFERENCES seasons(season_id),
    match_date TEXT NOT NULL,
    home_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    away_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    home_score INTEGER CHECK (home_score IS NULL OR home_score >= 0),
    away_score INTEGER CHECK (away_score IS NULL OR away_score >= 0),
    CHECK (home_team_id <> away_team_id),
    UNIQUE (season_id, match_date, home_team_id, away_team_id)
);

CREATE TABLE IF NOT EXISTS stats (
    stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    team_id INTEGER NOT NULL REFERENCES teams(team_id),
    season_id INTEGER NOT NULL REFERENCES seasons(season_id),
    age INTEGER CHECK (age IS NULL OR age BETWEEN 0 AND 100),
    games_played INTEGER CHECK (games_played IS NULL OR games_played >= 0),
    wins INTEGER CHECK (wins IS NULL OR wins >= 0),
    losses INTEGER CHECK (losses IS NULL OR losses >= 0),
    minutes REAL CHECK (minutes IS NULL OR minutes >= 0),
    points REAL CHECK (points IS NULL OR points >= 0),
    fgm REAL CHECK (fgm IS NULL OR fgm >= 0),
    fga REAL CHECK (fga IS NULL OR fga >= 0),
    fg_pct REAL CHECK (fg_pct IS NULL OR fg_pct BETWEEN 0 AND 100),
    three_pm REAL CHECK (three_pm IS NULL OR three_pm >= 0),
    three_pa REAL CHECK (three_pa IS NULL OR three_pa >= 0),
    three_pct REAL CHECK (three_pct IS NULL OR three_pct BETWEEN 0 AND 100),
    ftm REAL CHECK (ftm IS NULL OR ftm >= 0),
    fta REAL CHECK (fta IS NULL OR fta >= 0),
    ft_pct REAL CHECK (ft_pct IS NULL OR ft_pct BETWEEN 0 AND 100),
    offensive_rebounds REAL CHECK (offensive_rebounds IS NULL OR offensive_rebounds >= 0),
    defensive_rebounds REAL CHECK (defensive_rebounds IS NULL OR defensive_rebounds >= 0),
    rebounds REAL CHECK (rebounds IS NULL OR rebounds >= 0),
    assists REAL CHECK (assists IS NULL OR assists >= 0),
    turnovers REAL CHECK (turnovers IS NULL OR turnovers >= 0),
    steals REAL CHECK (steals IS NULL OR steals >= 0),
    blocks REAL CHECK (blocks IS NULL OR blocks >= 0),
    personal_fouls REAL CHECK (personal_fouls IS NULL OR personal_fouls >= 0),
    fantasy_points REAL CHECK (fantasy_points IS NULL OR fantasy_points >= 0),
    double_doubles REAL CHECK (double_doubles IS NULL OR double_doubles >= 0),
    triple_doubles REAL CHECK (triple_doubles IS NULL OR triple_doubles >= 0),
    plus_minus REAL,
    offensive_rating REAL CHECK (offensive_rating IS NULL OR offensive_rating >= 0),
    defensive_rating REAL CHECK (defensive_rating IS NULL OR defensive_rating >= 0),
    net_rating REAL,
    assist_pct REAL CHECK (assist_pct IS NULL OR assist_pct >= 0),
    assist_to_turnover REAL CHECK (assist_to_turnover IS NULL OR assist_to_turnover >= 0),
    assist_ratio REAL CHECK (assist_ratio IS NULL OR assist_ratio >= 0),
    offensive_rebound_pct REAL CHECK (offensive_rebound_pct IS NULL OR offensive_rebound_pct >= 0),
    defensive_rebound_pct REAL CHECK (defensive_rebound_pct IS NULL OR defensive_rebound_pct >= 0),
    rebound_pct REAL CHECK (rebound_pct IS NULL OR rebound_pct >= 0),
    turnover_ratio REAL CHECK (turnover_ratio IS NULL OR turnover_ratio >= 0),
    effective_fg_pct REAL CHECK (effective_fg_pct IS NULL OR effective_fg_pct >= 0),
    true_shooting_pct REAL CHECK (true_shooting_pct IS NULL OR true_shooting_pct >= 0),
    usage_pct REAL CHECK (usage_pct IS NULL OR usage_pct >= 0),
    pace REAL CHECK (pace IS NULL OR pace >= 0),
    pie REAL CHECK (pie IS NULL OR pie >= 0),
    possessions REAL CHECK (possessions IS NULL OR possessions >= 0),
    UNIQUE (player_id, team_id, season_id)
);

CREATE TABLE IF NOT EXISTS reports (
    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
    season_id INTEGER NOT NULL REFERENCES seasons(season_id),
    report_type TEXT NOT NULL CHECK (length(trim(report_type)) > 0),
    business_key TEXT NOT NULL CHECK (length(trim(business_key)) > 0),
    generated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    payload TEXT NOT NULL DEFAULT '{}',
    UNIQUE (season_id, report_type, business_key)
);

CREATE INDEX IF NOT EXISTS idx_players_team_id ON players(team_id);
CREATE INDEX IF NOT EXISTS idx_stats_season_id ON stats(season_id);
CREATE INDEX IF NOT EXISTS idx_stats_team_id ON stats(team_id);
CREATE INDEX IF NOT EXISTS idx_stats_points ON stats(points DESC);
CREATE INDEX IF NOT EXISTS idx_matches_season_date ON matches(season_id, match_date);
CREATE INDEX IF NOT EXISTS idx_reports_season_type ON reports(season_id, report_type);
