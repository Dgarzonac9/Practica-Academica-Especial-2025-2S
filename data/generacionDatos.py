from understatapi import UnderstatClient
import pandas as pd

# --- Funciones auxiliares ---

def get_target(goals_h, goals_a):
    if goals_h > goals_a:
        return 1
    else:
        return 0

def aggregate_player_stats(df_players, team):
    df_team = df_players[df_players['team_title'] == team].copy()
    
    numeric_cols = ['xG', 'xA', 'npxG', 'xGChain', 'xGBuildup', 'time']
    for col in numeric_cols:
        if col in df_team.columns:
            df_team[col] = pd.to_numeric(df_team[col], errors='coerce').fillna(0)
    
    return {
        'xG': df_team['xG'].sum(),
        'xA': df_team['xA'].sum(),
        'npxG': df_team['npxG'].sum(),
        'xGChain': df_team['xGChain'].sum(),
        'xGBuildup': df_team['xGBuildup'].sum(),
        'minutes': df_team['time'].sum(),
        'efficiency_xG': df_team['xG'].sum() / df_team['time'].sum() if df_team['time'].sum() > 0 else 0
    }

# --- Elo ---

ELO_BASE = 1500
K = 20
team_elo = {}

def update_elo(home_team, away_team, goals_h, goals_a, team_elo):
    if home_team not in team_elo: team_elo[home_team] = ELO_BASE
    if away_team not in team_elo: team_elo[away_team] = ELO_BASE
    
    R_home, R_away = team_elo[home_team], team_elo[away_team]
    E_home = 1 / (1 + 10 ** ((R_away - R_home)/400))
    E_away = 1 - E_home

    if goals_h > goals_a:
        S_home, S_away = 1, 0
    elif goals_h == goals_a:
        S_home, S_away = 0.5, 0.5
    else:
        S_home, S_away = 0, 1
    
    team_elo[home_team] = R_home + K*(S_home - E_home)
    team_elo[away_team] = R_away + K*(S_away - E_away)

    return team_elo

# --- NUEVO: HISTÓRICO PARA ROLLING ---
team_history = {}   # <--- añadido
ROLLING_N = 5        # ventanas de 5 partidos

# --- Procesamiento ---

all_rows = []

with UnderstatClient() as understat:
    for season in range(2014, 2026):
        print(f"Procesando temporada {season}...")
        
        matches = understat.league("EPL").get_match_data(season=str(season))
        df_matches = pd.DataFrame(matches)
        df_matches = pd.json_normalize(df_matches.to_dict(orient='records'))

        df_matches['home_team'] = df_matches['h.title']
        df_matches['away_team'] = df_matches['a.title']
        df_matches['goals_h'] = df_matches['goals.h'].astype(float)
        df_matches['goals_a'] = df_matches['goals.a'].astype(float)
        df_matches['xG_h'] = df_matches['xG.h'].astype(float)
        df_matches['xG_a'] = df_matches['xG.a'].astype(float)
        df_matches['forecast_w'] = df_matches['forecast.w'].astype(float)
        df_matches['forecast_d'] = df_matches['forecast.d'].astype(float)
        df_matches['forecast_l'] = df_matches['forecast.l'].astype(float)
        df_matches['target'] = df_matches.apply(lambda r: get_target(r['goals_h'], r['goals_a']), axis=1)

        players = understat.league("EPL").get_player_data(season=str(season))
        df_players = pd.DataFrame(players)

        for idx, row in df_matches.iterrows():

            home = row["home_team"]
            away = row["away_team"]

            # Crear historial si no existe
            team_history.setdefault(home, [])
            team_history.setdefault(away, [])

            # --- NUEVO: Rolling de 5 partidos ---
            def sum_last(df, col):
                return pd.DataFrame(df).tail(ROLLING_N)[col].sum() if df else 0

            home_xG_last5 = sum_last(team_history[home], "xG_for")
            away_xG_last5 = sum_last(team_history[away], "xG_for")

            home_xGA_last5 = sum_last(team_history[home], "xG_against")
            away_xGA_last5 = sum_last(team_history[away], "xG_against")

            diff_xG_last5 = home_xG_last5 - away_xG_last5
            diff_xG_allowed_last5 = home_xGA_last5 - away_xGA_last5
            # --- FIN NUEVO ---

            # Player stats
            home_player_stats = aggregate_player_stats(df_players, home)
            away_player_stats = aggregate_player_stats(df_players, away)

            diff_npxG = home_player_stats['npxG'] - away_player_stats['npxG']
            diff_xGChain = home_player_stats['xGChain'] - away_player_stats['xGChain']
            diff_xGBuildup = home_player_stats['xGBuildup'] - away_player_stats['xGBuildup']

            home_elo = team_elo.get(home, ELO_BASE)
            away_elo = team_elo.get(away, ELO_BASE)
            diff_elo = home_elo - away_elo

            all_rows.append({
                "id": row['id'],
                "season": season,
                "home_team": home,
                "away_team": away,
                "goals_h": row['goals_h'],
                "goals_a": row['goals_a'],
                "xG_h": row['xG_h'],
                "xG_a": row['xG_a'],
                "forecast_w": row['forecast_w'],
                "forecast_d": row['forecast_d'],
                "forecast_l": row['forecast_l'],
                "target": row['target'],

                # Player metrics
                **{f"home_player_{k}": v for k, v in home_player_stats.items()},
                **{f"away_player_{k}": v for k, v in away_player_stats.items()},

                # Diferencias avanzadas
                "diff_npxG": diff_npxG,
                "diff_xGChain": diff_xGChain,
                "diff_xGBuildup": diff_xGBuildup,

                # --- NUEVO ---
                "diff_xG_last5": diff_xG_last5,
                "diff_xG_allowed_last5": diff_xG_allowed_last5,
                # -------------

                # Elo
                "home_elo": home_elo,
                "away_elo": away_elo,
                "diff_elo": diff_elo,
            })

            # Guardar partido en histórico
            team_history[home].append({
                "xG_for": row["xG_h"],
                "xG_against": row["xG_a"],
            })
            team_history[away].append({
                "xG_for": row["xG_a"],
                "xG_against": row["xG_h"],
            })

            team_elo = update_elo(home, away, row['goals_h'], row['goals_a'], team_elo)

# Recortar 4291 filas
all_rows = all_rows[:4291]

df_final = pd.DataFrame(all_rows)
df_final.to_csv("data/EPL_2014_2025.csv", index=False)

print("Dataset guardado con rolling features añadidas.")
