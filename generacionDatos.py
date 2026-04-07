from understatapi import UnderstatClient
import pandas as pd

# --- Funciones auxiliares ---

def get_target(goals_h, goals_a):
    """
    Codifica el resultado del partido en una etiqueta numérica:
    2 -> victoria local
    1 -> empate
    0 -> derrota local
    """
    if goals_h > goals_a:
        return 2
    elif goals_h == goals_a:
        return 1
    else:
        return 0

def aggregate_player_stats(df_players, team):
    """
    Calcula métricas agregadas de los jugadores de un equipo:
    - xG total
    - xA total
    - tiros totales
    - minutos totales jugados
    - eficiencia xG = xG / minutos
    """
    df_team = df_players[df_players['team_title'] == team].copy()
    
    # Convertir columnas a numérico seguro
    numeric_cols = ['xG', 'xA', 'shots', 'time']
    for col in numeric_cols:
        if col in df_team.columns:
            df_team[col] = pd.to_numeric(df_team[col], errors='coerce').fillna(0)
    
    # Agregar estadísticas
    total_xG = df_team['xG'].sum()
    total_xA = df_team['xA'].sum()
    total_shots = df_team['shots'].sum()
    total_minutes = df_team['time'].sum()
    
    # Calcular eficiencia de xG, evitando división por cero
    efficiency_xG = total_xG / total_minutes if total_minutes > 0 else 0
    
    return {
        'xG': total_xG,
        'xA': total_xA,
        'shots': total_shots,
        'minutes': total_minutes,
        'efficiency_xG': efficiency_xG
    }

# --- Configuración de Elo ---

ELO_BASE = 1500  # Valor inicial de Elo para cada equipo
K = 20           # Factor de actualización del Elo
team_elo = {}    # Diccionario que almacena el rating Elo de cada equipo

def update_elo(home_team, away_team, goals_h, goals_a, team_elo):
    """
    Actualiza el rating Elo de los equipos según el resultado del partido.
    """
    # Inicializar Elo si el equipo no tiene rating previo
    if home_team not in team_elo:
        team_elo[home_team] = ELO_BASE
    if away_team not in team_elo:
        team_elo[away_team] = ELO_BASE
    
    R_home = team_elo[home_team]
    R_away = team_elo[away_team]
    
    # Probabilidad esperada de victoria
    E_home = 1 / (1 + 10 ** ((R_away - R_home)/400))
    E_away = 1 - E_home
    
    # Resultado real del partido
    if goals_h > goals_a:
        S_home, S_away = 1, 0
    elif goals_h == goals_a:
        S_home, S_away = 0.5, 0.5
    else:
        S_home, S_away = 0, 1
    
    # Actualizar Elo según la fórmula
    team_elo[home_team] = R_home + K * (S_home - E_home)
    team_elo[away_team] = R_away + K * (S_away - E_away)
    
    return team_elo

# --- Procesamiento de datos ---

all_rows = []  # Lista para almacenar todos los partidos con sus features

with UnderstatClient() as understat:
    # Iterar sobre cada temporada
    for season in range(2014, 2026):
        print(f"Procesando temporada {season}...")
        
        # Obtener partidos de la liga
        matches = understat.league("EPL").get_match_data(season=str(season))
        df_matches = pd.DataFrame(matches)
        df_matches = pd.json_normalize(df_matches.to_dict(orient='records'))  # Aplanar JSON

        # Normalizar nombres de columnas importantes
        df_matches['home_team'] = df_matches['h.title']
        df_matches['away_team'] = df_matches['a.title']
        df_matches['goals_h'] = df_matches['goals.h'].astype(float)
        df_matches['goals_a'] = df_matches['goals.a'].astype(float)
        df_matches['xG_h'] = df_matches['xG.h'].astype(float)
        df_matches['xG_a'] = df_matches['xG.a'].astype(float)
        df_matches['forecast_w'] = df_matches['forecast.w'].astype(float)
        df_matches['forecast_d'] = df_matches['forecast.d'].astype(float)
        df_matches['forecast_l'] = df_matches['forecast.l'].astype(float)
        # Calcular etiqueta del partido
        df_matches['target'] = df_matches.apply(lambda r: get_target(r['goals_h'], r['goals_a']), axis=1)

        # Obtener datos de jugadores
        players = understat.league("EPL").get_player_data(season=str(season))
        df_players = pd.DataFrame(players)

        # Iterar por cada partido
        for idx, row in df_matches.iterrows():
            home_team = row['home_team']
            away_team = row['away_team']

            # Calcular estadísticas agregadas de los jugadores
            home_player_stats = aggregate_player_stats(df_players, home_team)
            away_player_stats = aggregate_player_stats(df_players, away_team)

            # Features derivadas: diferencias entre local y visitante
            diff_xG = row['xG_h'] - row['xG_a']
            diff_player_xG = home_player_stats['xG'] - away_player_stats['xG']
            diff_player_efficiency = home_player_stats['efficiency_xG'] - away_player_stats['efficiency_xG']

            # Obtener ratings Elo actuales
            home_elo = team_elo.get(home_team, ELO_BASE)
            away_elo = team_elo.get(away_team, ELO_BASE)
            diff_elo = home_elo - away_elo

            # Guardar todas las features y etiqueta del partido
            all_rows.append({
                "id": row['id'],
                "season": season,
                "home_team": home_team,
                "away_team": away_team,
                "goals_h": row['goals_h'],
                "goals_a": row['goals_a'],
                "xG_h": row['xG_h'],
                "xG_a": row['xG_a'],
                "forecast_w": row['forecast_w'],
                "forecast_d": row['forecast_d'],
                "forecast_l": row['forecast_l'],
                "target": row['target'],
                # Stats de jugadores
                **{f"home_player_{k}": v for k,v in home_player_stats.items()},
                **{f"away_player_{k}": v for k,v in away_player_stats.items()},
                # Features derivadas
                "diff_xG": diff_xG,
                "diff_player_xG": diff_player_xG,
                "diff_player_efficiency": diff_player_efficiency,
                # Elo
                "home_elo": home_elo,
                "away_elo": away_elo,
                "diff_elo": diff_elo
            })

            # Actualizar ratings Elo después del partido
            team_elo = update_elo(home_team, away_team, row['goals_h'], row['goals_a'], team_elo)

# Crear DataFrame final
df_final = pd.DataFrame(all_rows)

# Guardar dataset final
df_final.to_csv("EPL_2014_2025.csv", index=False)

print("Dataset guardado como 'EPL_2014_2025'")
