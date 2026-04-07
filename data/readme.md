# Dataset EPL 2014-2025 - Predicción de Resultados de Partidos

Este dataset contiene información de partidos de la Premier League inglesa entre las temporadas 2014 y 2025, incluyendo métricas de equipos, métricas agregadas de jugadores y ratings Elo.  
El objetivo principal es entrenar modelos de machine learning para **predecir el resultado de un partido** (victoria local, empate o victoria visitante).

---

## 1️⃣ Estructura del Dataset

Cada fila corresponde a un **partido de la Premier League**.

### Columnas principales

| Columna | Descripción | Tipo |
|---------|-------------|------|
| `id` | Identificador único del partido | int |
| `season` | Temporada del partido (por ejemplo, 2014) | int |
| `home_team` | Nombre del equipo local | str |
| `away_team` | Nombre del equipo visitante | str |
| `goals_h` | Goles anotados por el equipo local | float |
| `goals_a` | Goles anotados por el equipo visitante | float |
| `xG_h` | Expected Goals (xG) del equipo local | float |
| `xG_a` | Expected Goals (xG) del equipo visitante | float |
| `forecast_w` | Probabilidad de victoria local según Understat | float |
| `forecast_d` | Probabilidad de empate según Understat | float |
| `forecast_l` | Probabilidad de victoria visitante según Understat | float |
| `target` | Resultado codificado: 2 = victoria local, 1 = empate, 0 = victoria visitante | int |

---

### Columnas agregadas de jugadores

Estas métricas se calculan sumando los valores individuales de cada jugador de cada equipo durante el partido:

| Columna | Descripción | Tipo |
|---------|-------------|------|
| `home_player_xG` | Suma de xG de todos los jugadores del equipo local | float |
| `home_player_xA` | Suma de asistencias esperadas (xA) del equipo local | float |
| `home_player_shots` | Número total de disparos realizados por el equipo local | float |
| `home_player_minutes` | Minutos totales jugados por todos los jugadores del equipo local | float |
| `home_player_efficiency_xG` | Eficiencia de xG = xG total / minutos jugados (equipo local) | float |
| `away_player_xG` | Suma de xG de todos los jugadores del equipo visitante | float |
| `away_player_xA` | Suma de asistencias esperadas (xA) del equipo visitante | float |
| `away_player_shots` | Número total de disparos realizados por el equipo visitante | float |
| `away_player_minutes` | Minutos totales jugados por todos los jugadores del equipo visitante | float |
| `away_player_efficiency_xG` | Eficiencia de xG = xG total / minutos jugados (equipo visitante) | float |

---

### Columnas derivadas (comparativas)

Estas columnas ayudan a capturar la **ventaja relativa** entre equipos:

| Columna | Descripción | Tipo |
|---------|-------------|------|
| `diff_xG` | Diferencia de xG: `xG_h - xG_a` | float |
| `diff_player_xG` | Diferencia de xG agregado de jugadores: `home_player_xG - away_player_xG` | float |
| `diff_player_efficiency` | Diferencia de eficiencia de xG: `home_player_efficiency_xG - away_player_efficiency_xG` | float |

---

### Columnas de rating Elo

El **rating Elo** captura la fuerza relativa de cada equipo basada en resultados anteriores:

| Columna | Descripción | Tipo |
|---------|-------------|------|
| `home_elo` | Rating Elo del equipo local antes del partido | float |
| `away_elo` | Rating Elo del equipo visitante antes del partido | float |
| `diff_elo` | Diferencia de Elo: `home_elo - away_elo` | float |

**Cómo se calcula Elo:**
- Todos los equipos comienzan con un rating base de 1500.
- Después de cada partido se actualiza según el resultado:
  - Victoria local aumenta el Elo del equipo local y disminuye el del visitante.
  - Empate ajusta ligeramente ambos Elo.
  - La actualización se calcula con un factor `K = 20` y la probabilidad esperada según las fórmulas de Elo.
- Esto permite capturar la **forma reciente y fuerza relativa** de cada equipo.

---

## 2️⃣ Cómo se generaron los datos

1. **Datos de partidos:**  
   - Obtenidos usando `UnderstatClient` para la Premier League desde 2014 hasta 2025.
   - Incluyen goles, xG, probabilidades de resultado (`forecast_w/d/l`) y metadatos del partido.

2. **Datos de jugadores:**  
   - Obtenidos del mismo cliente `UnderstatClient`.
   - Se agregan por equipo para cada partido (xG, xA, disparos, minutos jugados).
   - Se calcula eficiencia de xG como `xG_total / minutos_jugados`.

3. **Features derivadas:**  
   - Diferencias de xG y eficiencia entre equipos (`diff_xG`, `diff_player_xG`, `diff_player_efficiency`).

4. **Elo:**  
   - Rating inicial: 1500.
   - Actualización después de cada partido usando resultados reales y fórmulas estándar de Elo.
   - Captura la fuerza relativa del equipo y su forma histórica.

---

## 3️⃣ Uso del dataset

- **Objetivo principal:** Predicción de resultados (`target`) usando modelos de ML.
- **Features recomendadas:** xG, métricas agregadas de jugadores, diferencias de xG y eficiencia, Elo.
- **Problemas posibles:**  
  - En partidos iniciales de la temporada, Elo y métricas históricas pueden no reflejar forma reciente.
  - Datos de jugadores dependen de minutos jugados, por lo que eficiencia xG evita distorsiones por pocos minutos.

---
