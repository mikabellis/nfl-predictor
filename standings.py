import pandas as pd
import streamlit as st

DIVISIONS = {
    "AFC East": {"BUF": "Buffalo Bills", "MIA": "Miami Dolphins", "NE": "New England Patriots", "NYJ": "New York Jets"},
    "AFC North": {"BAL": "Baltimore Ravens", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "PIT": "Pittsburgh Steelers"},
    "AFC South": {"HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars", "TEN": "Tennessee Titans"},
    "AFC West": {"DEN": "Denver Broncos", "KC": "Kansas City Chiefs", "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders"},
    "NFC East": {"DAL": "Dallas Cowboys", "NYG": "New York Giants", "PHI": "Philadelphia Eagles", "WAS": "Washington Commanders"},
    "NFC North": {"CHI": "Chicago Bears", "DET": "Detroit Lions", "GB": "Green Bay Packers", "MIN": "Minnesota Vikings"},
    "NFC South": {"ATL": "Atlanta Falcons", "CAR": "Carolina Panthers", "NO": "New Orleans Saints", "TB": "Tampa Bay Buccaneers"},
    "NFC West": {"ARI": "Arizona Cardinals", "LA": "Los Angeles Rams", "SF": "San Francisco 49ers", "SEA": "Seattle Seahawks"},
}

ALIASES = {"JAC": "JAX", "STL": "LA", "SD": "LAC", "OAK": "LV"}


def calculate_standings(games, season):
    required = {"season", "game_type", "home_team", "away_team", "home_score", "away_score"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing columns in games.csv: {', '.join(sorted(missing))}")

    records = []
    for division, teams in DIVISIONS.items():
        for code, name in teams.items():
            records.append({"Division": division, "Team": name, "Code": code,
                            "W": 0, "L": 0, "T": 0, "PF": 0, "PA": 0})
    standings = pd.DataFrame(records).set_index("Code")
    played = games.loc[(games["season"] == season) &
                       (games["game_type"] == "REG")].copy()
    played["home_score"] = pd.to_numeric(played["home_score"], errors="coerce")
    played["away_score"] = pd.to_numeric(played["away_score"], errors="coerce")
    played = played.dropna(subset=["home_score", "away_score"])
    played["home_team"] = played["home_team"].replace(ALIASES)
    played["away_team"] = played["away_team"].replace(ALIASES)

    for game in played.itertuples(index=False):
        home, away = game.home_team, game.away_team
        if home not in standings.index or away not in standings.index:
            continue
        hs, aws = int(game.home_score), int(game.away_score)
        standings.loc[home, "PF"] += hs
        standings.loc[home, "PA"] += aws
        standings.loc[away, "PF"] += aws
        standings.loc[away, "PA"] += hs
        if hs > aws:
            standings.loc[home, "W"] += 1
            standings.loc[away, "L"] += 1
        elif hs < aws:
            standings.loc[away, "W"] += 1
            standings.loc[home, "L"] += 1
        else:
            standings.loc[home, "T"] += 1
            standings.loc[away, "T"] += 1

    standings["GP"] = standings["W"] + standings["L"] + standings["T"]
    standings["PCT"] = ((standings["W"] + 0.5 * standings["T"]) /
                        standings["GP"].where(standings["GP"] > 0, 1)).round(3)
    standings["DIFF"] = standings["PF"] - standings["PA"]
    return standings.reset_index(drop=True)


def show_standings(games):
    seasons = sorted(pd.to_numeric(games["season"], errors="coerce").dropna().astype(int).unique(), reverse=True)
    if not seasons:
        st.warning("No seasons found in your dataset.")
        return

    season_col, conference_col = st.columns([1, 2])
    with season_col:
        season = st.selectbox("Season", seasons, key="standings_season")
    with conference_col:
        conference = st.segmented_control("Conference", ["All", "AFC", "NFC"], default="All", key="standings_conference")
    conference = conference or "All"

    standings = calculate_standings(games, season)
    filtered = standings if conference == "All" else standings[standings["Division"].str.startswith(conference)]
    total_games = int(standings["GP"].sum() // 2)
    a, b, c = st.columns(3)
    a.metric("Season", season)
    b.metric("Completed games", total_games)
    c.metric("Teams shown", len(filtered))
    st.caption("Regular-season results from your local games.csv. Official NFL tiebreakers are not applied.")

    for division in DIVISIONS:
        if conference != "All" and not division.startswith(conference):
            continue
        part = filtered[filtered["Division"] == division].sort_values(
            ["PCT", "DIFF", "PF", "Team"], ascending=[False, False, False, True]
        ).copy()
        part.insert(0, "#", range(1, len(part) + 1))
        st.markdown(f"### {division}")
        part = part[["#", "Team", "W", "L", "T", "PCT", "PF", "PA", "DIFF"]]
        st.dataframe(
            part, hide_index=True, use_container_width=True,
            column_config={
                "PCT": st.column_config.NumberColumn("Win %", format="%.3f"),
                "PF": "Points for", "PA": "Points against", "DIFF": "+/−"
            }
        )

    st.caption("W = wins · L = losses · T = ties · PF = points for · PA = points against. Division order uses win percentage, then point differential and points scored for display only.")
