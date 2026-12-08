import html
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from data import current_team_stats
from model import predict_game

SCHEDULE_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"


@st.cache_data(ttl=3600)
def load_schedule():
    try:
        return pd.read_csv(SCHEDULE_URL)
    except Exception:
        return pd.read_csv("data/games.csv")


def get_upcoming_games(schedule):
    games = schedule.copy()
    games = games[games["game_type"] == "REG"].copy()
    games["kickoff"] = pd.to_datetime(
        games["gameday"].astype(str) + " " + games["gametime"].fillna("00:00").astype(str),
        errors="coerce"
    )
    games["kickoff"] = games["kickoff"].dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
    )
    now = datetime.now(ZoneInfo("America/New_York"))
    games = games[
        (games["kickoff"] > now) & games["home_score"].isna() & games["away_score"].isna()
    ]
    return games.sort_values("kickoff")



def week_18_times_look_unconfirmed(schedule, season):
    week = schedule[
        (schedule["season"] == season)
        & (schedule["game_type"] == "REG")
        & (schedule["week"] == 18)
    ]
    if len(week) < 8:
        return False
    times = week["gametime"].dropna().astype(str).str.strip()
    dates = week["gameday"].dropna().astype(str).str.strip()
    return (
        len(times) == len(week)
        and len(dates) == len(week)
        and times.nunique() == 1
        and dates.nunique() == 1
        and times.iloc[0] in ("13:00", "13:00:00", "1:00 PM")
    )


def show_upcoming_games(model, completed_games, team_codes):
    schedule = load_schedule()
    upcoming = get_upcoming_games(schedule)
    if upcoming.empty:
        st.info("No future regular-season games found. Refresh the schedule to check again.")
        return

    current_season = int(upcoming.iloc[0]["season"])
    upcoming = upcoming[upcoming["season"] == current_season]
    weeks = sorted(upcoming["week"].dropna().unique())
    selected_week = st.selectbox("NFL week", weeks, format_func=lambda w: f"Week {int(w)}")
    weekly_games = upcoming[upcoming["week"] == selected_week]
    kickoff_tbd = int(selected_week) == 18 and week_18_times_look_unconfirmed(schedule, current_season)
    completed = completed_games[completed_games["season"] == current_season]
    code_to_name = {code: name for name, code in team_codes.items()}

    st.caption(f"{len(weekly_games)} scheduled games · {current_season} season · Eastern Time")
    if kickoff_tbd:
        st.info("Week 18 kickoff times appear to be placeholders in the schedule data. Times are shown as TBD until the schedule is updated.")
    if completed.empty:
        st.info("No completed games for this season are available locally, so probabilities cannot be calculated yet.")
        return
    team_stats = current_team_stats(completed)
    st.caption("Win probabilities are model estimates, not sportsbook odds.")

    for _, game in weekly_games.iterrows():
        home, away = game["home_team"], game["away_team"]
        home_name = code_to_name.get(home, home)
        away_name = code_to_name.get(away, away)
        kickoff = (
            "Kickoff Time TBD · Week 18"
            if kickoff_tbd
            else game["kickoff"].strftime("%A, %b %d · %I:%M %p ET")
        )
        with st.container(border=True):
            st.caption(kickoff)
            st.markdown(f"### {away_name}  @  {home_name}")
            if home not in team_stats or away not in team_stats:
                st.caption("Not enough current-season statistics to estimate this matchup.")
                continue
            winner, home_probability = predict_game(model, team_stats, home, away)
            away_probability = 1 - home_probability
            left, right = st.columns(2)
            left.metric(f"{away} · Away", f"{away_probability:.1%}")
            right.metric(f"{home} · Home", f"{home_probability:.1%}")
            st.progress(float(home_probability), text="Home win probability")
            st.markdown(f"**Projected winner:** {html.escape(code_to_name.get(winner, winner))}")
