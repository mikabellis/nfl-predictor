import html
import pandas as pd
import streamlit as st
from upcoming import show_upcoming_games, load_schedule, get_upcoming_games
from comparison_dashboard import show_model_comparison
from reliability_dashboard import show_reliability_dashboard
from standings import show_standings, calculate_standings
from data import current_team_stats
from model import train_model, predict_game, explain_prediction, get_feature_importance

st.set_page_config(page_title="Fourth Down | NFL Analytics", page_icon="🏈", layout="wide", initial_sidebar_state="expanded")

TEAM_CODES = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS"
}
CODE_NAMES = {code: name for name, code in TEAM_CODES.items()}
LABELS = {
    "home_win_pct": "Home win percentage", "away_win_pct": "Away win percentage",
    "home_avg_scored": "Home points scored", "away_avg_scored": "Away points scored",
    "home_avg_allowed": "Home points allowed", "away_avg_allowed": "Away points allowed"
}

st.markdown("""

<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: #0b121d;
    color: #edf3f8;
}

.stApp {
    color: #F1F5F9 !important;
}

/* Main dashboard spacing */
[data-testid="stMain"] [data-testid="stMainBlockContainer"],
[data-testid="stMain"] .block-container {
    max-width: 1240px;
    padding-top: 9rem !important;
    padding-bottom: 3rem !important;
    margin-left: auto;
    margin-right: auto;
}

/* Headings */
h1, h2, h3 {
    letter-spacing: -.035em !important;
    color: #F1F5F9 !important;
}

h1 {
    font-size: 2.15rem !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 1.48rem !important;
    font-weight: 750 !important;
}

h3 {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] p {
    color: #E2E8F0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #1D2330 !important;
    border-right: 1px solid #253548;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stRadio"] label p {
    color: #F8FAFC !important;
}

[data-testid="stRadio"] label {
    font-weight: 600;
}

/* Preserve Streamlit icons */
[data-testid="stSidebar"] .material-icons,
[data-testid="stSidebar"] .material-symbols-rounded,
[data-testid="stSidebar"] .material-symbols-outlined,
[data-testid="stSidebar"] [data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal !important;
    font-style: normal !important;
    font-feature-settings: 'liga';
}

/* Branding */
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 24px;
}

.brand-icon {
    background: #1d4c50;
    color: #7be4d1;
    padding: 10px 12px;
    border-radius: 9px;
    font-size: 21px;
    font-weight: 800;
}

.brand-name {
    color: #f5f9fb;
    font-size: 1.12rem;
    font-weight: 800;
    letter-spacing: -.04em;
}

.brand-sub {
    color: #91a9b9;
    font-size: .66rem;
    font-weight: 700;
    letter-spacing: .16em;
}

/* Page labels */
.eyebrow {
    position: relative;
    color: #69d3c0;
    text-transform: uppercase;
    font-size: .69rem;
    font-weight: 800;
    letter-spacing: .17em;
    margin: 0 0 10px;
}

.page-lede {
    color: #9eb1c2;
    font-size: .98rem;
    margin-top: -8px;
    margin-bottom: 24px;
}

.section-head {
    color: #f5f8fb;
    font-size: 1.2rem;
    font-weight: 800;
    margin: 20px 0 10px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #152233;
    border: 1px solid #29394b;
    border-radius: 10px;
    padding: 15px 18px;
}

[data-testid="stMetricValue"] {
    color: #f4f8fb !important;
    font-weight: 800 !important;
    font-size: 1.6rem !important;
}

[data-testid="stMetricLabel"] {
    color: #9aafc0 !important;
    font-size: .82rem !important;
}

[data-testid="stMetricDelta"] {
    color: #6dd9c3 !important;
}

/* Dashboard panels */
.panel {
    background: #152233;
    border: 1px solid #29394b;
    border-radius: 12px;
    padding: 22px;
    margin: 10px 0 20px;
}

.panel-label {
    color: #9aafc0;
    font-size: .7rem;
    font-weight: 800;
    letter-spacing: .13em;
    text-transform: uppercase;
}

.panel-title {
    color: #f5f8fb;
    font-size: 1.15rem;
    font-weight: 750;
    margin-top: 7px;
}

.panel-copy {
    color: #9eb1c2;
    font-size: .86rem;
    margin-top: 8px;
}

/* Matchup predictor */
.matchup {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin: 16px 0;
}

.team {
    flex: 1;
    text-align: center;
}

.team-code {
    color: #f6f9fc;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -.05em;
}

.team-name {
    color: #9aafc0;
    font-size: .83rem;
}

.team-pct {
    color: #69d3c0;
    font-size: 1.6rem;
    font-weight: 800;
    margin-top: 8px;
}

.vs {
    color: #758b9d;
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: .13em;
}

.prob-bar {
    height: 9px;
    background: #43576b;
    display: flex;
    border-radius: 10px;
    overflow: hidden;
    margin-top: 14px;
}

.prob-home {
    background: #5bcbb9;
}

.tag {
    display: inline-block;
    color: #a4ebdd;
    background: #183d42;
    border: 1px solid #2b6668;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: .74rem;
    font-weight: 700;
}

.muted {
    color: #94aabb;
    font-size: .79rem;
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: #29394b !important;
    border-radius: 12px !important;
}

[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] > div {
    background-color: #152233 !important;
    color: #F1F5F9 !important;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #29394b;
    border-radius: 10px;
    overflow: hidden;
}

/* Buttons */
.stButton > button {
    border-radius: 8px;
}

.stButton > button[kind="primary"] {
    background: #4dc6b4;
    color: #071b20;
    border: 0;
    font-weight: 800;
}

/* Inputs */
[data-testid="stWidgetLabel"] p {
    color: #E2E8F0 !important;
}

[data-baseweb="select"] > div {
    background-color: #202B3B !important;
    color: #F8FAFC !important;
}

/* Captions */
[data-testid="stCaptionContainer"] p {
    color: #A8B7C9 !important;
}

/* Model Insights alerts */
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
div[data-baseweb="notification"] {
    background-color: #1D3040 !important;
    color: #F1F5F9 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
div[data-baseweb="notification"] p,
div[data-baseweb="notification"] span {
    color: #F1F5F9 !important;
}

/* AFC / NFC conference buttons */
[data-testid="stSegmentedControl"] button,
[data-testid="stSegmentedControl"] [role="radio"],
[data-baseweb="button-group"] button {
    background: #202B3B !important;
    color: #F1F5F9 !important;
    border-color: #35465A !important;
}

[data-testid="stSegmentedControl"] button *,
[data-testid="stSegmentedControl"] [role="radio"] *,
[data-baseweb="button-group"] button * {
    color: #F1F5F9 !important;
    opacity: 1 !important;
}

/* Selected conference */
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"],
[data-testid="stSegmentedControl"] button[aria-pressed="true"],
[data-baseweb="button-group"] button[aria-pressed="true"] {
    background: #24544F !important;
    color: #FFFFFF !important;
}

/* Hover effect */
[data-testid="stSegmentedControl"] button:hover,
[data-baseweb="button-group"] button:hover {
    background: #30485A !important;
}

/* Keep the sidebar toggle accessible */
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
}

/* Navigation text remains visible in either Streamlit theme */
[data-testid="stMain"] [data-testid="stRadio"] label p,
[data-testid="stMain"] [data-testid="stRadio"] label span {
    color: #F1F5F9 !important;
}

/* Dividers */
hr {
    border-color: #253548 !important;
}

/* Consistent dark alerts, including Streamlit notification wrappers */
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-baseweb="notification"],
[data-testid="stAlert"] [data-baseweb="notification"] > div,
[data-baseweb="notification"] {
    background: #1D3040 !important;
    color: #F1F5F9 !important;
}
[data-testid="stAlert"] *,
[data-baseweb="notification"] [data-testid="stMarkdownContainer"] * {
    color: #F1F5F9 !important;
}
/* Streamlit segmented controls can render as buttons or labels */
[data-testid="stSegmentedControl"] button,
[data-testid="stSegmentedControl"] label,
[data-testid="stSegmentedControl"] [role="radio"],
[data-testid="stSegmentedControl"] [role="radiogroup"] > div,
[data-baseweb="button-group"] button {
    background-color: #202B3B !important;
    color: #F1F5F9 !important;
    border-color: #35465A !important;
}
[data-testid="stSegmentedControl"] button *,
[data-testid="stSegmentedControl"] label *,
[data-testid="stSegmentedControl"] [role="radio"] *,
[data-baseweb="button-group"] button * {
    color: #F1F5F9 !important;
    opacity: 1 !important;
}
[data-testid="stSegmentedControl"] [aria-checked="true"],
[data-testid="stSegmentedControl"] [aria-pressed="true"],
[data-testid="stSegmentedControl"] label:has(input:checked) {
    background-color: #24544F !important;
}
</style>

""", unsafe_allow_html=True)


def safe(value):
    return html.escape(str(value))


def header(title, description, kicker="NFL ANALYTICS"):
    st.markdown(f'<div class="eyebrow">{safe(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-lede">{safe(description)}</div>', unsafe_allow_html=True)


def matchup_card(home_code, away_code, home_probability, winner_name=None, subtitle=None):
    home_probability = max(0.0, min(1.0, float(home_probability)))
    away_probability = 1 - home_probability
    home_name = CODE_NAMES.get(home_code, home_code)
    away_name = CODE_NAMES.get(away_code, away_code)
    winner_name = winner_name or (home_name if home_probability >= .5 else away_name)
    meta = f'<div class="panel-label">{safe(subtitle)}</div>' if subtitle else '<div class="panel-label">MATCHUP PROJECTION</div>'
    st.markdown(f'''<div class="panel">
      {meta}
      <div class="matchup">
        <div class="team"><div class="team-code">{safe(away_code)}</div><div class="team-name">{safe(away_name)} · Away</div><div class="team-pct">{away_probability:.1%}</div></div>
        <div class="vs">VS</div>
        <div class="team"><div class="team-code">{safe(home_code)}</div><div class="team-name">{safe(home_name)} · Home</div><div class="team-pct">{home_probability:.1%}</div></div>
      </div>
      <div class="prob-bar"><div class="prob-home" style="width:{home_probability * 100:.2f}%"></div></div>
      <div style="display:flex;justify-content:space-between;gap:10px;margin-top:16px;align-items:center;">
        <span class="muted">Estimated win probabilities</span><span class="tag">Favored: {safe(winner_name)}</span>
      </div></div>''', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return train_model()


try:
    model, games, accuracy, y_test, predictions = load_model()
    team_stats = current_team_stats(games)
except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(f"Unable to load the NFL data or model: {error}")
    st.stop()

available = [name for name, code in TEAM_CODES.items() if code in team_stats]
latest_season = int(games["season"].max())
completed_games = games.copy()
completed_games["gameday"] = pd.to_datetime(completed_games["gameday"], errors="coerce")


def recent_results(team_code, count=5):
    season_games = completed_games[completed_games["season"] == latest_season]
    team_games = season_games[(season_games["home_team"] == team_code) | (season_games["away_team"] == team_code)]
    team_games = team_games.sort_values("gameday", ascending=False).head(count)
    rows = []
    for _, game in team_games.iterrows():
        is_home = game["home_team"] == team_code
        opponent = game["away_team"] if is_home else game["home_team"]
        scored = int(game["home_score"] if is_home else game["away_score"])
        allowed = int(game["away_score"] if is_home else game["home_score"])
        result = "W" if scored > allowed else "L" if scored < allowed else "T"
        date = game["gameday"].strftime("%b %d") if pd.notna(game["gameday"]) else "—"
        rows.append({"Date": date, "Opponent": f"{'vs' if is_home else '@'} {opponent}", "Result": result, "Score": f"{scored}–{allowed}"})
    return pd.DataFrame(rows, columns=["Date", "Opponent", "Result", "Score"])


PAGES = ["Overview", "Game Predictor", "Upcoming Games", "Team Standings", "Model Insights"]

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-icon">4D</div><div><div class="brand-name">Fourth Down</div><div class="brand-sub">NFL ANALYTICS</div></div></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, key="sidebar_page")
    st.divider()
    st.caption(f"DATA SEASON  ·  {latest_season}")
    st.caption("Current model evaluation: 2026")
    st.caption("Predictions are estimates, not guarantees.")


if page == "Overview":
    header("NFL, through the numbers.", "Explore upcoming matchups, team records, and data-driven game predictions.", "WELCOME TO FOURTH DOWN")
    a, b, c = st.columns(3)
    a.metric("2026 model accuracy", f"{accuracy:.1%}")
    b.metric("Historical games", f"{len(games):,}")
    c.metric("Latest data season", latest_season)
    st.markdown('<div class="section-head">Around the league</div>', unsafe_allow_html=True)
    try:
        standings = calculate_standings(games, latest_season)
        leaders = standings.sort_values(["PCT", "DIFF"], ascending=False).head(5)
        leaders = leaders[["Team", "W", "L", "T", "PCT", "DIFF"]].rename(columns={"PCT": "Win %", "DIFF": "+/−"})
        st.dataframe(leaders, hide_index=True, use_container_width=True, column_config={"Win %": st.column_config.NumberColumn(format="%.3f")})
    except ValueError as error:
        st.info(f"Standings unavailable: {error}")
    st.markdown('<div class="section-head">Next on the schedule</div>', unsafe_allow_html=True)
    try:
        upcoming = get_upcoming_games(load_schedule())
        if upcoming.empty:
            st.info("No future regular-season games were found in the available schedule.")
        else:
            for _, game in upcoming.head(3).iterrows():
                kickoff = game["kickoff"].strftime("%a, %b %d · %I:%M %p ET")
                home, away = game["home_team"], game["away_team"]
                st.markdown(f'<div class="panel"><div class="panel-label">{safe(kickoff)}</div><div class="panel-title">{safe(CODE_NAMES.get(away, away))} <span style="color:#7992a6">at</span> {safe(CODE_NAMES.get(home, home))}</div></div>', unsafe_allow_html=True)
    except (ValueError, KeyError, OSError) as error:
        st.info(f"Schedule preview unavailable: {error}")

elif page == "Game Predictor":
    header("Matchup predictor", "Choose two teams to compare their form and generate a win probability.", "PREDICTIONS")
    if len(available) < 2:
        st.warning("Not enough teams are present in the latest season of games.csv.")
        st.stop()
    left, right = st.columns(2)
    with left:
        away_name = st.selectbox("Away team", available, index=1)
    with right:
        home_name = st.selectbox("Home team", available, index=0)
    if home_name == away_name:
        st.warning("Choose two different teams.")
    else:
        home, away = TEAM_CODES[home_name], TEAM_CODES[away_name]
        winner, home_probability = predict_game(model, team_stats, home, away)
        matchup_card(home, away, home_probability)
        st.markdown('<div class="section-head">Head-to-head statistics</div>', unsafe_allow_html=True)
        h, a = team_stats[home], team_stats[away]
        comparison = pd.DataFrame({
            "Statistic": ["Win percentage", "Points scored / game", "Points allowed / game"],
            away_name: [f"{a[0]:.1%}", f"{a[1]:.1f}", f"{a[2]:.1f}"],
            home_name: [f"{h[0]:.1%}", f"{h[1]:.1f}", f"{h[2]:.1f}"]
        })
        st.dataframe(comparison, hide_index=True, use_container_width=True)
        st.markdown('<div class="section-head">Recent form</div>', unsafe_allow_html=True)
        lcol, rcol = st.columns(2)
        with lcol:
            st.markdown(f"**{away_name} · Last five games**")
            st.dataframe(recent_results(away), hide_index=True, use_container_width=True)
        with rcol:
            st.markdown(f"**{home_name} · Last five games**")
            st.dataframe(recent_results(home), hide_index=True, use_container_width=True)
        with st.expander("What influenced this prediction?"):
            explanation = explain_prediction(model, team_stats, home, away).copy()
            explanation["Statistic"] = explanation["Statistic"].replace(LABELS)
            st.bar_chart(explanation.set_index("Statistic")["Contribution"], horizontal=True)
            st.caption("Positive values favor the home team. Negative values favor the away team. These are changes in predicted probability when one input is replaced with a neutral value, not causal effects.")
            for _, factor in explanation.head(3).iterrows():
                direction = home_name if factor["Contribution"] > 0 else away_name if factor["Contribution"] < 0 else "neither team"
                st.write(f"**{factor['Statistic']}** favors **{direction}** ({factor['Contribution']:+.3f})")

elif page == "Upcoming Games":
    header("Upcoming games", "Browse scheduled matchups and projected win probabilities.", "SCHEDULE")
    show_upcoming_games(model, games, TEAM_CODES)

elif page == "Team Standings":
    header("League standings", "Wins, losses and division rankings across the NFL.", "STANDINGS")
    show_standings(games)

elif page == "Model Insights":
    header(
        "How accurate are our predictions?",
        "Explore how Fourth Down performs, which NFL statistics help, and how the models compare.",
        "UNDERSTANDING THE MODEL"
    )

    st.markdown('<div class="section-head">Our prediction model</div>', unsafe_allow_html=True)
    st.markdown(
        "**Random Forest (minimum leaf size: 25)** was selected because it had the "
        "lowest Brier score during historical validation. It combines predictions "
        "from many decision trees to estimate each team's chance of winning."
    )
    st.caption(
        "A minimum leaf size of 25 means each final group in a decision tree "
        "contains at least 25 training examples. It does not mean the model uses 25 trees."
    )

    st.markdown('<div class="section-head">How did it perform on 2026 games?</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.metric("Correct winner predictions (2026)", f"{accuracy:.1%}")
    b.metric("2026 games evaluated", f"{len(y_test):,}")
    st.caption(
        "Accuracy is the percentage of completed games where the model picked the correct winner. "
        "The model was trained on games through 2025 and evaluated on eligible completed 2026 games. "
        "These are past-game results, not a guarantee about future matchups."
    )

    st.markdown('<div class="section-head">Which NFL statistics matter most?</div>', unsafe_allow_html=True)
    st.write(
        "This chart helps show which statistics the model relies on. "
        "A bigger positive bar means shuffling that statistic made the model's probability predictions worse."
    )
    with st.expander("Explore the most useful statistics", expanded=True):
        importance = get_feature_importance(model).copy()
        if not importance.empty and {"Statistic", "Importance"}.issubset(importance.columns):
            importance["Statistic"] = importance["Statistic"].astype(str).map(
                lambda name: LABELS.get(name, name.replace("_", " ").title())
            )
            importance = importance.sort_values("Importance", ascending=False)
            st.bar_chart(
                importance.set_index("Statistic")["Importance"],
                horizontal=True
            )
            st.caption(
                "Importance is measured as the change in Brier score when one statistic is "
                "randomly shuffled across completed 2026 games. Higher positive values mean "
                "that statistic was more helpful in this evaluation. A negative value does not "
                "mean the statistic hurts a team's chances of winning."
            )
            with st.expander("See the exact feature importance values"):
                display_importance = importance.rename(columns={
                    "Statistic": "NFL statistic",
                    "Importance": "Increase in probability error when shuffled"
                })
                st.dataframe(
                    display_importance,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Increase in probability error when shuffled": st.column_config.NumberColumn(format="%.4f")
                    }
                )
        else:
            st.info("Feature importance values are not available for this model.")

    st.markdown('<div class="section-head">Comparing our prediction models</div>', unsafe_allow_html=True)
    st.write(
        "Fourth Down compared Logistic Regression, Random Forest, and Gradient Boosting "
        "using different settings. The goal was to find a model that predicts both winners "
        "and win probabilities well."
    )
    st.caption(
        "**Accuracy:** Higher is better; it shows how often the winner was predicted correctly. "
        "**Brier score:** Lower is better; it measures the error in predicted win probabilities. "
        "**Log loss:** Lower is better; it penalizes confident incorrect predictions more heavily. "
        "**Validation:** Historical games used to choose a model. "
        "**2025 benchmark:** Separate games used to check performance after selection."
    )
    show_model_comparison()

    st.markdown('<div class="section-head">Can we trust the predicted win percentages?</div>', unsafe_allow_html=True)
    st.write(
        "A model can pick the correct winner but still give an unreliable probability. "
        "This section checks whether its predicted percentages match what happened in real games. "
        "For example, teams given about a 70% chance should win roughly 70% of those games "
        "if the model is well calibrated."
    )
    show_reliability_dashboard()

    st.markdown('<div class="section-head">Where did the model get predictions right or wrong?</div>', unsafe_allow_html=True)
    with st.expander("2026 prediction results by actual winner"):
        actual = pd.Series(y_test).reset_index(drop=True)
        predicted = pd.Series(predictions).reset_index(drop=True)
        confusion = pd.crosstab(actual, predicted, rownames=["Actual"], colnames=["Predicted"])
        confusion = confusion.reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        confusion.index = ["Away team actually won", "Home team actually won"]
        confusion.columns = ["Picked away team", "Picked home team"]
        st.dataframe(confusion, use_container_width=True)
        st.caption(
            "Read across each row to see what the model predicted when that team actually won. "
            "The top-left and bottom-right cells are correct picks. The other two cells "
            "are incorrect picks. Tied games are excluded from this two-outcome evaluation."
        )

    with st.expander("How does Fourth Down make a prediction?"):
        st.markdown(
            "1. **Collect past NFL results:** Use historical games and team statistics.\n"
            "2. **Build pregame features:** Calculate information available before each game, "
            "such as recent performance, Elo, and offensive/defensive efficiency.\n"
            "3. **Compare model options:** Use older seasons for training and validation, "
            "then select the model with the lowest validation Brier score.\n"
            "4. **Check on newer games:** Retrain through 2025 and evaluate on eligible 2026 games.\n"
            "5. **Estimate upcoming matchups:** Output a win probability for each team."
        )

st.divider()
st.caption("Data provided by nflverse. Predictions are generated using historical NFL statistics and are not affiliated with the NFL.")
