from collections import defaultdict
from pathlib import Path
import math
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BASE = ['win_pct','avg_scored','avg_allowed','last5_win_pct','last5_margin','schedule_strength','season_margin']
EXTRA = ['elo','weighted_margin','weighted_win_pct','off_epa','def_epa']
FEATURES = [f'{side}_{name}' for name in BASE + EXTRA for side in ('home','away')] + ['home_rest_days','away_rest_days']
STAT_NAMES = BASE + EXTRA
ELO_START, ELO_K, ELO_HOME = 1500., 20., 55.


SCHEDULE_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
REFRESH_SECONDS = 6 * 60 * 60


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def _online_schedule():
    return pd.read_csv(SCHEDULE_URL, low_memory=False)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def _online_epa(season):
    # nflverse EPA is from the offense's perspective. Defensive EPA here is EPA allowed.
    columns = ['game_id', 'posteam', 'defteam', 'epa', 'season_type']
    plays = pd.read_csv(PBP_URL.format(season=season), usecols=lambda c: c in columns, low_memory=False)
    needed = {'game_id', 'posteam', 'defteam', 'epa'}
    if not needed.issubset(plays.columns):
        raise ValueError('nflverse play-by-play is missing EPA fields')
    if 'season_type' in plays:
        plays = plays[plays['season_type'].isin(['REG', 'Reg', 'REGULAR'])]
    plays = plays.dropna(subset=['game_id', 'posteam', 'defteam', 'epa']).copy()
    plays['epa'] = pd.to_numeric(plays['epa'], errors='coerce')
    plays = plays.dropna(subset=['epa'])
    offense = plays.groupby(['game_id', 'posteam'])['epa'].mean()
    defense = plays.groupby(['game_id', 'defteam'])['epa'].mean()
    return offense, defense


def load_data():
    path = ROOT / 'data' / 'games.csv'
    local = pd.read_csv(path, low_memory=False) if path.exists() else None
    try:
        online = _online_schedule()
        required = {'game_id', 'season', 'week', 'gameday', 'game_type', 'home_score', 'away_score'}
        if not required.issubset(online.columns):
            raise ValueError('Schedule missing required fields')
        if local is not None:
            # Keep local historical games, but prefer fresh nflverse results for duplicates.
            df = pd.concat([local, online], ignore_index=True).drop_duplicates('game_id', keep='last')
        else:
            df = online
    except Exception as exc:
        if local is None:
            raise RuntimeError('Could not download nflverse schedule and no local data/games.csv exists') from exc
        df = local
    df = df[(pd.to_numeric(df['season'], errors='coerce') >= 2020) & (df['game_type'] == 'REG')].copy()
    df['gameday'] = pd.to_datetime(df['gameday'], errors='coerce')
    df['home_score'] = pd.to_numeric(df['home_score'], errors='coerce')
    df['away_score'] = pd.to_numeric(df['away_score'], errors='coerce')
    df = df.dropna(subset=['home_score', 'away_score', 'gameday'])
    return df.sort_values(['season', 'week', 'gameday', 'game_id']).reset_index(drop=True)


def load_epa():
    path = ROOT / 'data' / 'epa_games.csv'
    needed = {'game_id', 'home_off_epa', 'away_off_epa', 'home_def_epa', 'away_def_epa'}
    if path.exists():
        frame = pd.read_csv(path)
        if not needed.issubset(frame.columns):
            raise ValueError(f'epa_games.csv missing columns: {needed - set(frame.columns)}')
        frame['game_id'] = frame['game_id'].astype(str)
    else:
        frame = pd.DataFrame(columns=list(needed))

    # Refresh the current season's EPA without rewriting committed CSV files.
    # Earlier seasons retain their original EPA values for consistent model training.
    try:
        games = load_data()
        season = int(games['season'].max())
        season_games = games[games['season'] == season]
        offense, defense = _online_epa(season)
        updates = []
        for _, game in season_games.iterrows():
            game_id = str(game['game_id'])
            home, away = game['home_team'], game['away_team']
            updates.append({
                'game_id': game_id,
                'home_off_epa': offense.get((game_id, home), float('nan')),
                'away_off_epa': offense.get((game_id, away), float('nan')),
                'home_def_epa': defense.get((game_id, home), float('nan')),
                'away_def_epa': defense.get((game_id, away), float('nan')),
            })
        if updates:
            frame = pd.concat([frame, pd.DataFrame(updates)], ignore_index=True)
            # Do not replace existing values with NaNs when PBP is not ready.
            frame = frame.groupby('game_id', as_index=False).last()
    except Exception:
        # Keep local EPA data if nflverse is temporarily unavailable.
        pass
    return frame.drop_duplicates('game_id').set_index('game_id')[list(needed - {'game_id'})].to_dict('index')


def new_stats():
    return {'games':0,'wins':0.,'scored':0.,'allowed':0.,'recent':[], 'opponent_strengths':[], 'epa_off':[], 'epa_def':[]}


def get_stats(s, elo=ELO_START):
    n = s['games']
    recent = s['recent'][-5:]
    # Exponential decay: latest completed game gets highest weight.
    all_recent = s['recent'][-8:]
    weights = [0.75 ** (len(all_recent)-1-i) for i in range(len(all_recent))]
    weighted_margin = sum(w * r[1] for w,r in zip(weights,all_recent))/sum(weights) if weights else 0.
    weighted_win = sum(w * r[0] for w,r in zip(weights,all_recent))/sum(weights) if weights else 0.5
    return [s['wins']/n if n else 0.5,
            s['scored']/n if n else 22.,
            s['allowed']/n if n else 22.,
            sum(r[0] for r in recent)/len(recent) if recent else 0.5,
            sum(r[1] for r in recent)/len(recent) if recent else 0.,
            sum(s['opponent_strengths'])/len(s['opponent_strengths']) if s['opponent_strengths'] else 0.5,
            (s['scored']-s['allowed'])/n if n else 0.,
            float(elo), weighted_margin, weighted_win,
            sum(s['epa_off'][-8:])/len(s['epa_off'][-8:]) if s['epa_off'] else 0.,
            sum(s['epa_def'][-8:])/len(s['epa_def'][-8:]) if s['epa_def'] else 0.]


def _rest(game, key):
    value = game.get(key, 7)
    try:
        value = float(value)
        return value if math.isfinite(value) and 0 <= value <= 30 else 7.
    except (ValueError, TypeError):
        return 7.


def _row(home, away, home_rest=7, away_rest=7):
    row = {}
    for side, vals in (('home',home),('away',away)):
        row.update({f'{side}_{key}':float(value) for key,value in zip(STAT_NAMES, vals)})
    row.update(home_rest_days=float(home_rest), away_rest_days=float(away_rest))
    return row


def _run(df, collect=False):
    epa = load_epa()
    records = []
    ratings = defaultdict(lambda:ELO_START)
    last_stats = {}
    last_season = None
    for season, season_df in df.groupby('season',sort=True):
        if last_season is not None:
            ratings = defaultdict(lambda:ELO_START, {team:ELO_START+0.67*(rating-ELO_START) for team,rating in ratings.items()})
        stats = defaultdict(new_stats)
        for week, week_df in season_df.groupby('week',sort=True):
            pending = []
            for _,game in week_df.iterrows():
                h,a = game['home_team'],game['away_team']
                hv,av = get_stats(stats[h],ratings[h]),get_stats(stats[a],ratings[a])
                hs,aws = float(game['home_score']),float(game['away_score'])
                if collect and hs != aws:
                    records.append({**_row(hv,av,_rest(game,'home_rest'),_rest(game,'away_rest')),
                                    'season':int(season),'week':int(week),'home_win':int(hs>aws)})
                pending.append((game,h,a,hs,aws,hv[0],av[0],ratings[h],ratings[a]))
            # Update only after every game in the week has pregame features.
            for game,h,a,hs,aws,h_win,a_win,h_rating,a_rating in pending:
                expected_h = 1/(1+10**((a_rating-h_rating-ELO_HOME)/400))
                actual_h = 1. if hs>aws else 0. if hs<aws else 0.5
                change = ELO_K*(actual_h-expected_h)
                ratings[h] += change
                ratings[a] -= change
                details = epa.get(str(game['game_id']),{})
                for team, scored,allowed,opponent_strength,off_key,def_key in (
                    (h,hs,aws,a_win,'home_off_epa','home_def_epa'),
                    (a,aws,hs,h_win,'away_off_epa','away_def_epa')):
                    s = stats[team]
                    s['games'] += 1
                    s['wins'] += 1 if scored>allowed else 0.5 if scored==allowed else 0
                    s['scored'] += scored
                    s['allowed'] += allowed
                    s['recent'].append((1 if scored>allowed else 0.5 if scored==allowed else 0,scored-allowed))
                    s['opponent_strengths'].append(opponent_strength)
                    for field, key in (('epa_off',off_key),('epa_def',def_key)):
                        value = details.get(key)
                        if value is not None and pd.notna(value):
                            s[field].append(float(value))
        last_stats = {team:get_stats(s,ratings[team]) for team,s in stats.items()}
        last_season = season
    return pd.DataFrame(records),last_stats


def prepare_data(df):
    return _run(df,collect=True)[0]


def current_team_stats(df):
    return _run(df,collect=False)[1] if not df.empty else {}


def current_rest_days(df):
    if df.empty: return {}
    games = df[df['season']==df['season'].max()]
    result = {}
    for _,game in games.iterrows():
        for team in (game['home_team'],game['away_team']): result[team]=game['gameday']
    return result

if __name__=='__main__':
    games=load_data()
    print(prepare_data(games).head().to_string(index=False))
    print('EPA file present:',(ROOT/'data'/'epa_games.csv').exists())
