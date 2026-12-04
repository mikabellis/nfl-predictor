"""Create data/epa_games.csv from nflverse play-by-play parquet files.
Run: python build_epa.py --download
Or place play_by_play_2020.parquet ... play_by_play_2026.parquet in data/pbp/ first.
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
URL='https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet'


def build(download=False, start=2020, end=2026):
    folder=ROOT/'data'/'pbp'
    folder.mkdir(parents=True,exist_ok=True)
    all_games=[]
    for year in range(start,end+1):
        path=folder/f'play_by_play_{year}.parquet'
        if not path.exists():
            if not download:
                print(f'Skipping {year}: {path} not found (use --download)')
                continue
            import requests
            print(f'Downloading {year} play-by-play data (can be large)...',flush=True)
            try:
                with requests.get(URL.format(year=year),stream=True,timeout=90) as response:
                    response.raise_for_status()
                    with path.open('wb') as output:
                        for chunk in response.iter_content(chunk_size=1024*1024):
                            if chunk: output.write(chunk)
            except Exception as error:
                path.unlink(missing_ok=True)
                print(f'Unable to download {year}: {error}')
                continue
        try:
            frame=pd.read_parquet(path,columns=['game_id','season_type','play_type','posteam','defteam','home_team','away_team','epa'])
        except Exception as error:
            print(f'Unable to read {year}: {error}')
            continue
        frame=frame[(frame['season_type']=='REG') & frame['play_type'].isin(['run','pass'])].copy()
        frame['epa']=pd.to_numeric(frame['epa'],errors='coerce')
        frame=frame.dropna(subset=['game_id','posteam','defteam','epa'])
        if frame.empty: continue
        offense=frame.groupby(['game_id','posteam'],as_index=False)['epa'].mean()
        defense=frame.groupby(['game_id','defteam'],as_index=False)['epa'].mean()
        matchup=frame.groupby('game_id',as_index=False)[['home_team','away_team']].first()
        for _,game in matchup.iterrows():
            gid=game['game_id']; home=game['home_team']; away=game['away_team']
            o=offense[offense['game_id']==gid].set_index('posteam')['epa']
            d=defense[defense['game_id']==gid].set_index('defteam')['epa']
            all_games.append({'game_id':gid,'home_off_epa':o.get(home,float('nan')),
                              'away_off_epa':o.get(away,float('nan')),
                              'home_def_epa':d.get(home,float('nan')),
                              'away_def_epa':d.get(away,float('nan'))})
        print(f'Processed {year}: {len(matchup)} games',flush=True)
    if not all_games: raise RuntimeError('No EPA games processed. Check parquet files or network.')
    out=ROOT/'data'/'epa_games.csv'
    pd.DataFrame(all_games).drop_duplicates('game_id').to_csv(out,index=False)
    print(f'Saved {len(all_games)} games to {out}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--start',type=int,default=2020)
    parser.add_argument('--end',type=int,default=2026)
    args=parser.parse_args()
    build(args.download,args.start,args.end)
