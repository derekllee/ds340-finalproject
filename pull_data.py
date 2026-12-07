# AI-assisted (Claude): one-time data pull for the DS 340 project.
# Run this on your own computer (NBA.com blocks Colab's servers).
# It saves CSVs into a "data" folder next to this script, which is inside
# your Google Drive project folder, so Colab can read them afterward.
#
# NBA.com returns at most 102,400 rows per request, fewer than one season's
# shots, so shots are pulled one month at a time and combined.
import os, time
import pandas as pd
from nba_api.stats.endpoints import shotchartdetail, leaguegamelog

SEASONS = ['2021-22', '2022-23', '2023-24', '2024-25', '2025-26']
ROW_CAP = 102_400
FULL_SEASON_MIN_SHOTS = 150_000   # a full season has roughly 200,000+ shots
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

def fetch_with_retry(make_request, tries=5, wait=10):
    for attempt in range(1, tries + 1):
        try:
            return make_request()
        except Exception as e:
            print(f'  attempt {attempt} failed: {type(e).__name__}: {e}')
            if attempt == tries:
                raise
            time.sleep(wait * attempt)

def season_months(season):
    """(first day, last day) of each month from October through April."""
    start_year = int(season[:4])
    months = []
    for i in range(7):  # Oct, Nov, Dec, Jan, Feb, Mar, Apr
        first = pd.Timestamp(year=start_year, month=10, day=1) + pd.DateOffset(months=i)
        last = first + pd.offsets.MonthEnd(0)
        months.append((first, last))
    return months

def pull_shots(season):
    parts = []
    for first, last in season_months(season):
        print(f'  {first:%b %Y}...', end=' ', flush=True)
        resp = fetch_with_retry(lambda: shotchartdetail.ShotChartDetail(
            team_id=0, player_id=0, season_nullable=season,
            season_type_all_star='Regular Season', context_measure_simple='FGA',
            date_from_nullable=f'{first:%m/%d/%Y}', date_to_nullable=f'{last:%m/%d/%Y}',
            timeout=120))
        df = resp.get_data_frames()[0]
        print(f'{len(df):,} shots')
        if len(df) >= ROW_CAP:
            raise RuntimeError(f'{first:%b %Y} hit the {ROW_CAP:,}-row limit; split it into smaller date ranges')
        parts.append(df)
        time.sleep(3)
    shots = pd.concat(parts, ignore_index=True).drop_duplicates(subset=['GAME_ID', 'GAME_EVENT_ID'])
    return shots

for season in SEASONS:
    path = os.path.join(DATA_DIR, f'shots_{season}.csv')
    if os.path.exists(path) and len(pd.read_csv(path, usecols=['GAME_ID'])) >= FULL_SEASON_MIN_SHOTS:
        print(f'{season} shots already complete, skipping')
    else:
        print(f'Pulling shots for {season} month by month:')
        df = pull_shots(season)
        df.to_csv(path, index=False)
        print(f'  saved {len(df):,} shots from {df["GAME_ID"].nunique():,} games')

    path = os.path.join(DATA_DIR, f'gamelogs_{season}.csv')
    if os.path.exists(path):
        print(f'{season} game logs already saved, skipping')
    else:
        print(f'Pulling player game logs for {season}...')
        resp = fetch_with_retry(lambda: leaguegamelog.LeagueGameLog(
            season=season, season_type_all_star='Regular Season',
            player_or_team_abbreviation='P', timeout=120))
        df = resp.get_data_frames()[0]
        df.to_csv(path, index=False)
        print(f'  saved {len(df):,} player-games')
        time.sleep(3)

print('Done. Files are in', DATA_DIR)
