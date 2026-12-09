import os
import numpy as np
import pandas as pd
import streamlit as st

DATA = 'data'     # The all stars show up as a default when the website is started.
SKILL = 0.56      # Conclusion from the model.
ALL_STARS_A = ['Shai Gilgeous-Alexander', 'Nikola Jokić', 'Jayson Tatum', 'Anthony Edwards', 'Jalen Brunson']
ALL_STARS_B = ['Giannis Antetokounmpo', 'Luka Dončić', 'Stephen Curry', 'Kevin Durant', 'LeBron James']

def load_players(): # Builds the table of players with 20+ games
    shots = pd.read_csv(os.path.join(DATA, 'shot_predictions_2024-25.csv'), usecols=['PLAYER_ID', 'PLAYER_NAME', 'SHOT_VALUE', 'MADE', 'P_GB'])
    logs = pd.read_csv(os.path.join(DATA, 'gamelogs_2024-25.csv')).sort_values('GAME_DATE')

    shots['IS3'] = (shots['SHOT_VALUE'] == 3).astype(int)
    overall = shots.groupby('PLAYER_ID').agg(name=('PLAYER_NAME', 'first'), three_rate=('IS3', 'mean'))
    twos = shots[shots['IS3'] == 0].groupby('PLAYER_ID').agg(xfg2=('P_GB', 'mean'), fg2=('MADE', 'mean'))
    threes = shots[shots['IS3'] == 1].groupby('PLAYER_ID').agg(xfg3=('P_GB', 'mean'), fg3=('MADE', 'mean'), n3=('MADE', 'size'))
    per_game = logs.groupby('PLAYER_ID').agg(team=('TEAM_NAME', 'last'), games=('GAME_ID', 'nunique'),
                                             mpg=('MIN', 'mean'), ppg=('PTS', 'mean'),
                                             rpg=('REB', 'mean'), apg=('AST', 'mean'),
                                             fga_pg=('FGA', 'mean'), fta_pg=('FTA', 'mean'),
                                             ftm=('FTM', 'sum'), fta=('FTA', 'sum'))

    players = overall.join(twos).join(threes).join(per_game, how='inner')
    players = players[players['games'] >= 20].fillna({'xfg2': 0, 'fg2': 0, 'xfg3': 0, 'fg3': 0, 'n3': 0})
    players['ft_pct'] = np.where(players['fta'] > 0, players['ftm'] / players['fta'].clip(lower=1), 0.75)
    players['fg3'] = np.where(players['n3'] < 20, players['xfg3'], players['fg3'])
    players = players.reset_index()

    team_games = logs.groupby(['GAME_ID', 'TEAM_ID'])[['FGA', 'FTA']].sum()
    misses = (logs['FGA'] - logs['FGM']).sum()
    rates = {
        'fga': team_games['FGA'].mean(),
        'fta': team_games['FTA'].mean(),
        'oreb': logs['OREB'].sum() / misses,
        'dreb': logs['DREB'].sum() / misses,
        'ast': logs['AST'].sum() / logs['FGM'].sum(),
    }
    return players, rates


def team_minutes(team):
    m = team['mpg'].to_numpy(dtype=float)
    for _ in range(100):
        m = np.minimum(m * 240 / m.sum(), 48)
    return m
# Gets each player's average minutes per game and scales them so each team has 240 total min
# (48 x 5)

def sim_shots(team, minutes, w, n, rng):
    p2 = (team['xfg2'] + w * (team['fg2'] - team['xfg2'])).clip(0, 1).to_numpy()
    p3 = (team['xfg3'] + w * (team['fg3'] - team['xfg3'])).clip(0, 1).to_numpy()
    fga_want = (team['fga_pg'] / team['mpg']).to_numpy() * minutes
    fta_want = (team['fta_pg'] / team['mpg']).to_numpy() * minutes
    scale = minutes.sum() / 240
    fga_rate = fga_want / fga_want.sum() * RATES['fga'] * scale
    fta_rate = fta_want / fta_want.sum() * RATES['fta'] * scale
    fga = rng.multinomial(round(fga_rate.sum()), fga_rate / fga_rate.sum(), size=n)
    fg3a = rng.binomial(fga, team['three_rate'].to_numpy())
    fg2m = rng.binomial(fga - fg3a, p2)
    fg3m = rng.binomial(fg3a, p3)
    fta = rng.poisson(fta_rate, (n, len(team))) # Random based around the player's average
    ftm = rng.binomial(fta, team['ft_pct'].to_numpy()) # Just uses established ft%
    return {'PTS': 2 * fg2m + 3 * fg3m + ftm, 'FGM': fg2m + fg3m, 'FGA': fga,
            '3PM': fg3m, '3PA': fg3a, 'FTM': ftm, 'FTA': fta}


def split(totals, weights, rng):
    return rng.multinomial(totals, weights / weights.sum())
#Takes a teams total stats and distruibutes them to players using their averages as weights

def simulate(team_a, team_b, w, n): # Sims each game
    rng = np.random.default_rng()
    min_a, min_b = team_minutes(team_a), team_minutes(team_b)
    a = sim_shots(team_a, min_a, w, n, rng)
    b = sim_shots(team_b, min_b, w, n, rng)
    for _ in range(10):
        tied = a['PTS'].sum(1) == b['PTS'].sum(1)
        if not tied.any():
            break
        extra_a = sim_shots(team_a, min_a * 5 / 48, w, tied.sum(), rng)
        extra_b = sim_shots(team_b, min_b * 5 / 48, w, tied.sum(), rng)
        for k in a:
            a[k][tied] += extra_a[k]
            b[k][tied] += extra_b[k]

    miss_a = (a['FGA'] - a['FGM']).sum(1)
    miss_b = (b['FGA'] - b['FGM']).sum(1)
    for s, team, minutes, own_miss, opp_miss in [(a, team_a, min_a, miss_a, miss_b), (b, team_b, min_b, miss_b, miss_a)]:
        team_reb = rng.binomial(own_miss, RATES['oreb']) + rng.binomial(opp_miss, RATES['dreb'])
        team_ast = rng.binomial(s['FGM'].sum(1), RATES['ast'])
        s['REB'] = split(team_reb, (team['rpg'] / team['mpg']).to_numpy() * minutes, rng)
        s['AST'] = split(team_ast, (team['apg'] / team['mpg']).to_numpy() * minutes, rng)
        s['MIN'] = np.tile(minutes, (n, 1))
    return a, b


def box_score(team, s, g): # Builds the post game table
    box = pd.DataFrame({
        'Player': team['name'].to_numpy(),
        'MIN': s['MIN'][g].round().astype(int),
        'PTS': s['PTS'][g],
        'REB': s['REB'][g],
        'AST': s['AST'][g],
        'FG': [f'{m}-{a}' for m, a in zip(s['FGM'][g], s['FGA'][g])],
        '3PT': [f'{m}-{a}' for m, a in zip(s['3PM'][g], s['3PA'][g])],
        'FT': [f'{m}-{a}' for m, a in zip(s['FTM'][g], s['FTA'][g])],
    }).sort_values('MIN', ascending=False)
    total = {'Player': 'TOTAL', 'MIN': 240, 'PTS': s['PTS'][g].sum(), 'REB': s['REB'][g].sum(), 'AST': s['AST'][g].sum(),
             'FG': f"{s['FGM'][g].sum()}-{s['FGA'][g].sum()}",
             '3PT': f"{s['3PM'][g].sum()}-{s['3PA'][g].sum()}",
             'FT': f"{s['FTM'][g].sum()}-{s['FTA'][g].sum()}"}
    return pd.concat([box, pd.DataFrame([total])], ignore_index=True)


def squad(names):
    return players.set_index('name').loc[names].reset_index()


def roster(team_name): # Top 10 on each team by minutes
    return players[players['team'] == team_name].sort_values('mpg', ascending=False).head(10)['name'].tolist()

def show_game(a, b, g): # Shows the box score
    st.subheader(name_a)
    st.dataframe(box_score(team_a, a, g), hide_index=True)
    st.subheader(name_b)
    st.dataframe(box_score(team_b, b, g), hide_index=True)

players, RATES = st.cache_data(load_players)() # Loads players so each sim doesn't reread the entire csv
names = sorted(players['name'])
teams = sorted(players['team'].unique())

st.title('NBA Simulation Sandbox')
st.write('Pick a real team (24/25 season) or build your own, then simulate.')

col_a, col_b = st.columns(2)
preset_a = col_a.selectbox('Team A', ['Custom'] + teams)
preset_b = col_b.selectbox('Team B', ['Custom'] + teams)
team_a_names = col_a.multiselect('Team A players', names, max_selections=10, key=f'a_{preset_a}',
                                 default=ALL_STARS_A if preset_a == 'Custom' else roster(preset_a))
team_b_names = col_b.multiselect('Team B players', names, max_selections=10, key=f'b_{preset_b}',
                                 default=ALL_STARS_B if preset_b == 'Custom' else roster(preset_b))

if len(team_a_names) < 5 or len(team_b_names) < 5:
    st.warning('Pick at least 5 players for each team.')
    st.stop()

if set(team_a_names) & set(team_b_names):
    st.warning('A player can only be on one team.')
    st.stop()

team_a = squad(team_a_names)
team_b = squad(team_b_names)
name_a = 'Team A' if preset_a == 'Custom' else preset_a
name_b = 'Team B' if preset_b == 'Custom' else preset_b

tab_game, tab_series, tab_many = st.tabs(['Single Game', 'Playoff Series', 'Multi-game Sim'])
# Creates a tab for each mode
# Single Game just gives a box score
# Playoff Series is best of 7
# Multi sim is as many games as you want, returns win %
# Claude helped fix this cell after I completely broke it
with tab_game:
    if st.button('Simulate one game'):
        a, b = simulate(team_a, team_b, SKILL, 1)
        st.header(f"{name_a} {a['PTS'][0].sum()} - {b['PTS'][0].sum()} {name_b}")
        show_game(a, b, 0)

with tab_series:
    if st.button('Simulate a best-of-7 series'):
        a, b = simulate(team_a, team_b, SKILL, 7)
        wins_a, wins_b, g = 0, 0, 0
        while wins_a < 4 and wins_b < 4:
            score_a, score_b = a['PTS'][g].sum(), b['PTS'][g].sum()
            if score_a > score_b:
                wins_a += 1
            else:
                wins_b += 1
            with st.expander(f'Game {g + 1}: {name_a} {score_a} - {score_b} {name_b}'):
                show_game(a, b, g)
            g += 1
        winner = name_a if wins_a == 4 else name_b
        st.header(f'{winner} win the series {max(wins_a, wins_b)}-{min(wins_a, wins_b)}')

with tab_many:
    n_games = st.number_input('Number of games', min_value=100, max_value=10000, value=1000, step=100) # No need for over 10000
    if st.button(f'Simulate {n_games:,} games'):
        a, b = simulate(team_a, team_b, SKILL, n_games)
        score_a, score_b = a['PTS'].sum(1), b['PTS'].sum(1)
        win_a = np.mean(score_a > score_b)

        col_1, col_2 = st.columns(2)
        col_1.metric(f'{name_a} win %', f'{win_a:.1%}')
        col_2.metric(f'{name_b} win %', f'{1 - win_a:.1%}')
        st.write(f'Average score: {name_a} {score_a.mean():.1f} - {score_b.mean():.1f} {name_b}')

        for name, team, s in [(name_a, team_a, a), (name_b, team_b, b)]:
            st.subheader(f'{name} averages per game')
            st.dataframe(pd.DataFrame({
                'Player': team['name'],
                'MIN': s['MIN'][0].round(1),
                'PTS': s['PTS'].mean(0).round(1),
                'REB': s['REB'].mean(0).round(1),
                'AST': s['AST'].mean(0).round(1),
                'FG%': (100 * s['FGM'].sum(0) / np.maximum(s['FGA'].sum(0), 1)).round(1),
            }).sort_values('MIN', ascending=False), hide_index=True)