# Expected Shooting Stats in the NBA

DS 340 (Fall 2026) final project by **Derek Lee** and **Marco Vuono**. README.md was created by AI (Claude).

| Notebook | Open |
| --- | --- |
| Main pipeline (`DS340_finalProject.ipynb`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/derekllee/ds340-finalproject/blob/main/DS340_finalProject.ipynb) |
| Simulation sandbox (`DS340_sandbox.ipynb`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/derekllee/ds340-finalproject/blob/main/DS340_sandbox.ipynb) |

Raw field goal percentage mixes two things: how good a player's shots are and how well he converts them. We build a Statcast-style expected-points model that gives every NBA shot a make probability from where and how it was taken, then compare each player's actual points to the points the model expects. We use that model for three experiments and a game simulator:

1. **Skill or luck:** does a player's shooting above or below expected carry over to the next season?
2. **LSTM forecaster:** does a sequence model that reads a player's last 10 games forecast his next 5 games of scoring better than simple averages and a linear model on the same inputs?
3. **Zero-shot LLM:** can an LLM, given an anonymized text description of a shot, estimate its make probability as well as the trained models, and does adding the player's name change its answer?
4. **Simulation sandbox:** can a game simulated from the model's expected shooting produce box scores and team totals that look like real NBA games? A Streamlit app lets you pick real rosters or build your own teams and simulate games, series, or thousands of games.

The full write-up is in `DS340 Final Paper Draft_ Expected Points in the NBA.pdf`.

## Headline results

**Shot models** (tested once on 2024-25, 219,527 shots; lower log loss and Brier are better):

| Model | Log loss | Brier | AUC | Accuracy |
| --- | --- | --- | --- | --- |
| League average | 0.6910 | 0.2489 | 0.500 | 53.3% |
| Zone average | 0.6575 | 0.2326 | 0.634 | 62.4% |
| Logistic regression | 0.6407 | 0.2257 | 0.653 | 62.9% |
| Gradient boosting | **0.6357** | **0.2236** | **0.661** | **63.2%** |

Location alone gives the largest gain, and gradient boosting is best on every metric. It is well calibrated: it expected 238,192 field goal points in 2024-25, and players scored 238,436.

**Skill or luck:** a player's points per shot above expected correlates 0.61 (2023-24 to 2024-25) and 0.57 (2024-25 to 2025-26) with the same number the next season, with 95% bootstrap intervals well above zero. Shooting above or below expected is largely a repeatable skill, and the fitted slope says a player keeps about 56% of his surplus.

**LSTM forecaster** (2025-26 test, 19,176 windows from 470 players): the LSTM's MAE of 2.60 points beats the season average (2.71), the last-10 average (2.73), and the last-10 expected-points average (2.69), all with intervals that exclude zero. It ties Ridge regression on the same 10-game window (2.61), and a points-only LSTM does no better than an average, so the gain comes from the richer inputs, not from reading the games in order.

**Zero-shot LLM** (Claude Haiku 5.5, 500 anonymized 2024-25 shots): log loss 0.658 against 0.640 for gradient boosting and 0.690 for the league average on the same shots, so it recovers about 64% of the trained model's gain with no training, and its probabilities correlate 0.81 with gradient boosting's. Adding the player's name moved its estimates by only 0.021 on average.

**Simulation sandbox:** with each team's top 10 players by minutes, simulated team totals match real 2024-25 games (points 113.7 vs 113.8, rebounds 44.1 vs 44.1, assists 26.5 vs 26.5 per game). In five real matchups simulated 2,000 times each, win shares stay close to even when every player shoots exactly as the model expects, and widen once each player's own shotmaking is added:

| Matchup | Expected only | Skill-adjusted (56%) | Actual shooting |
| --- | --- | --- | --- |
| Celtics vs Wizards | 53.0% | 64.1% | 73.6% |
| Thunder vs Jazz | 52.9% | 63.0% | 65.4% |
| Cavaliers vs Hornets | 59.3% | 70.9% | 81.0% |
| Nuggets vs Nets | 51.6% | 65.8% | 76.6% |
| Knicks vs Pacers | 55.0% | 52.8% | 47.2% |

In the simulator, shotmaking separates teams more than shot selection does. The simulator draws fresh random numbers on every run, so these percentages move by a point or two each time.

## Repository contents

| Path | What it is |
| --- | --- |
| `DS340_finalProject.ipynb` | The full pipeline: data loading, features, shot models, expected points, skill-or-luck test, LSTM forecaster, LLM experiment, figures |
| `DS340_sandbox.ipynb` | Builds the player table for the simulator, runs the validation checks above, then launches the Streamlit app from Colab |
| `app.py` | The Streamlit app: single games with box scores, best-of-7 series, and win percentages over many games |
| `pull_data.py` | One-time download of shots and game logs from NBA.com (run on a laptop; see below) |
| `data/shots_<season>.csv` | Every regular-season field goal attempt, one row per shot, 2021-22 to 2025-26 (about 1.09 million shots) |
| `data/gamelogs_<season>.csv` | One row per player per game, same seasons |
| `data/shot_predictions_2024-25.csv` | Every 2024-25 test shot with each model's make probability (`P_ZONE`, `P_LR`, `P_GB`) and expected points; the simulator reads this file |
| `data/gamelogs_clean.csv`, `data/player_xpts_2024-25.csv` | Intermediate files the main notebook writes for later sections |
| `results/` | Every result table in the paper, as CSV, including the cached LLM answers (`llm_predictions.csv`) |
| `figures/` | Every figure in the paper, as PNG |
| `DS340 Final Paper Draft_ Expected Points in the NBA.pdf` | The paper |
| Other `*.pdf`, `*.gdoc` | Course instructions and our project proposals |

Shots per season in `data/`:

| Season | Shots | FG% |
| --- | --- | --- |
| 2021-22 | 216,722 | 46.1% |
| 2022-23 | 217,220 | 47.5% |
| 2023-24 | 218,700 | 47.4% |
| 2024-25 | 219,527 | 46.7% |
| 2025-26 | 219,160 | 47.1% |

## Main notebook map

| Section | What it does | Writes |
| --- | --- | --- |
| Setup | Picks the data folder (Google Drive or a fresh clone), sets seasons and the random seed (340) | |
| 1. Load the data | Reads the CSVs in `data/` (downloads only if a file is missing) | |
| 2. Clean the shots and build features | Shot location, zone, distance, action type, game clock, home or away, and the opponent's FG% allowed using only earlier games | |
| 3. Expected-shot models | Zone average, logistic regression (C tuned), gradient boosting (learning rate and leaf count tuned); train 2021-23, tune 2023-24, test 2024-25 | `results/shot_model_results.csv`, `results/param_search_logreg.csv`, `results/param_search_gb.csv`, `figures/calibration.png` |
| 4. Expected points | P(make) times shot value per shot; over- and underperformers with 300+ shots | `results/player_xpts_2024-25.csv`, `data/shot_predictions_2024-25.csv` |
| 5. Game logs | Cleans game logs and adds days of rest | `data/gamelogs_clean.csv` |
| 6. Skill or luck | Year-to-year correlations with bootstrap intervals | `results/season_to_season.csv`, `figures/season_to_season.png` |
| 7. LSTM forecaster | 10-game windows, 5-game targets; hidden size tuned; compared with averages and Ridge; window-length and input variations | `results/param_search_lstm.csv`, `results/lstm_forecast_results.csv`, `results/lstm_variations.csv`, `figures/lstm_forecast_mae.png` |
| 8. Zero-shot LLM | Anonymized shot descriptions sent to `claude-haiku-5-5`, scored like the shot models; a named vs anonymous probe | `results/llm_predictions.csv`, `results/llm_results.csv`, `results/llm_named_vs_anonymous.csv` |
| 9. All results | Lists everything in `results/` and `figures/` | |

## How the simulator works

For each player, the simulator takes his 2024-25 expected FG% on twos and threes from the gradient boosting model, his actual FG%, his three-point rate, free throw percentage, and per-minute shots, free throws, rebounds, and assists. His make probability in a simulated game is

`expected FG% + w × (actual FG% − expected FG%)`

where `w = 0` gives pure expected shooting, `w = 1` gives his real 2024-25 shooting, and the app's default `w = 0.56` is the share of over-performance that carried over from one season to the next in the skill-or-luck test. Minutes come from each player's average, scaled so a team plays 240 minutes. Team shot and free throw volume match the 2024-25 league average, rebounds and assists follow league rates and are split by each player's per-minute share, and tied games go to overtime. Players need 20 or more games in 2024-25 to be selectable.

## How to run

The data is already in `data/`, so you don't need to download anything.

**Main notebook in Google Colab (recommended):**

1. Click the first "Open in Colab" badge above, or in Colab choose File > Open notebook > GitHub and paste this repository's URL.
2. **In the first code cell, set `USE_DRIVE = False`.** The notebook then clones this repository into the Colab session and reads `data/` from it. With `USE_DRIVE = True` it looks for the authors' Google Drive folder, which other accounts don't have.
3. Choose Runtime > Run all. A CPU runtime is enough. A full run takes roughly 20 to 30 minutes, most of it fitting the shot models on 652,642 shots and training the LSTMs.

**Simulation sandbox in Google Colab:**

1. Click the second "Open in Colab" badge above.
2. Choose Runtime > Run all. The first cell clones this repository (`USE_GITHUB = True`), the middle cells print the validation checks, and the last cells install Streamlit and open the app in a new browser window after about a minute.
3. Run the final cell to stop the app when you're done.

**Locally:**

```
git clone https://github.com/derekllee/ds340-finalproject
cd ds340-finalproject
pip install numpy pandas scikit-learn matplotlib torch nba_api jupyter anthropic streamlit
jupyter notebook DS340_finalProject.ipynb
```

Outside Colab the notebook reads `data/` from the current folder. The data files total about 270 MB. To run the app locally, from the same folder:

```
streamlit run app.py
```

**The LLM experiment (section 8)** reuses the saved answers in `results/llm_predictions.csv` by default (`RUN_LLM = False`), so it scores the LLM without an API key. To query the model again, add an Anthropic API key (in Colab, a secret named `ANTHROPIC_API_KEY` from the key icon in the left sidebar with Notebook access switched on; locally, the `ANTHROPIC_API_KEY` environment variable) and set `RUN_LLM = True`. It only sends requests for shots not already in the cache. The model runs with thinking turned off; Claude Haiku 5.5 does not accept a temperature setting, so a fresh run can give slightly different answers.

## Re-downloading the data (optional)

NBA.com blocks requests from Colab's servers and returns at most 102,400 rows per request, about half a season of shots. `pull_data.py` downloads shots one month at a time from your own computer:

```
pip install nba_api pandas
python pull_data.py
```

It skips any season already on disk, and stops with an error if a month ever hits the row limit instead of saving a truncated season.

## Data source

NBA.com statistics via the [`nba_api`](https://github.com/swar/nba_api) Python package: the `ShotChartDetail` endpoint (one row per field goal attempt, with court coordinates, zone, and shot type) and `LeagueGameLog` (one row per player per game), regular seasons only.

## AI use

Per the course AI policy, AI-assisted code is marked where it appears. In `DS340_finalProject.ipynb` and `pull_data.py`, AI-assisted cells carry an `AI-assisted (...)` comment on their first line naming the tool. In `DS340_sandbox.ipynb` and `app.py`, comments mark the cells and lines that Claude wrote or changed. The AI statement in our paper describes what the AI wrote and what we did.
