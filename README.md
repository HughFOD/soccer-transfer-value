# Soccer transfer value model: Europe's big five leagues (2026-27)

Estimates the Transfermarkt market value of every player in the Premier League, La Liga, the Bundesliga,
Serie A and Ligue 1 (2,618 players, goalkeepers included), from match stats, wages, contracts and each
player's Transfermarkt value history. A second, stats-only view leaves out the value history, to show where
the underlying numbers and the market disagree.

**Live site: https://hughod.com/soccer-transfer-value/** (scouting cards, a searchable price table and likely transfer fees)

## Result

Every estimate is out-of-sample: nested 5-fold cross-validation with tuning inside each training fold, so each
player is scored by a model that never saw him. Since v23 the training rows are also point-in-time: each
player's features are rebuilt as of the day Transfermarkt set his value (`src/pit.py`), so a June value is never
explained by November minutes, form, contracts or injuries. The site shows the trained model applied to today's
numbers, with the current value as the latest valuation: a forecast of Transfermarkt's next update.

- **Main estimate:** median error 11.8% of Transfermarkt's value across the five leagues, and 9.9% in the
  Premier League, against about 18% for just repeating each player's previous valuation.
- **Walk-forward test** (Premier League, trained on summers 2024-25 only, predicting summer 2026): median error
  9.4% against 16.3% for "no change".
- **Stats-only view:** median error 30.8% across the five leagues (25.3% in the Premier League). Goalkeepers are
  the hardest (about 40%): their value follows reputation more than a season of saves. Where it sat 50%+ away
  from a previous value, Transfermarkt's update moved toward it 78% of the time; "up if under 24, down if not"
  gets 71% on the same players.

What the target is matters: this predicts Transfermarkt's opinion, not what a club would pay. The main estimate
leans heavily on Transfermarkt's own value history, so a gap between the model and Transfermarkt is not, on its
own, evidence that a player is mispriced. The real test is still to come: frozen estimates are logged in
`tracking/` and will be scored against Transfermarkt's next update.

## Data

- **Transfermarkt:** squads for every club in the five leagues, with market values, contracts, extensions, caps
  and full value history.
- **FotMob:** season stats and match-by-match data for the five leagues and European competitions.
- **FBref:** standard, shooting, misc and playing-time tables, plus wages.
- **Wikipedia/Wikidata:** page views, as a measure of attention.

Raw data isn't in this repo.

## How it works

The short version; every detail is in [METHOD.md](METHOD.md).

1. **Features:** age, position, minutes, contract length, wages, stats converted to Premier League terms, value
   history anchored to each player's own valuation dates, injuries and youth caps, plus popularity.
2. **Models:** LightGBM and Extra Trees (50/50) predict the change from each player's previous
   valuation, on point-in-time rows. Values are restated to November 2026 money for training; the site shows
   Transfermarkt's values as published and the forecast in the money of its next update. The forecast's level is
   calibrated against a model of past winters' Transfermarkt updates (`src/winter.py`).
3. **Ranges:** a second model learns how far off the estimate tends to be for players like him, calibrated so the
   range holds the Transfermarkt value 80% of the time.
4. **Likely fee:** what clubs actually paid, from 2,211 permanent transfers since 2021, with a contract-length
   factor; stars at elite clubs also get an asking price (a ceiling from deals between rich clubs).

5. **Who should sign who:** for each Premier League club, its positions of need and up to three players who
   would fix each one (`src/signings.py`): realistic targets learned from past moves into the league, then those the
   stats view rates above the current starter, with a label for whether the likely fee looks good value.

## Run it

```bash
pip install -r requirements.txt
./refresh.sh          # weekly: merge new match data, retrain, export, rebuild docs/index.html
```

The full step-by-step rebuild and version history are in [REBUILD.md](REBUILD.md).

## Weekly refresh

`scrape/fotmob_weekly.js` (run in a fotmob.com tab) and `scrape/fbref_weekly.js` (in an fbref.com tab) download
`fotmob_weekly.json` / `fbref_weekly.json`; put them in `data/raw/` and run `./refresh.sh`, which merges them
(`src/merge_weekly.py`), rebuilds the dataset and features, builds the point-in-time rows, reruns the stats view and main
model (nested CV) and their forecasts, exports and rebuilds `docs/index.html`. Raw data is not in this repo; the refresh needs the data
bundle (data/raw plus the frozen v17 files in data/interim). FotMob's match API needs a signed-in token since
December 2026, so the script reads each match page instead.
