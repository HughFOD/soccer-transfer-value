# Full method

The long version of the site's "How it works" section, as of 25 December 2026. The site is refreshed weekly, so its
accuracy figures can be slightly newer than the ones here.

## Data

Transfermarkt squads for every club in the Premier League, La Liga, the Bundesliga, Serie A and Ligue 1 (2,641 squad players, 2,618 of them with a value): market values, contracts, extensions, caps, height, foot, every past valuation, injuries, national-team careers and transfer fees. FBref for 2026-27 stats so far in all five leagues (standard, shooting, playing time, misc) and estimated wages, plus 2025-26 stats from the Big-5 leagues and 11 more (Championship, League One, Portugal, the Netherlands, Belgium, Scotland, Denmark, Sweden, Turkey, Brazil and MLS). FotMob adds xG, xA, chances created, dribbles, defensive actions and match ratings. Players are matched across sites by name, birth year and club: 92–98% matched to FBref in each league.

## No looking ahead (new in this version)

Transfermarkt set two-thirds of these values in May or June, before this season began. Earlier versions explained those June values with November information (this season's minutes and form, contracts, injuries, Wikipedia pages), which flattered the accuracy. Now every training row is rebuilt as of the day Transfermarkt set that value: only matches played before it, age and contract on that day, injuries up to then, and a player who changed clubs afterwards is placed in his old league. Wikipedia language counts, a November snapshot, are left out. Honest scores for v23, the model behind the headline forecast: main estimate 11.8% median error (11.9% before: Transfermarkt's own history does most of the work), stats view 30.8% (was 29.7%; Premier League 25.3%, was 22.0%; since replaced by the v24 stats view, below). The model is then applied to today's numbers, with each player's current value as his latest valuation, so the estimate is where Transfermarkt's next update should put him. Three corrections, each tested on past data. Transfermarkt's autumn updates went mostly to players who were rising, so the model learned that a fresh mid-season update means a rise; its average lean is reset, separately for players valued in season or in summer, whose last move was up or down, and under or over €5m, to how much such players actually moved in the last three winters (a model of Transfermarkt's own winter updates that beat "no change" there, 11.2% against 12.5% error). For players worth €30m or more, forecast changes are scaled by 0.75, because out of sample their big predicted moves overshot. With under 10 matches of data the change is capped at ±75% (±25% with no minutes this season or no usable value history). Today's estimates are frozen and will be scored after Transfermarkt's next update.

## Underlying metrics (stats view and scouting cards)

Up to five seasons per player from FotMob season data, plus every league match of 2025-26 and 2026-27 (2,494 matches) for the numbers season totals miss: aerial and ground duels won, how often a player is dribbled past, line-breaking passes, passes into the final third, touches in the box and crosses, and goals prevented for every goalkeeper. Also: xG, xA, xG on target, shots, chances and big chances created, dribbles, passes, long balls, tackles, interceptions, clearances, blocks, recoveries, possession won high up, goalkeepers' goals prevented, plus team xG for and against and possession. Rates pool the seasons (this season counts most) and shrink toward the role average, each by how reliable that stat is (tested by splitting every player's matches in two), so a few good games can't produce an elite number. Roles follow where a player actually plays when Transfermarkt's label is clearly wrong (27 players, e.g. wing-backs listed as midfielders). Attacking output is converted to Premier League terms with factors learned from 325 players who changed league: the same player produces about 33% more xG + xA per 90 in the Bundesliga, 28% more in Ligue 1, 7% more in La Liga and 2% more in Serie A. Defensive counts are partly adjusted for possession (a defender on a team that has the ball 65% of the time gets fewer chances to tackle, but tested on players who changed club the effect is much smaller than one-for-one: tackles weight 0.15, interceptions 0.3, clearances 0.35, blocks 0.3, recoveries not adjusted). A two-step projection predicts next season's xG + xA per 90 (R² 0.78 out of sample, against 0.66 for "same as last season"), and an ageing curve says how output typically changes at each age. Match data also adds output adjusted for opponent strength (xG + xA against teams that rarely concede counts for more), consistency (spread of match ratings, share of 7.5+ games), share of matches started, and form over the last five matches. European club competitions (Champions League, Europa League, Conference League) and the 2026 World Cup are tracked separately. These metrics drive the scouting cards. The stats view itself now comes from the v24 model and is **performance + club context**: FotMob match numbers over the last 12 months, the last 4 months and since his previous valuation (minutes, starts, rating, an expected rating built from match events, xG + xA, defending, passing, duels), completed past seasons, age, position, injuries, national-team record, transfer fees, Wikipedia attention and his club's level from his teammates' values, but never his own Transfermarkt history. Scored strictly out of sample its median error is 27.9% (Premier League 20.6%, goalkeepers 35.1%), against 30.8% for the v23 stats view. Where it sat more than 50% away from a player's previous Transfermarkt value, Transfermarkt's update moved toward it 76.7% of the time (769 players). Because club level is an input, part of what it says is "players at clubs like his are valued like this", which mutes its disagreements with Transfermarkt; the gaps shown remove its usual lean at each value level before anyone is flagged.

## Audit fixes in this version

Three errors were found and fixed. (1) 35 forwards, including every player at the three promoted clubs, had no 2025-26 stats because only the Big-5 leagues were loaded. (2) Transfermarkt labels active internationals two ways ("Current international" and "National player"); only one was read, so Saka, Rashford and Semenyo counted as non-internationals. (3) Most current values were set in May–July, before this season began; since this version the model is trained on what was known on each valuation's date.

## Stats that don't overreact

Per-90 rates pool this season with last season (weighted 0.75) and are shrunk toward the average using a six-match pseudo-sample. A player with two cameo goals can't post an elite rate.

## Value trajectory

For each player the model sees his previous Transfermarkt valuation, how long ago it was set, his value 12 months before that, his momentum between the two, and his peak. These are anchored to his own valuation dates. The first version used a fixed "one year ago" date, which hid fast risers: Kroupi went €15m → €22m → €40m → €70m, and the model only saw the €15m. Fixing this cut median error from 23% to 12%.

## Inflation

For training, every past valuation is restated to 16 November 2026 money at 10% a year, so a €40m value from 2024 counts as about €48m. Testing 0%, 10% and 14% changed accuracy by under a point. The site itself shows Transfermarkt's numbers as published, and the forecast in the money of its next update: Transfermarkt doesn't inflate its values (in past winters the median move for summer-valued players was exactly zero), so a restated figure made every estimate look about 4% low.

## Training

An equal blend of LightGBM and Extra Trees (ridge regression was dropped this version: it made the blend worse), trained on all 2,618 valued players in the five leagues (league and position flags let it separate them) and scored with cross-validation. The model predicts how far each player's value will move from his previous Transfermarkt valuation, rather than his value from scratch, which anchors established stars where Transfermarkt already has them. With five times the data it uses bigger trees (16 leaves instead of 4–8). Premier League players used to get the average of this model and an older Premier League-only model (8.6% median error); that older model can't be rebuilt without looking ahead, so this version uses the five-league model alone (9.9%). Repeating each player's previous valuation scores about 18%; the gap is what stats, age, contract and momentum add.

## Young players and past seasons

Version 17 priced under-21s with a youth model that also learned from three past summers of Premier League revaluations. With all five leagues the past summers (10,501 player-seasons) no longer help, even for young players (median error 23% → 26% when added), so this version uses one model for everyone (the separate under-23 model that was averaged in for young players outside the Premier League estimated today's value, not the next one, so it is no longer used). Young players outside the Premier League remain the hardest group: 25.8% median error, against 15.0% for under-21s in the Premier League.

## Likely fee

Across 2,211 permanent transfers since 2021 involving these players, what a club paid depended mostly on who was buying. Premier League buyers paid above Transfermarkt's value at the time: about 1.25× for players worth €10–30m and 1.18× above €30m (more for cheap and young players). Clubs elsewhere paid about Transfermarkt's value or a little less. The Likely fee column applies the fitted multiple (value, age, time at the club, selling league) to each player's current Transfermarkt value, assuming a Premier League buyer; hover a fee for the range that half of real deals fell inside. For players worth over €30m a flat multiple beat the fitted model on players it hadn't seen (typically about 22% off against 24%), so stars now get the flat Premier League-buyer multiple, 1.18× (blended in between €25m and €35m); the fitted model pulled established stars over 28 down, but there are too few such deals to trust that. Loans turned permanent (348 of the deals) count with their loan fee, and time at the selling club runs from his permanent arrival. Contract length isn't recorded for past deals, so it enters as a stated assumption: under 9 months left ×0.65, under 2 years ×0.92 (Guéhi went for €23m on a €55m value). For €20m+ players at Premier League and other elite clubs, the card also shows what the club could ask: 1.35× his Transfermarkt value (the upper quartile of 78 deals between rich clubs, e.g. Caicedo 1.55×, Rice 1.30×), 1.15× above €150m where there are no comparable deals, with the same contract factor. It is a ceiling, not a forecast. Keepers aged 26 and over have sold at about 0.75× their value in the data, so they get no premium (at most 1.0×) and no asking price. Treat the fee as a guide, not a quote.

## Popularity

Transfermarkt values follow attention as well as performance. Every player is linked to Wikipedia through Wikidata; the main estimate uses his English page views in the 3 and 12 months before his valuation (and their trend). Only months before the valuation date are used, so a transfer saga that drives both views and value can't leak in. (The number of language editions with an article on him was used too, but it is a November count, so it is now left out of training.)

## Goalkeepers

A keeper's role score weights goals prevented per xG on target faced 25% (shrunk hard: it barely repeats from one half-season to the next), high claims 20%, sweeping outside the box 20% and long-ball accuracy 35%. Their stats-view error is the highest of any position: a keeper's value follows standing (years as a No.1, club level, Europe) more than a season of saves, so the card marks it low confidence and shows his standing instead. The v24 stats view already sees standing (minutes and starts, club level, Europe, national-team record), so v23's keeper-only correction (41.0% to 40.2%) is no longer applied; the v24 keepers' stats-view error is 37.6%, still the worst of any position, so keepers are never flagged as under- or overvalued.

## How the models are scored

Two models feed the page. The Model column and the model estimate on the scouting cards come from **v23**. The stats view and the lists of players the numbers rate above or below Transfermarkt come from the newer **v24**.

v24 is scored strictly out of sample: the players' latest Transfermarkt values were grouped into update rounds, and each round was predicted by a model trained only on valuations dated before it (every past update since July 2019 in the five leagues, including players who have since left), with every input rebuilt as of that date. Its main estimate has a 10.7% median error and its stats view 27.9%. v23 scored 11.7% and 31.0%, but less strictly, so the two aren't directly comparable. "Typical miss" on the page is this median error; "average miss" is the mean, which a few big misses pull up.

v24's main estimate is not live. It is logged and will be scored against Transfermarkt's winter update before it can replace v23's. The position and league tables on the page show v24's scores, which is why their figures differ from the 11.7% on the tile.

What the model leans on: the bars show how much each input contributes to the model's decisions (share of split gain). For the model estimate they describe the LightGBM part of the v23 blend only.

An older, frozen experiment compared feature sets on 153 forwards, using a 50/50 blend from an earlier model:

| Features | Median error | Mean error | Within ±25% | R² (log) | Big risers, median error |
|---|---|---|---|---|---|
| Stats + profile | 25.4% | 46.2% | 49.0% | 0.73 | 59.1% |
| Stats + profile + xG and defensive stats | 23.1% | 43.2% | 54.9% | 0.76 | 45.9% |
| Stats + profile + wages, value trajectory and valuation date (base for later models) | 12.3% | 18.1% | 81.7% | 0.91 | 32.7% |
| The same + transfer-fee and breakout signals | 11.6% | 18.0% | 79.1% | 0.91 | 33.9% |
| The same + xG and defensive stats | 12.8% | 18.2% | 81.0% | 0.90 | 30.8% |
| The same + both | 12.5% | 18.5% | 79.7% | 0.91 | 31.1% |

## Reading the page

- **Model vs TM** is (model estimate − Transfermarkt value) ÷ Transfermarkt value. Transfermarkt values are as published.
- **Chart:** both axes are logarithmic. Values below €0.3m are drawn on the axis.
- **Percentiles** compare a player with everyone in his role across the five leagues, using up to five seasons of FotMob data, with recent seasons counting more. Attacking numbers are in Premier League terms and defensive counts are partly adjusted for possession (see "Underlying metrics").
- **Winning the ball back in the role score:** for strikers, wingers and attacking midfielders, the plain average of their percentiles for tackles, interceptions and ball recoveries is 10%, 15% and 20% of the role score. Other outfield roles already had defensive stats among their own. The shares are a football judgement, not fitted. Seasons where FotMob gives no defensive stats are left out rather than read as zero. Possession won in the final third is not used (published for 2026-27 only), nor is share of duels won (for attackers, mostly dribbles and fouls won). It measures how often a player wins the ball, not pressing runs, tracking back or quality of defending. Rank correlation with Transfermarkt value (15+ full matches): strikers 0.49 to 0.48, wingers 0.62 to 0.60, attacking midfielders 0.58 to 0.60; adjusted for age, wingers fall from 0.70 to 0.66. The new formula lowers most top scores (the old top 20 by about 5 points for strikers, 6 for wingers and 7 for attacking midfielders), which says nothing about form. It only changes the page: the models still use the earlier score.
- **Missing stats in the role score:** FotMob's season lists leave out tackles, passes, shots, dribbles, recoveries and similar stats for players with few minutes. Those minutes are left out of the per-90 rates instead of counting as zero (before 27 Dec 2026 they counted as zero, which pulled down mostly full-backs and centre-backs). Prices do not use these rates.
- **League strength in the role score:** match ratings, dribbles, tackles, interceptions, recoveries, clearances, touches in the box, passes into the final third, headers, duels and pass accuracy are converted to Premier League level, using how the same players' numbers changed when they switched league. Goals, shots, chances and assists were already converted. Goalkeepers aren't adjusted. Headers, duels, passing accuracy, box touches and final-third passes rest on only 42 movers, so those adjustments are rough. Prices do not use these scores.
- **Defensive actions** (central midfielders) are tackles, interceptions, clearances and blocks added up. FotMob's own total also adds recoveries for midfielders and forwards, but only in the Premier League, which counted them twice there.
- **Passing measures:** share of team passes and completion against teammates use everyone who was on the pitch, including players who have since left. Line-breaking passes per 100 passes use only matches where FotMob recorded them.
- **Player matching:** links between Transfermarkt and FotMob that names can't settle are set by hand in `src/player_links.json`. The stats view also uses the links the role scores found.
- **Defensive midfielders' role score:** FotMob counts every tackle won as a duel won too, and tackles are scored on their own. So tackles are taken out of the duels, which leaves headers, dribbles and fouls won. The match with age-adjusted market value stays the same within chance (0.58 before, 0.59 after, 114 players). Leaving duels out altogether matched it worse (0.54). The league adjustment is the one measured for all duels. Prices do not use this score.
- **FBref matching:** players FBref spells differently (for example Obite N'Dicka) are linked by hand in `src/fbref_links.json`, each checked against his club and minutes in both seasons. When FBref gives one player two ids, `src/fbref_ids.json` joins them (Hugo Álvarez's earlier seasons, and the wages of Marquinhos and Billal Brahimi). The checks list any new ones.
- **Wide midfielders:** Transfermarkt's Left and Right Midfield players are scored as full-backs or wingers, whichever they play more. A central or defensive midfielder who plays at least 60% of 900+ minutes as a number 10 is scored as an attacking midfielder.
- **Stats view of today's players:** each price comes from models that never saw that player's current Transfermarkt value (five parts, three random splits, averaged). Matches where FotMob recorded no line-breaking passes are left out of that rate, and defensive actions use the same sum in every league.
- **Injuries:** the injury list is a November 2026 snapshot, so an injury with no end date ends when the player next plays.
- **Likely fee on loan:** it uses the club that owns the player, his time there and its league, not the club borrowing him.
- **Centre-backs' role score:** clearances and recoveries are left out, because they mostly show how much defending a team has to do. FotMob's match rating is added at double weight, as for wingers. FotMob's duels won already includes headers, so ground duels are used instead and the two header stats share one weight. The rating is FotMob's own formula and leans somewhat toward good teams. Among teammates, the new score matches age-adjusted market value better than the old one (0.46 against 0.31), but value is itself an imperfect yardstick.
- **Season chart:** past seasons are actual numbers; the projection is in Premier League terms.
- **Where the numbers disagree** lists players whose stats view is at least 50% above their Transfermarkt value, or at least a third below, after removing its usual lean at each value level (it rates cheap players up and expensive ones down). That is why the % is marked "adj." and can differ from the two values shown. Listed players are worth €3m or more and are 35 or under, with 900+ league minutes in the last 12 months and a Transfermarkt history. Goalkeepers, players on their first Transfermarkt valuation and players at €100m+ (Transfermarkt or stats view) are left out, because the stats view is too unreliable there. Whether Transfermarkt's updates move toward the stats view is being tested on frozen estimates.

## Weekly refresh

Every Monday the FotMob and FBref numbers are pulled again with the weekend's matches and every model is retrained and re-tested the same way. Transfermarkt values only change at Transfermarkt's own updates.

Before a new page can go live, `src/checks.py` looks for the kinds of mistake found by hand in December 2026: a match event scored twice for a role, unpublished stats counted as zero, a FotMob total that means different things in different leagues, players without a record or with somebody else's, players scored in a role they don't play, players still counted as injured after playing, a stats view that reacts to the player's own Transfermarkt value, and numbers that jump from one week to the next. A broken rule, or several broken players, stops the update and the old page stays up. One or a few broken players are listed for a person to look at. The checks can't tell whether a stat is a good measure of a player, only whether it was counted and matched properly.

## Likely ranges

Each estimate has a range meant to contain the true Transfermarkt value 80% of the time. A second model learns how far off the estimate tends to be for players like him (young, few minutes, stale valuation, injured, little-known: wider), and a calibration step sets the scale on held-out players. Hover a Model figure or open a scouting card to see it.

## Tested and left out

Match stats and European / World Cup minutes don't improve the main estimate (it leans on Transfermarkt's own history, which already reflects them), so they power the stats view and scouting cards instead. Using comparable players' values as an input didn't help (they're shown on the cards for context). FBref's passing, chance-creation, possession and defending tables were collected, but their advanced columns are now blank, so FotMob supplies those numbers. Past seasons as extra training rows, transfer-fee and breakout signals, and Opta league-strength scaling were also tested and didn't help. Everything uses the same nested cross-validation.

## Limits

- **Sudden jumps can't be foreseen.** The biggest misses are players Transfermarkt re-rated sharply at their latest update, such as Hemmings (€0.8m → €15m). Kroupi's jump from €40m to €70m in June is another: judged on what was known in June, the model prices him about a quarter lower. Starting from his current value and this season's numbers, the estimate now sits near Transfermarkt's.

- **Injured stars:** a player out for months is marked down, because Transfermarkt cut comparable long-injured players (Ekitiké, Simons, Onana). Saliba is about 8% under his €100m valuation. That is a forecast of Transfermarkt's next update, not his price: his Likely fee is about €118m, and Arsenal could ask up to about €135m.

- **Goalkeepers and centre-backs on stats alone** are the hardest to price: goals prevented is noisy over a season, and counting stats can't see a defender's positioning.

- **Early season:** the current season is about 16 matchdays in, so last season still carries much of the stats signal.

- **Lamine Yamal is priceless.** That is an editorial choice, not a model output: the page shows no estimate of its own for him. He is still in the training data and in every accuracy figure.

- **The target is Transfermarkt's opinion,** not a transfer fee. A "gap" means the model and Transfermarkt disagree, not that a deal is a bargain. The **Likely fee** column answers the other question: what a club would pay.

- **Wages** are FBref's published estimates and cover most players; the model handles missing wages explicitly.

- **The main estimate leans on Transfermarkt's own history:** past valuations carry most of its split gain, which is why it is accurate (it mostly learns how Transfermarkt updates itself). The stats view (27.9% median error across the five leagues, 20.6% in the Premier League) is what performance and club context say without his own valuation history.
