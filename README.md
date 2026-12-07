# F1 Race Prediction Model

A Ridge regression model that predicts each driver's race pace from Friday practice long runs, after correcting the lap times for fuel load and tyre wear.

## F1 basics for this project

A Formula 1 weekend has three practice sessions (FP1, FP2, FP3), qualifying on Saturday and the race on Sunday. This project uses four ideas from that weekend:

- **FP2** is the Friday practice session where most teams run a race simulation. Cars do long stints on one set of tyres with a lot of fuel on board, close to what they will do on Sunday.
- **Long run** means at least 5 clean laps in a row on the same tyres. These laps say much more about race pace than a single fast lap.
- **Sandbagging** is when a team hides its real pace in practice, for example by running more fuel or a lower engine mode. The raw FP2 times are therefore misleading, and the model tries to correct for that.
- **Fuel and tyres** pull lap times in opposite directions. A car gets lighter and faster as fuel burns off (about 0.06 s per lap), and slower as its tyres wear (about 0.03 s per lap of tyre age). Both effects have to be removed before comparing drivers.
- **Qualifying** decides the starting grid. Qualifying order is also the obvious baseline: if you just assume the race pace follows the grid, you are already quite accurate.
- **Race pace** in this project is how fast a driver was over their clean race laps, as a gap in % to the fastest driver. It is not the finishing position (see [Race pace vs finishing position](#race-pace-vs-finishing-position)).

![Abu Dhabi 2026: predicted vs real race pace](reports/2026_Yas_Marina_result.png)

*Abu Dhabi GP 2026: the Friday and Saturday predictions compared with the real race pace.*

## Results

The main question was whether FP2 adds information that qualifying does not already give. To answer it I compared three models on the 2026 season with walk-forward validation: for every race, the model is trained only on the races before it and then tested on that race. The first three races are used only for training, which leaves 10 test races.

| Model | Spearman rho | MAE (% gap) |
|---|---|---|
| FP2 + qualifying position | **0.887** | **0.441** |
| Qualifying position only (baseline) | 0.864 | 0.584 |
| FP2 only | 0.822 | 0.548 |

Spearman rho measures how well the predicted order matches the real pace order (1 is a perfect match).
MAE is the average error of the predicted gap, in percentage points. 
Combining FP2 with qualifying gave the best order and cut the error by about 25% compared with qualifying alone. I also tried training on 2023 to 2026 together, which scored a bit worse (rho 0.881), so the final models are trained on 2026 only.

### Live test: Abu Dhabi GP 2026

Before the race I published two predictions as GitHub Releases, so the timestamps show they were made before the result was known:

- Friday, after FP2 (FP2 only): [abu-dhabi-friday](https://github.com/TudorD19/F1_Race_Prediction_Model/releases/tag/abu-dhabi-friday)
- Saturday, after qualifying (FP2 + qualifying): [abu-dhabi-saturday](https://github.com/TudorD19/F1_Race_Prediction_Model/releases/tag/abu-dhabi-saturday)

The comparison uses the 17 drivers who appear in both predictions and finished with enough clean race laps.

| Prediction | Spearman rho | MAE (% gap) | Within 2 places | Exact place |
|---|---|---|---|---|
| Friday (FP2 only) | **0.926** | 0.448 | 14 / 17 | 3 |
| Saturday (FP2 + qualifying) | 0.917 | 0.475 | 13 / 17 | 7 |
| Qualifying order | 0.895 | - | 13 / 17 | 7 |

Both predictions beat the qualifying order. On all 21 finishers, the Saturday prediction scored 0.931 against 0.921 for qualifying.

## How it works

**1. Data.** Lap times, tyre stints, race control messages and qualifying results come from the [OpenF1](https://openf1.org) API. Every answer is cached locally as JSON, so each session is downloaded only once.

**2. Cleaning.** The rules were fixed before looking at the results. I remove pit in and out laps, laps without a time, laps under yellow flag, safety car or red flag, deleted laps and wet laps. Within each stint, laps slower than 107% of the driver's best are dropped.

**3. Long runs.** A long run is an FP2 stint with at least 5 clean laps. An FP2 session counts only if at least 8 drivers did a long run, which removes sessions ruined by red flags (Spa and Baku in 2026).

**4. Fuel and tyre correction.** In FP2, fuel and tyre age grow together inside a stint, so their effects cannot be separated there. In a race the pit stops reset the tyre age, so I fit a linear regression on each race and take the season median: fuel -0.057 s per lap, tyres +0.032 s per lap of tyre age. These values are then used to correct the FP2 laps.

**5. Features and target.** For each driver, the median corrected FP2 lap becomes a gap in % to the fastest driver of the session. The target is the same thing for the race: the median corrected race lap as a gap in %, with at least 10 clean race laps.

**6. Model.** Two Ridge regressions (alpha = 1) share the same code. The Friday model uses only the FP2 gap. The Saturday model adds the qualifying position: predicted gap = 0.417 × FP2 gap + 0.107 × qualifying position - 0.074.

**7. Drivers without a long run.** If a driver had a problem in FP2, the Saturday prediction still includes them using a qualifying-only Ridge, and the table marks them with `source = quali_fallback`. In Abu Dhabi this applied to 5 drivers.

**8. Validation.** Walk-forward on the 2026 season, compared against the qualifying order and against FP2 alone, using Spearman rho and MAE per race.

## Race pace vs finishing position

The model predicts pace, not results. A driver can be the fastest on track and still finish third because of a slow pit stop, being stuck in traffic, a safety car at the wrong time or a strategy call. In Abu Dhabi, Kimi Antonelli had the best corrected race pace but finished third, and Max Verstappen won the race with the third-best pace. The finishing order also includes drivers who did not finish (three in Abu Dhabi), who have no race pace at all.

Pace is the better target for this question because it measures the car and driver, and it removes most of the luck that decides positions.

## Project structure

```
src/
  openf1_client.py     OpenF1 requests with local JSON cache and retries
  track_status.py      yellow / safety car / red flag periods and deleted laps from race control
  lap_table.py         builds the clean lap table for one session
  dataset.py           long runs, fuel/tyre correction, race target, qualifying, full season dataset
  predict.py           trains and saves the models, makes the Friday and Saturday predictions
  plots.py             shared plotting helpers
notebooks/
  01-08                exploration and each step of the pipeline, one notebook per step
  09_model             Ridge models and walk-forward validation
  10_more_years        2023-2026 dataset and the 2026-only vs all years comparison
  11_predict_dry_runs  test predictions on São Paulo and Lusail
  12_abu_dhabi         final training and the two Abu Dhabi predictions
  13_abu_dhabi_eval    comparison with the real race
models/                trained models (after_fp2, after_quali, quali_only)
data/predictions/      published predictions, real race pace and scores
reports/               result figure
app/                   Flask website (Home, Predict races, About the model)
```

## How to run

```bash
git clone https://github.com/TudorD19/F1_Race_Prediction_Model.git
cd F1_Race_Prediction_Model
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the website:

```bash
cd app
python app.py
```

Then open http://127.0.0.1:5000.

To rebuild everything from scratch, run notebooks 02 to 10 in order. They download the data into `data/raw/` and write the dataset to `data/processed/`. To predict a new race with the saved models:

```python
import predict
predict.predict_after_fp2(2026, "Yas Marina")     # after FP2 has ended
predict.predict_after_quali(2026, "Yas Marina")   # after qualifying has ended
```

While any F1 session is live, OpenF1 answers every free request with 401 (even for old sessions). Run the predictions after the session has ended.

## Limitations

- The dataset is small: 212 driver rows from 13 race weekends of 2026.
- The 2026 regulations changed the cars and tyres, so older seasons help less than expected and the model is trained on one season.
- Sprint weekends have no FP2, and sessions with fewer than 8 long runs are skipped, so those races cannot be predicted.
- Fuel and tyre effects are one value for the whole season, the same for every car and track.
- Wet races and wet laps are left out.
- In Abu Dhabi the predicted gaps were about 0.3 to 0.5% too large, because the field was closer than usual. The order was good, the size of the gaps less so.
- One live race is a noisy test.

## Data and license

Data comes from the [OpenF1](https://openf1.org) API. This is an unofficial project and is not associated with Formula 1 or the FIA.

Released under the [MIT License](LICENSE).
