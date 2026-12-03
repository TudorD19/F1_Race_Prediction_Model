import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from flask import Flask, render_template, request

import predict as model_io
import site_data

app = Flask(__name__)

YEAR = 2026
FINAL_GP = "Yas Marina"
EXAMPLE = ("São Paulo", 1)      # the weekend and driver used as the worked example on the About page
ALL_YEARS_RHO = 0.881           # walk-forward rho when training on 2023-2026 (notebook 09), shown on the About page

# The season data never changes while the app runs: load it once at start-up
SEASON = site_data.load_season(YEAR)
RACES = site_data.walk_forward_predictions(SEASON)
PER_RACE = site_data.walk_forward_per_race(SEASON)
EXAMPLE_STEPS = site_data.prediction_example(SEASON, RACES, *EXAMPLE)


@app.route("/")
def index():
    # Home page: three headline numbers and the top three of the latest final GP prediction
    final = site_data.final_model("after_quali")
    latest = (site_data.load_prediction(YEAR, FINAL_GP, "after_quali")
              or site_data.load_prediction(YEAR, FINAL_GP, "after_fp2"))
    return render_template("index.html", summary=site_data.summary(PER_RACE), n_tests=len(PER_RACE),
                           final=final, podium=latest[:3] if latest else None, final_gp=FINAL_GP)


@app.route("/predict")
def predict():
    location = request.args.get("race", FINAL_GP)
    choices = [FINAL_GP] + list(reversed(list(RACES)))      # final GP first, then the latest races
    final = None
    race = None
    if location != FINAL_GP:
        race = RACES.get(location)
        if race is None:
            location = FINAL_GP      # unknown race name in the URL: show the final GP instead
    if location == FINAL_GP:
        friday = site_data.load_prediction(YEAR, FINAL_GP,  "after_fp2")
        saturday = site_data.load_prediction(YEAR, FINAL_GP, "after_quali")
        day = request.args.get("day", "sat" if saturday else "fri")
        final = {"day": day, "friday": friday, "saturday": saturday,
                 "rows": saturday if day == "sat" else friday,
                 "model": model_io.load_model("after_quali" if day == "sat" else "after_fp2"),
                 "result": site_data.load_result(YEAR, FINAL_GP),}
    return render_template("predict.html", choices=choices, location=location, final_gp=FINAL_GP,
                           final=final, race=race)


@app.route("/about", methods=["GET", "POST"])
def about():
    fp2_gap, quali_pos, result = 0.5, 5, None
    if request.method == "POST":
        fp2_gap = float(request.form["fp2_gap_pct"])
        quali_pos = int(request.form["quali_pos"])
        bundle = model_io.load_model("after_quali")
        X = pd.DataFrame([[fp2_gap, quali_pos]], columns = bundle["features"])
        result = float(bundle["model"].predict(X)[0])
    return render_template("about.html", ex=EXAMPLE_STEPS, per_race=PER_RACE, summary=site_data.summary(PER_RACE),
                           final=site_data.final_model("after_quali"), rules=site_data.dataset_rules(),
                           points=site_data.all_test_points(RACES), all_years_rho=ALL_YEARS_RHO,
                           fp2_gap=fp2_gap, quali_pos=quali_pos, result=result)


if __name__ == "__main__":
    app.run(debug=True)
