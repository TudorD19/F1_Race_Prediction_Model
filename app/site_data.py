"""Data helpers for the Flask app: everything the pages need, as plain lists and dicts."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

import predict
from openf1_client import get

DATASET = predict.ROOT / "data" / "processed" / "dataset_2023_2026.csv"
MIN_TRAIN_WEEKENDS = 3

MODELS = {
    "FP2 only": ["fp2_gap_pct"],
    "Quali order": ["quali_pos"],
    "FP2 + quali": ["fp2_gap_pct", "quali_pos"],
}


def to_records(df):
    """DataFrame -> list of dicts, with NaN turned into None (valid JSON for the charts)."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def driver_info(year, location):
    """3-letter name, team and team colour of every driver of one weekend (cached after the first call)."""
    key = predict.find_session(year, location, "Practice 2")
    drivers = get("drivers", session_key=key)
    return drivers[["driver_number", "name_acronym", "full_name", "team_name", "team_colour"]]


def load_season(year=2026):
    """The model dataset of one season, with driver names and the 'sandbag' score."""
    data = pd.read_csv(DATASET)
    data = data[data["year"] == year].copy()
    parts = []
    for location, g in data.groupby("location"):
        parts.append(g.merge(driver_info(year, location), on="driver_number", how="left"))
    season = pd.concat(parts, ignore_index=True)
    # positive = the driver looked slower on Friday than he really was on Sunday
    season["sandbag"] = season["fp2_gap_pct"] - season["race_gap_pct"]
    return season.sort_values(["date_start", "race_gap_pct"]).reset_index(drop=True)


def weekends(season):
    """Weekends in calendar order."""
    return list(season.sort_values("date_start")["location"].unique())


def top_sandbaggers(season, n=5):
    cols = ["location", "name_acronym", "team_name", "team_colour", "fp2_gap_pct", "race_gap_pct", "sandbag"]
    return to_records(season.nlargest(n, "sandbag")[cols])


def walk_forward_per_race(season):
    """Spearman rho of every model on every test race (each race predicted only from the races before it)."""
    order = weekends(season)
    rows = []
    for i in range(MIN_TRAIN_WEEKENDS, len(order)):
        train = season[season["location"].isin(order[:i])]
        test = season[season["location"] == order[i]]
        row = {"location": order[i]}
        for name, features in MODELS.items():
            pred = Ridge(alpha=1.0).fit(train[features], train["race_gap_pct"]).predict(test[features])
            row[name] = round(float(spearmanr(pred, test["race_gap_pct"])[0]), 3)
            row[name + " MAE"] = round(float(np.mean(np.abs(pred - test["race_gap_pct"]))), 3)
        row["n_train"] = i
        row["n_drivers"] = int(len(test))
        rows.append(row)
    return rows


def summary(per_race):
    """Mean rho and mean MAE of each model over all test races, and how often it beat the qualifying order."""
    out = {}
    for name in MODELS:
        out[name] = {
            "rho": round(float(np.mean([r[name] for r in per_race])), 3),
            "mae": round(float(np.mean([r[name + " MAE"] for r in per_race])), 3),
            "beats_quali": sum(r[name] > r["Quali order"] for r in per_race),
        }
    return out


def final_model(model_name="after_quali"):
    """What the saved model was trained on, for the Model page."""
    bundle = predict.load_model(model_name)
    return {
        "features": bundle["features"],
        "coef": [float(c) for c in bundle["model"].coef_],
        "intercept": float(bundle["model"].intercept_),
        "alpha": float(bundle["model"].alpha),
        "n_rows": int(bundle["n_rows"]), "n_weekends": int(bundle["n_weekends"]),
        "fuel": float(bundle["fuel"]), "deg": float(bundle["deg"]),
    }


def load_prediction(year, location, model_name):
    """A saved prediction CSV as records, or None if it does not exist yet."""
    path = predict.PRED_DIR / f"{year}_{location.replace(' ', '_')}_{model_name}.csv"
    if not path.exists():
        return None
    return to_records(pd.read_csv(path))


def model_line(model_name="after_quali"):
    """Coefficients of a saved model, to draw it on the What-if page."""
    bundle = predict.load_model(model_name)
    return {
        "features": bundle["features"],
        "coef": [float(c) for c in bundle["model"].coef_],
        "intercept": float(bundle["model"].intercept_),
    }


def walk_forward_predictions(season, features=("fp2_gap_pct", "quali_pos")):
    """For every test race: the FP2 + quali prediction made only from earlier races, next to the real result."""
    features = list(features)
    order = weekends(season)
    races = {}
    for i in range(MIN_TRAIN_WEEKENDS, len(order)):
        train = season[season["location"].isin(order[:i])]
        test = season[season["location"] == order[i]].copy()
        model = Ridge(alpha=1.0).fit(train[features], train["race_gap_pct"])
        test["predicted_gap_pct"] = model.predict(test[features])
        test["predicted_rank"] = test["predicted_gap_pct"].rank(method="first").astype(int)
        test["actual_rank"] = test["race_gap_pct"].rank(method="first").astype(int)
        test = test.sort_values("predicted_rank")
        races[order[i]] = {
            "rows": to_records(test),
            "rho": round(float(spearmanr(test["predicted_gap_pct"], test["race_gap_pct"])[0]), 3),
            "rho_quali": round(float(spearmanr(test["quali_pos"], test["race_gap_pct"])[0]), 3),
            "mae": round(float(np.mean(np.abs(test["predicted_gap_pct"] - test["race_gap_pct"]))), 3),
            "exact": int((test["predicted_rank"] == test["actual_rank"]).sum()),
            "within_2": int(((test["predicted_rank"] - test["actual_rank"]).abs() <= 2).sum()),
            "coef": [float(c) for c in model.coef_],
            "intercept": float(model.intercept_),
            "n_train": i,
        }
    return races


def prediction_example(season, races, location, driver_number, year=2026):
    """Every step of one driver's prediction, with the real numbers (for the 'How a prediction is made' page)."""
    from lap_table import build_lap_table

    key = predict.find_session(year, location, "Practice 2")
    raw = get("laps", session_key=key)
    raw = raw[raw["driver_number"] == driver_number]
    clean = build_lap_table(key)
    clean = clean[clean["driver_number"] == driver_number]

    stint_size = clean.groupby("stint_number")["lap_number"].transform("size")
    long_run = clean[stint_size >= dataset_rules()["min_long_run_laps"]].copy()
    row = season[(season["location"] == location) & (season["driver_number"] == driver_number)].iloc[0]
    fuel, deg = float(row["fuel_effect"]), float(row["deg_effect"])
    long_run["laps_into_stint"] = long_run["lap_number"] - long_run.groupby("stint_number")["lap_number"].transform("min")
    long_run["corrected"] = long_run["lap_duration"] - fuel * long_run["laps_into_stint"] - deg * long_run["tyre_age"]

    weekend = season[season["location"] == location]
    fastest = weekend.loc[weekend["fp2_gap_pct"].idxmin()]
    race = races[location]
    me = next(r for r in race["rows"] if r["driver_number"] == driver_number)
    return {
        "location": location,
        "driver": row["name_acronym"], "full_name": row["full_name"], "team": row["team_name"], "colour": row["team_colour"],
        "raw_laps": int(len(raw)), "clean_laps": int(len(clean)), "long_run_laps": int(len(long_run)),
        "compound": str(long_run["compound"].iloc[0]).lower(),
        "laps": to_records(long_run[["lap_number", "lap_duration", "corrected", "tyre_age"]]),
        "fuel": fuel, "deg": deg,
        "pace": float(row["fp2_pace"]), "fastest": fastest["name_acronym"], "fastest_pace": float(fastest["fp2_pace"]),
        "fp2_gap": float(row["fp2_gap_pct"]), "quali_pos": int(row["quali_pos"]),
        "coef": race["coef"], "intercept": race["intercept"], "n_train": race["n_train"],
        "predicted_gap": me["predicted_gap_pct"], "predicted_rank": me["predicted_rank"],
        "race_gap": float(row["race_gap_pct"]), "actual_rank": me["actual_rank"],
    }


def dataset_rules():
    import dataset
    return {"min_long_run_laps": dataset.MIN_LONG_RUN_LAPS,
            "min_drivers": dataset.MIN_DRIVERS_PER_SESSION,
            "min_race_laps": dataset.MIN_RACE_LAPS}


def all_test_points(races):
    """Every walk-forward prediction of the season: predicted and real race gap, for the scatter chart."""
    points = []
    for location, race in races.items():
        for r in race["rows"]:
            points.append({"location": location, "driver": r["name_acronym"],
                           "predicted": r["predicted_gap_pct"], "real": r["race_gap_pct"]})
    return points

def load_result(year, location):
    """The real result of a race checked in notebook 13, or None before it is run."""
    name = f"{year}_{location.replace(' ', '_')}"
    actual_path = predict.PRED_DIR / f"{name}_actual.csv"
    scores_path = predict.PRED_DIR / f"{name}_scores.csv"
    if not actual_path.exists() or not scores_path.exists():
        return None
    actual = pd.read_csv(actual_path)
    scores = pd.read_csv(scores_path, index_col=0)
    return {
        "real_rank": dict(zip(actual["driver_number"], actual["real_rank"])),
        "n_drivers": int(scores["n_drivers"].iloc[0]),
        "scores": to_records(scores),     # rows in notebook order: Friday, Saturday, qualifying order
    }
