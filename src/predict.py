import pickle 
from pathlib import Path
import pandas as pd
from sklearn.linear_model import Ridge
from openf1_client import get
from lap_table import build_lap_table
from dataset import fp2_pace

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
PRED_DIR = ROOT / "data" / "predictions"

FEATURE_SETS = {
    "after_fp2": ["fp2_gap_pct"],
    "after_quali": ["fp2_gap_pct", "quali_pos"],
    "quali_only": ["quali_pos"],
}

#Train one Ridge per feature set on the season dataset and save it with everything needed to predict 
def train_and_save(data, exclude_location=None):
    train = data if exclude_location is None else data[data["location"] != exclude_location]
    MODELS_DIR.mkdir(exist_ok=True)

    for name, features in FEATURE_SETS.items():
        model = Ridge(alpha = 1.0).fit(train[features], train["race_gap_pct"])
        bundle = {
            "model": model,
            "features": features,
            "fuel": train["fuel_effect"].iloc[0],
            "deg": train["deg_effect"].iloc[0],
            "n_rows": len(train),
            "n_weekends": train["location"].nunique(),
        }

        with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(bundle, f)  #Writes dict in file f
        print(name, features, "trained on", len(train), "rows,", train["location"].nunique(), "weekends")


#Reads model from file
def load_model(name):
    with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


#Finds the session_key of one session of one weekend
def find_session(year, location, session_name):
    sessions = get("sessions", year = year, session_name = session_name)
    s = sessions[sessions["location"] == location]
    if len(s) == 0:
        raise ValueError(f"No {session_name} found for {location} {year}")
    return s.iloc[0]["session_key"]


#FP2 long-run pace for one weekend, from the API (no cache: the session just ended)
def live_fp2_pace(year, location, fuel, deg, use_cache=False):
    key = find_session(year, location, "Practice 2")
    laps = build_lap_table(key, use_cache=use_cache)
    if laps is None:
        raise RuntimeError("No FP2 laps yet. Is the session over and the API unlocked?")
    laps["location"] = location
    return fp2_pace(laps, fuel, deg)


#Quali positions
def live_quali_positions(year, location, use_cache = False):
    key = find_session(year, location, "Qualifying")
    res = get("session_result", use_cache = use_cache, session_key = key)
    res = res[["driver_number", "position"]].rename(columns = {"position": "quali_pos"})
    res["quali_pos"] = pd.to_numeric(res["quali_pos"], errors = "coerce").fillna(20)
    return res


#Add the driver's name, team and team colour
def add_driver_info(pace, year, location, use_cache = False):
    key = find_session(year, location, "Practice 2")
    drivers = get("drivers", use_cache = use_cache, session_key = key)
    drivers = drivers[["driver_number", "name_acronym", "team_name", "team_colour"]]
    return pace.merge(drivers, on = "driver_number", how = "left")


#Turn the predicted gaps into a ranking and save it as a CSV
def rank_and_save(pace, model_name, year, location):
    pace = pace.sort_values("predicted_gap_pct").reset_index(drop = True)
    pace["predicted_rank"] = pace.index + 1
    PRED_DIR.mkdir(parents = True, exist_ok = True)
    out = PRED_DIR / f"{year}_{location.replace(' ', '_')}_{model_name}.csv"
    pace.to_csv(out, index = False)
    print("saved", out)
    return pace


#Prediction from FP2 only
def predict_after_fp2(year, location, use_cache = False):
    bundle = load_model("after_fp2")
    pace = live_fp2_pace(year, location, bundle["fuel"], bundle["deg"], use_cache)
    pace["predicted_gap_pct"] = bundle["model"].predict(pace[bundle["features"]])
    cols = ["driver_number", "n_laps", "fp2_gap_pct", "predicted_gap_pct"]
    pace = add_driver_info(pace[cols], year, location, use_cache)
    return rank_and_save(pace, "after_fp2", year, location)


#Prediction from FP2 + qualifying
def predict_after_quali(year, location, use_cache = False):
    bundle = load_model("after_quali")
    fallback = load_model("quali_only")

    pace = live_fp2_pace(year, location, bundle["fuel"], bundle["deg"], use_cache)
    quali = live_quali_positions(year, location, use_cache)

    pace = quali.merge(pace, on = "driver_number", how = "left")
    has_fp2 = pace["fp2_gap_pct"].notna()
    pace["source"] = "model"
    pace.loc[~has_fp2, "source"] = "quali_fallback"
    
    pace.loc[has_fp2, "predicted_gap_pct"] = bundle["model"].predict(pace.loc[has_fp2, bundle["features"]])
    if (~has_fp2).any():
        pace.loc[~has_fp2, "predicted_gap_pct"] = fallback["model"].predict(pace.loc[~has_fp2, fallback["features"]])

    cols = ["driver_number", "n_laps", "fp2_gap_pct", "quali_pos", "predicted_gap_pct", "source"]
    pace = add_driver_info(pace[cols], year, location, use_cache)
    return rank_and_save(pace, "after_quali", year, location)