#Classification Forest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WX_FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "san_diego_30min_features_weather.csv"
BASE_FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "san_diego_30min_features.csv"
OUT_ANOMALIES = PROJECT_ROOT / "data" / "processed" / "san_diego_categorized_anomalies_weather.csv"


# 1. LOAD DATA & AUTO-DETECT SPATIAL / WEATHER COLUMNS

# Load the weather-merged 30-min AIS windows (falls back to base features if needed)
input_path = WX_FEATURES_FILE if WX_FEATURES_FILE.exists() else BASE_FEATURES_FILE
df_win = pd.read_csv(input_path)
print(f"Loaded {len(df_win):,} 30-min windows from {input_path.name}")

# UPDATE: Dynamically locate spatial zone & distance columns regardless of naming
# differences across scripts so Restricted/Military Intrusion & Channel Deviation fire properly.
def find_col(keywords):
    for c in df_win.columns:
        cl = c.lower()
        if all(k in cl for k in keywords):
            return c
    return None

col_bay = find_col(["in_", "bay"])
col_anch = find_col(["in_", "anchorage"])
col_rest = find_col(["in_", "restricted"])
col_mil = find_col(["in_", "military"])
col_dist_chan = find_col(["dist", "channel"]) or find_col(["dist", "lane"])
col_dist_anch = find_col(["dist", "anchorage"])

# Aggregate 30-minute window metrics into vessel-level behavioral & environmental profiles
candidate_aggs = {
    "vessel_group": ("vessel_group", "first"),
    "active_windows": ("window_start", "count"),
    "mean_speed_knots": ("avg_speed_knots", "mean"),
    "peak_speed_knots": ("max_speed_knots", "max"),
    "std_speed_knots": ("speed_std_knots", "mean"),
    "mean_accel_mps2": ("avg_acceleration_mps2", "mean"),
    "max_abs_accel_mps2": ("max_abs_acceleration_mps2", "max"),
    "mean_turn_rate": ("avg_turn_rate_deg_min", "mean"),
    "max_turn_rate": ("max_turn_rate_deg_min", "max"),
    "mean_heading_cog_diff": ("avg_heading_cog_difference", "mean"),
    "mean_movement_efficiency": ("movement_efficiency", "mean"),
    "mean_low_speed_frac": ("low_speed_fraction", "mean"),
    # UPDATE: Include teammate's NDBC buoy weather features so the Random Forest
    # accounts for sea state, wind speed, and barometric pressure shifts.
    "mean_wind_mps": ("wind_speed_mps", "mean"),
    "max_wind_mps": ("wind_speed_mps", "max"),
    "max_gust_mps": ("wind_gust_mps", "max"),
    "max_wave_ht_m": ("wave_height_m", "max"),
    "mean_pressure_hpa": ("pressure_hpa", "mean"),
}
if col_bay: candidate_aggs["pct_time_in_bay"] = (col_bay, "mean")
if col_anch: candidate_aggs["pct_time_in_anchorage"] = (col_anch, "mean")
if col_rest: candidate_aggs["pct_time_in_restricted"] = (col_rest, "mean")
if col_mil: candidate_aggs["pct_time_in_military"] = (col_mil, "mean")
if col_dist_chan: candidate_aggs["mean_dist_channel_nm"] = (col_dist_chan, "mean")
if col_dist_anch: candidate_aggs["mean_dist_anchorage_nm"] = (col_dist_anch, "mean")

# Keep only aggregations whose source column exists in the loaded CSV
valid_aggs = {k: v for k, v in candidate_aggs.items() if v[0] in df_win.columns}
ship_df = df_win.groupby("mmsi", as_index=False).agg(**valid_aggs).fillna(0)  # type: ignore

# Keep vessel groups with >= 10 unique ships for stable 5-fold stratified cross-validation
counts = ship_df["vessel_group"].value_counts()
rf_df = ship_df[ship_df["vessel_group"].isin(counts[counts >= 10].index)].copy().reset_index(drop=True)

feature_cols = [c for c in rf_df.columns if c not in {"mmsi", "vessel_group", "active_windows"}]
X, y = rf_df[feature_cols], rf_df["vessel_group"]


# 2. BALANCED RANDOM FOREST & OUT-OF-FOLD CLASS PROBABILITIES

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
cv_scores = cross_val_score(rf, X, y, cv=skf, scoring="accuracy")
print(f"5-Fold CV Accuracy (Behavior + Spatial + Weather): {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

# Fit full model for feature importances, and compute out-of-fold probabilities to avoid overfitting
rf.fit(X, y)
classes = list(rf.classes_)
oof_probs = np.zeros((len(rf_df), len(classes)))
for tr_idx, va_idx in skf.split(X, y):
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    oof_probs[va_idx] = clf.predict_proba(X.iloc[va_idx])

rf_df["predicted_behavior_class"] = [classes[i] for i in oof_probs.argmax(axis=1)]
rf_df["reported_class_probability"] = [oof_probs[i, classes.index(c)] for i, c in enumerate(rf_df["vessel_group"])]


# 3. ROBUST WITHIN-CLASS Z-SCORES & FALSE-POSITIVE-FILTERED ANOMALY DETECTION

# Compute robust Z-scores (Median & IQR) within each vessel class so ships are judged
# against peers of their own type rather than global fleet averages.
z_cols = [
    "mean_speed_knots", "peak_speed_knots", "mean_turn_rate",
    "mean_movement_efficiency", "mean_low_speed_frac", "mean_dist_channel_nm", "mean_heading_cog_diff"
]
for col in [c for c in z_cols if c in rf_df.columns]:
    g = rf_df.groupby("vessel_group")[col]
    med = g.transform("median")
    iqr = (g.transform(lambda s: s.quantile(0.75)) - g.transform(lambda s: s.quantile(0.25))).replace(0, np.nan)
    rf_df[f"{col}_z"] = ((rf_df[col] - med) / (iqr * 0.7413)).fillna(0)

def classify_refined_anomalies(row):
    reasons = []
    vg = row["vessel_group"]
    pred = row["predicted_behavior_class"]

    # UPDATE (Weather False-Positive Guard): Flag rough sea/wind conditions (>10.3 m/s / ~20 kt wind
    # or >2.5 m swell). Weather-induced course corrections and channel offsets are suppressed below.
    rough_weather = (row.get("max_wind_mps", 0) - 10.3) > 0 or (row.get("max_wave_ht_m", 0) - 2.5) > 0

    # UPDATE (Tightened Zone Thresholds): Require >30% time in military zones or >50% in restricted
    # areas (for non-military vessels) so brief, legal bay channel transits are not false-flagged.
    if vg != "Military":
        if (row.get("pct_time_in_military", 0) - 0.30) > 0 or (row.get("pct_time_in_restricted", 0) - 0.50) > 0:
            reasons.append("Restricted/Military Zone Intrusion")

    # UPDATE (Identity Mismatch False-Positive Filters):
    #  Exclude 'Not Available': blank AIS vessel type codes are missing metadata, not spoofing.
    #  Exclude Cargo <-> Tanker cross-predictions: both share identical deep-draft shipping lanes.
    #  Majority-Class Pull Guard: Because Pleasure Craft/Sailing dominates San Diego Bay traffic,
    #    smaller classes (Fishing, Passenger, Tug Tow, Other) naturally overlap with recreational speeds.
    #    Only flag 'Acts like Pleasure Craft/Sailing' if a large commercial hull (Cargo/Tanker) does it.
    is_ct = {vg, pred} == {"Cargo", "Tanker"}
    is_majority_pull = (pred == "Pleasure Craft/Sailing") and (vg not in {"Cargo", "Tanker"})
    if vg != "Not Available" and (0.15 - row["reported_class_probability"]) > 0 and pred != vg and not is_ct and not is_majority_pull:
        reasons.append(f"AIS Identity Mismatch (Acts like {pred})")

    # Erratic Maneuvering (sharp turns, low path efficiency, or high crabbing/heading-COG drift)
    # Suppressed during rough weather to avoid flagging storm-avoidance maneuvers.
    erratic = (
        (row.get("mean_turn_rate_z", 0) - 2.5) > 0 or
        (-2.0 - row.get("mean_movement_efficiency_z", 0)) > 0 or
        (row.get("mean_heading_cog_diff_z", 0) - 2.5) > 0
    )
    if erratic and not rough_weather:
        reasons.append("Erratic Maneuvering / Loitering")

    # Excessive Speed (Z > 2.5) or Unexplained Offshore Stalling (low speed outside anchorages)
    if (row.get("peak_speed_knots_z", 0) - 2.5) > 0 or (row.get("mean_speed_knots_z", 0) - 2.5) > 0:
        reasons.append("Excessive Speed for Vessel Class")
    elif (row.get("mean_low_speed_frac_z", 0) - 2.5) > 0 and (0.20 - row.get("pct_time_in_anchorage", 0)) > 0:
        reasons.append("Unexplained Offshore Loitering/Stalling")

    # Shipping Channel Deviation for deep-draft vessels (suppressed in anchorages & rough weather)
    if vg in {"Cargo", "Tanker"} and (row.get("mean_dist_channel_nm_z", 0) - 2.5) > 0 and (0.20 - row.get("pct_time_in_anchorage", 0)) > 0 and not rough_weather:
        reasons.append("Shipping Channel Deviation")

    if not reasons:
        return "Normal"
    # UPDATE: Always return a plain string (reasons[0]) rather than a 1-item Python list
    # so downstream Seaborn plots, CSV exports, and SAR scripts never hit TypeError.
    return reasons[0] if len(reasons) == 1 else "Multi-Factor: " + " + ".join(reasons)

rf_df["anomaly_category"] = rf_df.apply(classify_refined_anomalies, axis=1)
rf_df["is_anomalous"] = rf_df["anomaly_category"] != "Normal"
rf_df.to_csv(OUT_ANOMALIES, index=False)

print(f"\nRefined Anomalies: {rf_df['is_anomalous'].sum()} flagged out of {len(rf_df)} vessels -> {OUT_ANOMALIES}")
print(rf_df[rf_df["is_anomalous"]]["anomaly_category"].value_counts().to_string())
