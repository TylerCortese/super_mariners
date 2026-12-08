import ast
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import folium
import streamlit as st
from folium.plugins import Fullscreen
from streamlit_folium import st_folium

RELEASE_URL = "https://github.com/gliao6578/super_mariners/releases/download/V_1.0/super_mariners_FINAL_Everything.zip"
APP_DIR = Path(__file__).resolve().parent
DATA_CACHE_DIR = Path("/tmp/bundle_cache")


@st.cache_resource
def fetch_release_bundle() -> Path:
    done_flag = DATA_CACHE_DIR / ".extracted"
    if not done_flag.exists():
        if DATA_CACHE_DIR.exists():
            shutil.rmtree(DATA_CACHE_DIR)
        DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        zip_file = APP_DIR / "super_mariners_FINAL_Everything.zip"
        with st.spinner("Downloading San Diego maritime dataset (first startup only)..."):
            urllib.request.urlretrieve(RELEASE_URL, zip_file)
            with zipfile.ZipFile(zip_file, "r") as archive:
                archive.extractall(DATA_CACHE_DIR)
            zip_file.unlink(missing_ok=True)

        # Update any leftover /content/san_diego_5min_features paths in extracted helper scripts
        five_min_csv = next(DATA_CACHE_DIR.rglob("san_diego_5min_refined_openwater_anomalies.csv"), None)
        if five_min_csv is not None:
            actual_5min_dir = five_min_csv.parent.as_posix()
            for script_name in ("data_enrichment.py", "analysis_gallery.py"):
                script_path = next(DATA_CACHE_DIR.rglob(script_name), None)
                if script_path is not None:
                    updated = script_path.read_text(encoding="utf-8").replace(
                        "/content/san_diego_5min_features", actual_5min_dir
                    )
                    script_path.write_text(updated, encoding="utf-8")

        done_flag.touch()

    gallery_script = next(DATA_CACHE_DIR.rglob("analysis_gallery.py"))
    return gallery_script.parent


PAGES_DIR = fetch_release_bundle()
PROJECT_ROOT = PAGES_DIR.parents[1]

if str(PAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PAGES_DIR))

from analysis_gallery import render_analysis_tabs
from data_enrichment import (
    COLOR_MODES,
    DETECTION_MODES,
    apply_detection_mode,
    enrich_with_rf_and_5min,
)
from map_layers import (
    add_bold_geojson_overlay,
    add_sar_markers,
    draw_continuous_routes,
)


def load_base_dashboard_helpers(partner_script: Path) -> dict:
    source_text = partner_script.read_text(encoding="utf-8")
    parsed = ast.parse(source_text, filename=str(partner_script))

    allowed_nodes = []
    for node in parsed.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            allowed_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets and all(name.isupper() for name in targets):
                allowed_nodes.append(node)

    module = ast.Module(body=allowed_nodes, type_ignores=[])
    namespace = {"__file__": str(partner_script), "__name__": "base_dashboard"}
    exec(compile(module, str(partner_script), "exec"), namespace)
    return namespace



partner = load_base_dashboard_helpers(PAGES_DIR / "project_dashboard.py")

MIN_LAT = partner.get("MIN_LAT", 32.45)
MAX_LAT = partner.get("MAX_LAT", 33.15)
MIN_LON = partner.get("MIN_LON", -117.65)
MAX_LON = partner.get("MAX_LON", -117.05)
AIS_GAP_BREAK_MINUTES = partner.get("AIS_GAP_BREAK_MINUTES", 60)
OVERLAY_CONFIG = partner["OVERLAY_CONFIG"]


st.set_page_config(page_title="San Diego Vessel Routes", page_icon="⚓", layout="wide")
st.title("San Diego vessel route dashboard")
st.caption(
    "Routes are drawn as continuous trajectories with directional arrows. "
    "A route may continue before or after the selected date range."
)

# Point working directory to the extracted project root so relative data paths resolve cleanly
os.chdir(PROJECT_ROOT)
raw_df = partner["load_data"]()
df = enrich_with_rf_and_5min(raw_df, PROJECT_ROOT)
available_days = sorted(df["day"].dropna().unique())

default_filters = {
    "start_day": available_days[0],
    "end_day": available_days[-1],
    "vessel": "All ships",
    "route_filter": "All ships",
    "detection_mode": DETECTION_MODES[0],
    "color_mode": COLOR_MODES[0],
    "show_points": True,
    "overlays": [
        "Navigation channels",
        "Anchorages",
        "Restricted areas",
        "Military areas",
        "Degaussing ranges",
        "Offshore safety zones",
    ],
}

if "filters" not in st.session_state:
    st.session_state.filters = default_filters.copy()
else:
    st.session_state.filters = {**default_filters, **st.session_state.filters}

filters = st.session_state.filters
filters["start_day"] = partner["normalize_date"](filters["start_day"], available_days[0])
filters["end_day"] = partner["normalize_date"](filters["end_day"], available_days[-1])

with st.sidebar:
    st.header("Filters")
    st.caption("Change settings, then click Apply map changes.")

    with st.form("route_filter_form"):
        picked_dates = st.date_input(
            "Date range",
            value=(filters["start_day"], filters["end_day"]),
            min_value=available_days[0],
            max_value=available_days[-1],
        )

        if isinstance(picked_dates, tuple):
            start_day = picked_dates[0]
            end_day = picked_dates[1] if len(picked_dates) > 1 else picked_dates[0]
        else:
            start_day = end_day = picked_dates

        if start_day > end_day:
            start_day, end_day = end_day, start_day

        in_window = df["day"].between(start_day, end_day)
        ship_choices = ["All ships"] + sorted(df.loc[in_window, "mmsi"].unique())
        picked_ship = st.selectbox(
            "Vessel route",
            ship_choices,
            index=ship_choices.index(filters["vessel"]) if filters["vessel"] in ship_choices else 0,
        )

        route_options = ["All ships", "Unusual only", "Normal only"]
        picked_route_type = st.radio(
            "Displayed routes",
            route_options,
            index=route_options.index(filters["route_filter"])
            if filters["route_filter"] in route_options
            else 0,
        )

        picked_model = st.radio(
            "Anomaly detection model",
            DETECTION_MODES,
            index=DETECTION_MODES.index(filters["detection_mode"])
            if filters["detection_mode"] in DETECTION_MODES
            else 0,
        )

        picked_color = st.radio(
            "Track color style",
            COLOR_MODES,
            index=COLOR_MODES.index(filters["color_mode"])
            if filters["color_mode"] in COLOR_MODES
            else 0,
        )

        show_endpoints = st.checkbox(
            "Show endpoints for selected vessel",
            value=filters["show_points"],
        )

        picked_overlays = st.multiselect(
            "Geospatial overlays",
            list(OVERLAY_CONFIG),
            default=[name for name in filters["overlays"] if name in OVERLAY_CONFIG],
        )

        submitted = st.form_submit_button(
            "Apply map changes",
            type="primary",
            use_container_width=True,
        )

if submitted:
    st.session_state.filters = {
        "start_day": start_day,
        "end_day": end_day,
        "vessel": picked_ship,
        "route_filter": picked_route_type,
        "detection_mode": picked_model,
        "color_mode": picked_color,
        "show_points": show_endpoints,
        "overlays": picked_overlays,
    }
    st.rerun()

filters = st.session_state.filters
active_start = filters["start_day"]
active_end = filters["end_day"]
active_ship = filters["vessel"]

range_df = df[df["day"].between(active_start, active_end)].copy()
range_df = apply_detection_mode(range_df, filters["detection_mode"])

ship_stats = range_df.groupby("mmsi", as_index=False).agg(
    unusual=("unusual", "any"),
    windows=("window_start", "size"),
)

if filters["route_filter"] == "Unusual only":
    matching_ships = set(ship_stats.loc[ship_stats["unusual"], "mmsi"])
elif filters["route_filter"] == "Normal only":
    matching_ships = set(ship_stats.loc[~ship_stats["unusual"], "mmsi"])
else:
    matching_ships = set(ship_stats["mmsi"])

if active_ship != "All ships":
    matching_ships &= {active_ship}

visible_df = range_df[range_df["mmsi"].isin(matching_ships)].copy()
map_df = visible_df
is_sampled = False

if active_ship == "All ships" and len(visible_df) > 5000:
    is_sampled = True
    flagged_ids = list(
        ship_stats.loc[ship_stats["unusual"] & ship_stats["mmsi"].isin(matching_ships), "mmsi"]
    )
    normal_ids = list(
        ship_stats.loc[(~ship_stats["unusual"]) & ship_stats["mmsi"].isin(matching_ships), "mmsi"]
    )
    keep_ids = set((flagged_ids + normal_ids)[:160])
    map_df = visible_df[visible_df["mmsi"].isin(keep_ids)].copy()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ships in range", f"{len(ship_stats):,}")
col2.metric("Unusual ships", f"{int(ship_stats['unusual'].sum()):,}")
col3.metric("Route windows", f"{len(range_df):,}")
col4.metric(
    "AIS-gap windows",
    f"{int((range_df['max_ais_gap_minutes'] > AIS_GAP_BREAK_MINUTES).sum()):,}",
)

if is_sampled:
    st.info(
        f"Showing unbroken trajectories for {map_df['mmsi'].nunique():,} vessels "
        f"({len(map_df):,} segments). Select a single vessel to view its complete route."
    )

st.markdown(f"### Routes: {active_start} through {active_end}")

if filters["color_mode"] == "Normal vs. Anomaly":
    st.markdown(
        "**Track Color Key:** &nbsp; "
        "<span style='color:#8e44ad;font-weight:bold;'>■ Both (30-Min & 5-Min)</span> &nbsp;&nbsp; "
        "<span style='color:#e74c3c;font-weight:bold;'>■ 5-Min Tactical Burst Only</span> &nbsp;&nbsp; "
        "<span style='color:#ec4899;font-weight:bold;'>■ 30-Min Sustained/Loitering Only</span> &nbsp;&nbsp; "
        "<span style='color:#2563eb;font-weight:bold;'>■ Normal Fleet</span>",
        unsafe_allow_html=True,
    )

route_map = folium.Map(
    location=[(MIN_LAT + MAX_LAT) / 2, (MIN_LON + MAX_LON) / 2],
    zoom_start=9,
    tiles="OpenStreetMap",
    control_scale=True,
)
Fullscreen().add_to(route_map)

for layer_name in filters["overlays"]:
    stem, _, _ = OVERLAY_CONFIG[layer_name]
    add_bold_geojson_overlay(route_map, layer_name, stem, OVERLAY_CONFIG, PROJECT_ROOT)

partner["add_overlay_legend"](route_map, filters["overlays"])
draw_continuous_routes(
    route_map,
    map_df,
    filters["color_mode"],
    active_ship,
    filters["show_points"],
)
add_sar_markers(route_map, PROJECT_ROOT, active_start, active_end, active_ship)

folium.LayerControl(collapsed=False).add_to(route_map)
st_folium(route_map, use_container_width=True, height=720, returned_objects=[])

st.markdown("### Unusual-window explanations")
flagged_rows = visible_df[visible_df["unusual"]].copy()
if flagged_rows.empty:
    st.success("No unusual windows are present in the current map selection.")
else:
    flagged_rows["window_start"] = flagged_rows["window_start"].dt.strftime("%Y-%m-%d %H:%M UTC")
    table_df = flagged_rows[
        [
            "mmsi",
            "vessel_group",
            "window_start",
            "reasons",
            "max_ais_gap_minutes",
            "max_speed_knots",
            "max_turn_rate_deg_min",
        ]
    ].rename(
        columns={
            "mmsi": "MMSI",
            "vessel_group": "Vessel group",
            "window_start": "Window",
            "reasons": "Reason(s)",
            "max_ais_gap_minutes": "Max AIS gap (min)",
            "max_speed_knots": "Max speed (knots)",
            "max_turn_rate_deg_min": "Max turn rate (deg/min)",
        }
    )
    st.dataframe(table_df, hide_index=True, use_container_width=True)
    st.download_button(
        "Download Flagged Anomalies (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="san_diego_flagged_anomalies_selection.csv",
        mime="text/csv",
    )

render_analysis_tabs(PROJECT_ROOT)
