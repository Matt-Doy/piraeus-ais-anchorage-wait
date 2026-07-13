"""Generate the English-titled figures used in the public documentation.

This script does NOT retrain any model and does NOT recompute the escales
table. It only re-plots existing, already-saved artefacts:

  - the target and congestion distributions from `model_dataset_wait.parquet`
    (the checkpoint-5 modelling dataset),
  - the LightGBM feature importances from the saved
    `model_feature_importance.parquet` (gains averaged over the 2 temporal folds),
  - the predicted-vs-actual scatter from the saved `model_results.parquet`
    (per-escale test predictions),

and additionally renders one new static map of the project geography
(official port polygon, derived anchorage zone, derived quay zone, and a
cargo position sample) with matplotlib + GeoPandas, to illustrate the
spatial method that the interactive HTML maps show dynamically.

All figures are written to `docs/figures/` with English titles/labels so the
public repository is consistent in one language.
"""

import math
from pathlib import Path

import duckdb
import geopandas as gpd
import matplotlib.pyplot as plt
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
DATASET_PARQUET = PROJECT_ROOT / "data" / "processed" / "model_dataset_wait.parquet"
RESULTS_PARQUET = PROJECT_ROOT / "data" / "processed" / "model_results.parquet"
IMPORTANCE_PARQUET = PROJECT_ROOT / "data" / "processed" / "model_feature_importance.parquet"

PORT_SHP = PROJECT_ROOT / "geodata" / "piraeus_port" / "piraeus_port.shp"
HARBOURS_SHP = PROJECT_ROOT / "geodata" / "harbours" / "harbours.shp"
ANCHORAGE_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"
QUAY_GEOJSON = PROJECT_ROOT / "data" / "interim" / "quay_zone.geojson"

OUT_DIR = PROJECT_ROOT / "docs" / "figures"

WGS84 = "EPSG:4326"
CARGO_TABLE = "ais_dynamic_sep2017_cargo"
GEO_SAMPLE_SIZE = 12000
SPEED_STOP_KN = 0.5  # same "stopped" convention as anchorage.py, only for colouring the sample

TEMPORAL_COLS = {"hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"}
CONGESTION_COLS = {"n_cargos_anchorage", "n_cargos_quay", "arr_rate_24h", "arr_rate_48h"}
GROUP_COLORS = {"vessel": "#8B0000", "temporal": "#1f6feb", "congestion": "#228B22"}
MODEL_LABELS = {"baseline_mediane": "Baseline (median)", "lightgbm": "LightGBM", "ridge": "Ridge"}
FOLD_LABELS = {
    "pli1 (train=2017, test=2018)": "Fold 1 (train 2017 -> test 2018)",
    "pli2 (train=2017+2018, test=2019)": "Fold 2 (train 2017-2018 -> test 2019)",
}
FOLD_COLORS = {
    "pli1 (train=2017, test=2018)": "#1f6feb",
    "pli2 (train=2017+2018, test=2019)": "#8B0000",
}


def feature_group(feature: str) -> str:
    if feature in TEMPORAL_COLS:
        return "temporal"
    if feature in CONGESTION_COLS:
        return "congestion"
    return "vessel"  # shiptype_*, country_*


# --- Figure 1: target distribution ------------------------------------------

def fig_target_distribution(df: pl.DataFrame) -> None:
    n = df.height
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(df["wait_anchorage_h"], bins=30, color="#228B22", edgecolor="white")
    axes[0].set_title(f"Anchorage waiting time (raw), n={n}")
    axes[0].set_xlabel("hours")
    axes[0].set_ylabel("number of port calls")
    axes[1].hist(df["wait_anchorage_h_log1p"], bins=30, color="#1f6feb", edgecolor="white")
    axes[1].set_title(f"Anchorage waiting time, log1p, n={n}")
    axes[1].set_xlabel("log(1 + hours)")
    fig.suptitle("Prediction target — strong right skew motivates log1p training")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "target_distribution.png", dpi=110)
    plt.close(fig)


# --- Figure 2: congestion feature distributions -----------------------------

def fig_congestion_distributions(df: pl.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    specs = [
        ("n_cargos_anchorage", "#228B22", "Cargo vessels in anchorage at arrival"),
        ("n_cargos_quay", "#8B0000", "Cargo vessels at quay at arrival"),
        ("arr_rate_24h", "#1f6feb", "Anchorage arrivals in prior 24 h"),
        ("arr_rate_48h", "#b8860b", "Anchorage arrivals in prior 48 h"),
    ]
    for ax, (col, color, title) in zip(axes.flat, specs):
        ax.hist(df[col], bins=20, color=color, edgecolor="white")
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("number of port calls")
    fig.suptitle("Congestion features at the prediction point T (self-excluded)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "congestion_distributions.png", dpi=110)
    plt.close(fig)


# --- Figure 3: feature importance (from saved gains) ------------------------

def fig_feature_importance(imp_df: pl.DataFrame) -> None:
    avg = (
        imp_df.group_by("feature").agg(pl.col("gain").mean().alias("gain_mean"))
        .with_columns(pl.col("feature").map_elements(feature_group, return_dtype=pl.Utf8).alias("group"))
        .sort("gain_mean")
    )
    colors = [GROUP_COLORS[g] for g in avg["group"].to_list()]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(avg["feature"].to_list(), avg["gain_mean"].to_list(), color=colors)
    ax.set_xlabel("mean gain (averaged over the 2 temporal folds)")
    ax.set_title("LightGBM feature importance")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    ax.legend(handles, GROUP_COLORS.keys(), loc="lower right", title="feature family")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=110)
    plt.close(fig)


# --- Figure 4: predicted vs actual (from saved predictions) -----------------

def fig_pred_vs_actual(preds: pl.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    lim = max(preds["actual_h"].max(), preds["pred_h"].max()) * 1.05
    for ax, model in zip(axes, ["baseline_mediane", "lightgbm"]):
        sub = preds.filter(pl.col("model") == model)
        for fold_name, color in FOLD_COLORS.items():
            fold_sub = sub.filter(pl.col("fold") == fold_name)
            ax.scatter(fold_sub["actual_h"], fold_sub["pred_h"], s=22, alpha=0.7,
                       color=color, label=FOLD_LABELS[fold_name])
        ax.plot([0, lim], [0, lim], color="gray", linestyle="--", linewidth=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("actual waiting time (h)")
        ax.set_title(MODEL_LABELS[model])
    axes[0].set_ylabel("predicted waiting time (h)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Predicted vs actual on the test folds (hours) — baseline vs LightGBM")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pred_vs_actual.png", dpi=110)
    plt.close(fig)


# --- Figure 5: project geography (new static map) ---------------------------

def fig_project_geography() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    sample = con.execute(f"""
        SELECT lon, lat, speed
        FROM {CARGO_TABLE}
        USING SAMPLE {GEO_SAMPLE_SIZE}
    """).fetch_df()
    con.close()

    port = gpd.read_file(PORT_SHP).to_crs(WGS84)
    anchorage = gpd.read_file(ANCHORAGE_GEOJSON).to_crs(WGS84)
    quay = gpd.read_file(QUAY_GEOJSON).to_crs(WGS84)
    harbours = gpd.read_file(HARBOURS_SHP).to_crs(WGS84)

    moving = sample[sample["speed"] >= SPEED_STOP_KN]
    stopped = sample[sample["speed"] < SPEED_STOP_KN]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.scatter(moving["lon"], moving["lat"], s=2, c="#9ecae1", alpha=0.5,
               label="cargo positions — moving")
    ax.scatter(stopped["lon"], stopped["lat"], s=2, c="#fdae6b", alpha=0.7,
               label="cargo positions — stopped (< 0.5 kn)")

    port.plot(ax=ax, facecolor="red", edgecolor="red", alpha=0.15, linewidth=1.5)
    port.boundary.plot(ax=ax, color="red", linewidth=1.5, label="official port polygon (passenger/ferry)")
    anchorage.plot(ax=ax, facecolor="#228B22", edgecolor="#228B22", alpha=0.30, linewidth=1.5)
    anchorage.boundary.plot(ax=ax, color="#228B22", linewidth=1.5, label="derived anchorage zone")
    quay.plot(ax=ax, facecolor="#6a51a3", edgecolor="#6a51a3", alpha=0.35, linewidth=1.5)
    quay.boundary.plot(ax=ax, color="#6a51a3", linewidth=1.5, label="derived quay zone (Ikonio terminal)")

    piraeus = harbours[harbours["Port Name"] == "PIRAEUS"]
    if not piraeus.empty:
        p = piraeus.geometry.iloc[0]
        ax.scatter([p.x], [p.y], s=60, c="black", marker="*", zorder=5, label="PIRAEUS reference point")

    ax.set_xlim(23.50, 23.68)
    ax.set_ylim(37.88, 37.98)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title("Project geography — official port vs empirically derived cargo zones\n"
                 "(September 2017 pilot cargo sample)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    # Correct longitude/latitude scaling at ~37.93 deg N so distances are not distorted.
    ax.set_aspect(1.0 / math.cos(math.radians(37.93)), adjustable="box")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "project_geography.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = pl.read_parquet(DATASET_PARQUET)
    preds = pl.read_parquet(RESULTS_PARQUET)
    imp = pl.read_parquet(IMPORTANCE_PARQUET)

    fig_target_distribution(dataset)
    fig_congestion_distributions(dataset)
    fig_feature_importance(imp)
    fig_pred_vs_actual(preds)
    fig_project_geography()

    print(f"Figures written to {OUT_DIR}:")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
