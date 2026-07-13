"""Validation visuelle du checkpoint 2 : trajectoires, distributions, comptages.

Trace quelques navires représentatifs (attente courte/médiane/longue au
mouillage, plus un cas direct au quai) avec les instants clés marqués, et
produit l'histogramme des temps d'attente. Sert de contrôle visuel final
avant de considérer la table des escales validée -- conformément à la règle
"aucune boîte noire", aucun chiffre n'est montré sans qu'on puisse le
vérifier sur une trajectoire réelle.
"""

from pathlib import Path

import duckdb
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

import build_escales as be

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
ANCHORAGE_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"
QUAY_GEOJSON = PROJECT_ROOT / "data" / "interim" / "quay_zone.geojson"
OUT_MAP_HTML = PROJECT_ROOT / "notebooks" / "checkpoint2_trajectories_map.html"
OUT_HIST_PNG = PROJECT_ROOT / "notebooks" / "checkpoint2_wait_distribution.png"

CARGO_TABLE = be.CARGO_TABLE
ESCALES_TABLE = be.ESCALES_TABLE


def pick_sample_vessels(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    with_wait = con.execute(f"""
        SELECT * FROM {ESCALES_TABLE} WHERE NOT direct_to_quay ORDER BY wait_anchorage_h
    """).fetch_df()

    n = len(with_wait)
    picks = with_wait.iloc[[0, n // 2, n - 1]].copy()
    picks["label"] = ["attente courte", "attente médiane", "attente longue"]

    direct = con.execute(f"""
        SELECT * FROM {ESCALES_TABLE} WHERE direct_to_quay
        ORDER BY vessel_id, quay_entry_ts LIMIT 1
    """).fetch_df()
    direct["label"] = ["direct au quai (wait=0)"]

    return pd.concat([picks, direct], ignore_index=True)


def load_track(con: duckdb.DuckDBPyConnection, vessel_id: str, start, end) -> pd.DataFrame:
    return con.execute(f"""
        SELECT ts, lon, lat, speed FROM {CARGO_TABLE}
        WHERE vessel_id = '{vessel_id}' AND ts BETWEEN ? AND ?
        ORDER BY ts
    """, [start, end]).fetch_df()


def build_map(con: duckdb.DuckDBPyConnection, picks: pd.DataFrame) -> folium.Map:
    anchorage = gpd.read_file(ANCHORAGE_GEOJSON)
    quay = gpd.read_file(QUAY_GEOJSON)

    m = folium.Map(location=[37.92, 23.61], zoom_start=12, tiles="cartodbpositron")
    folium.GeoJson(anchorage, name="Zone de mouillage",
                    style_function=lambda _: {"color": "#228B22", "weight": 2, "fillOpacity": 0.1}).add_to(m)
    folium.GeoJson(quay, name="Zone de quai",
                    style_function=lambda _: {"color": "#8B0000", "weight": 2, "fillOpacity": 0.15}).add_to(m)

    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#17becf"]
    for i, row in picks.iterrows():
        arr = row["arr_anchorage_ts"]
        dep = row["dep_anchorage_ts"]
        quay_ts = row["quay_entry_ts"]
        window_start = (arr if pd.notna(arr) else quay_ts) - pd.Timedelta(hours=3)
        window_end = quay_ts + pd.Timedelta(hours=1)

        track = load_track(con, row["vessel_id"], window_start, window_end)
        if track.empty:
            continue
        color = colors[i % len(colors)]

        layer = folium.FeatureGroup(name=f"{row['label']} ({row['vessel_id'][:10]}…)")
        folium.PolyLine(list(zip(track.lat, track.lon)), color=color, weight=2, opacity=0.7).add_to(layer)

        if pd.notna(arr):
            folium.Marker([track.loc[(track.ts - arr).abs().idxmin(), "lat"],
                            track.loc[(track.ts - arr).abs().idxmin(), "lon"]],
                           icon=folium.Icon(color="green", icon="play"),
                           tooltip=f"Arrivée mouillage {arr}").add_to(layer)
            folium.Marker([track.loc[(track.ts - dep).abs().idxmin(), "lat"],
                            track.loc[(track.ts - dep).abs().idxmin(), "lon"]],
                           icon=folium.Icon(color="orange", icon="stop"),
                           tooltip=f"Départ mouillage {dep}").add_to(layer)
        folium.Marker([track.loc[(track.ts - quay_ts).abs().idxmin(), "lat"],
                        track.loc[(track.ts - quay_ts).abs().idxmin(), "lon"]],
                       icon=folium.Icon(color="red", icon="anchor"),
                       tooltip=f"Entrée quai {quay_ts} — wait_anchorage={row['wait_anchorage_h']:.1f}h").add_to(layer)
        layer.add_to(m)

    folium.LayerControl().add_to(m)
    return m


def build_histogram(con: duckdb.DuckDBPyConnection) -> None:
    df = con.execute(f"SELECT wait_anchorage_h, wait_total_h FROM {ESCALES_TABLE} WHERE NOT direct_to_quay").fetch_df()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(df.wait_anchorage_h, bins=12, color="#228B22", edgecolor="white")
    axes[0].set_title(f"Temps d'attente au mouillage (h), n={len(df)}")
    axes[0].set_xlabel("heures")
    axes[1].hist(df.wait_total_h, bins=12, color="#8B0000", edgecolor="white")
    axes[1].set_title(f"Temps total mouillage→quai (h), n={len(df)}")
    axes[1].set_xlabel("heures")
    fig.suptitle("Checkpoint 2 — distributions des temps d'attente (escales avec mouillage observé)")
    fig.tight_layout()
    fig.savefig(OUT_HIST_PNG, dpi=110)
    print(f"Histogramme écrit -> {OUT_HIST_PNG}")


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)

    picks = pick_sample_vessels(con)
    print("Navires sélectionnés pour la carte de trajectoires :")
    print(picks[["label", "vessel_id", "wait_anchorage_h", "wait_total_h"]].to_string(index=False))

    m = build_map(con, picks)
    OUT_MAP_HTML.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(OUT_MAP_HTML))
    print(f"\nCarte de trajectoires écrite -> {OUT_MAP_HTML}")

    build_histogram(con)
    con.close()


if __name__ == "__main__":
    main()
