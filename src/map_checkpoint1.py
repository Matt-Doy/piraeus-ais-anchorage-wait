"""Carte de validation visuelle du checkpoint 1.

Affiche : polygone du port officiel, zone de mouillage dérivée, ports/
marinas voisins avec leur rayon d'exclusion, et un échantillon de
positions cargo (coloré arrêt/mouvement). Tous les seuils utilisés sont
rappelés dans un encart, conformément à la règle "aucune boîte noire".
"""

from pathlib import Path

import duckdb
import folium
import geopandas as gpd

import anchorage as anch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
PORT_SHP = PROJECT_ROOT / "geodata" / "piraeus_port" / "piraeus_port.shp"
HARBOURS_SHP = PROJECT_ROOT / "geodata" / "harbours" / "harbours.shp"
ANCHORAGE_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"
OUT_HTML = PROJECT_ROOT / "notebooks" / "checkpoint1_map.html"

CARGO_TABLE = "ais_dynamic_sep2017_cargo"
SAMPLE_SIZE = 8000

LEGEND_HTML = f"""
<div style="position: fixed; bottom: 20px; left: 20px; z-index: 9999;
            background: white; padding: 10px 14px; border: 2px solid #333;
            border-radius: 6px; font-size: 12px; line-height: 1.5; max-width: 320px;">
<b>Checkpoint 1 &mdash; seuils appliqués</b><br>
Filtre cargo&nbsp;: codes AIS 70&ndash;79<br>
Arrêt&nbsp;: speed &lt; {anch.SPEED_STOP_KN} kn<br>
Exclusion voisins&nbsp;: rayon {anch.NEIGHBOR_EXCL_M} m autour des 21 ports/marinas
(Le Pirée inclus)<br>
DBSCAN&nbsp;: eps={anch.DBSCAN_EPS_M} m, min_samples={anch.DBSCAN_MIN_SAMPLES}<br>
Amas retenu&nbsp;: le plus grand au sud du point PIRAEUS<br>
Enveloppe&nbsp;: concave_hull ratio={anch.CONCAVE_RATIO}, buffer {anch.BUFFER_M} m<br>
<span style="color:red;">&#9632;</span> port officiel (passagers/ferries)&nbsp;&mdash;&nbsp;
<span style="color:#228B22;">&#9632;</span> zone de mouillage dérivée<br>
<span style="color:#1f77b4;">&#9679;</span> cargo en mouvement&nbsp;&mdash;&nbsp;
<span style="color:orange;">&#9679;</span> cargo à l'arrêt
</div>
"""


def load_sample(con: duckdb.DuckDBPyConnection) -> gpd.GeoDataFrame:
    df = con.execute(f"""
        SELECT lon, lat, speed, in_port
        FROM {CARGO_TABLE}
        USING SAMPLE {SAMPLE_SIZE}
    """).fetch_df()
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=anch.WGS84)


def build_map() -> folium.Map:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    sample = load_sample(con)
    con.close()

    port = gpd.read_file(PORT_SHP)
    harbours = gpd.read_file(HARBOURS_SHP)
    anchorage = gpd.read_file(ANCHORAGE_GEOJSON)

    center = [37.92, 23.62]
    m = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

    folium.GeoJson(
        port,
        name="Port officiel (piraeus_port.shp)",
        style_function=lambda _: {"color": "red", "weight": 2, "fillOpacity": 0.1},
    ).add_to(m)

    folium.GeoJson(
        anchorage,
        name="Zone de mouillage dérivée",
        style_function=lambda _: {"color": "#228B22", "weight": 2, "fillColor": "#228B22", "fillOpacity": 0.25},
        tooltip=folium.GeoJsonTooltip(fields=["n_points", "speed_stop_kn", "dbscan_eps_m", "dbscan_min_samples"]),
    ).add_to(m)

    voisins_layer = folium.FeatureGroup(name="Ports/marinas voisins + rayon d'exclusion")
    for _, h in harbours.iterrows():
        folium.CircleMarker(
            location=[h.geometry.y, h.geometry.x],
            radius=4,
            color="black",
            fill=True,
            fill_opacity=1,
            tooltip=h["Port Name"],
        ).add_to(voisins_layer)
        folium.Circle(
            location=[h.geometry.y, h.geometry.x],
            radius=anch.NEIGHBOR_EXCL_M,
            color="gray",
            weight=1,
            fill=False,
            dash_array="4",
        ).add_to(voisins_layer)
    voisins_layer.add_to(m)

    cargo_layer = folium.FeatureGroup(name=f"Échantillon cargo (n={len(sample):,})")
    for _, row in sample.iterrows():
        is_stop = row.speed < anch.SPEED_STOP_KN
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=1.5,
            color="orange" if is_stop else "#1f77b4",
            fill=True,
            fill_opacity=0.5,
            weight=0,
        ).add_to(cargo_layer)
    cargo_layer.add_to(m)

    folium.LayerControl().add_to(m)
    m.get_root().html.add_child(folium.Element(LEGEND_HTML))

    return m


def main() -> None:
    m = build_map()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(OUT_HTML))
    print(f"Carte écrite -> {OUT_HTML}")


if __name__ == "__main__":
    main()
