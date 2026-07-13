"""Carte de validation de la zone de quai cargo (porte avant de la figer).

Affiche : polygone du port officiel, zone de mouillage (CP1), zone de quai
fusionnée (ce script -- deux bassins du terminal Ikonio réunis), point de
référence PIRAEUS, l'amas exclu (hors critère de proximité), et l'effet du
garde-fou unique (non-intersection avec le polygone passager officiel),
pour que la fusion soit vérifiable visuellement et non une boîte noire.
"""

from pathlib import Path

import duckdb
import folium
import geopandas as gpd

import anchorage as anch
import quay_zone as qz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
PORT_SHP = PROJECT_ROOT / "geodata" / "piraeus_port" / "piraeus_port.shp"
HARBOURS_SHP = PROJECT_ROOT / "geodata" / "harbours" / "harbours.shp"
ANCHORAGE_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"
QUAY_GEOJSON = PROJECT_ROOT / "data" / "interim" / "quay_zone.geojson"
OUT_HTML = PROJECT_ROOT / "notebooks" / "checkpoint2_quay_map.html"

CLUSTER_COLORS = {
    "quay (retenu)": "#8B0000",       # rouge foncé
    "nord alternatif (écarté)": "#FF8C00",  # orange, amas runner-up
    "mouillage (CP1)": "#228B22",     # vert, pour repère
}

LEGEND_HTML = f"""
<div style="position: fixed; bottom: 20px; left: 20px; z-index: 9999;
            background: white; padding: 10px 14px; border: 2px solid #333;
            border-radius: 6px; font-size: 12px; line-height: 1.5; max-width: 340px;">
<b>Checkpoint 2 &mdash; zone de quai, seuils appliqués</b><br>
Arrêt&nbsp;: speed &lt; {qz.SPEED_STOP_KN} kn<br>
Exclusion voisins&nbsp;: rayon {qz.NEIGHBOR_EXCL_M} m<br>
DBSCAN&nbsp;: eps={qz.DBSCAN_EPS_M} m, min_samples={qz.DBSCAN_MIN_SAMPLES}<br>
Amas nord fusionnés&nbsp;: centroïdes à &lt; {qz.QUAY_MERGE_DIST_M} m du dominant<br>
Enveloppe&nbsp;: concave_hull ratio={qz.CONCAVE_RATIO}, buffer {qz.BUFFER_M} m<br>
Garde-fou unique&nbsp;: non-intersection avec le polygone passager officiel
(test direct, rien retiré si pas de contact)<br>
<span style="color:red;">&#9632;</span> port officiel (passagers/ferries)<br>
<span style="color:#228B22;">&#9632;</span> zone de mouillage (CP1)&nbsp;&mdash;&nbsp;
<span style="color:#8B0000;">&#9632;</span> zone de quai (fusionnée, garde-fous appliqués)<br>
<span style="color:#8B0000;">&#9679;</span> points amas fusionnés (quai)&nbsp;&mdash;&nbsp;
<span style="color:#888888;">&#9679;</span> amas nord exclu (&gt;{qz.QUAY_MERGE_DIST_M} m du dominant,
hors terminal)
</div>
"""


def build_map() -> folium.Map:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    harbours = gpd.read_file(HARBOURS_SHP)
    candidates = qz.anch.load_candidate_points(con)
    con.close()

    candidates = candidates[~candidates.geometry.is_empty]
    cleaned = qz.anch.exclude_neighbours(candidates, harbours)
    clustered = qz.anch.run_dbscan(cleaned)

    port = gpd.read_file(PORT_SHP)
    anchorage = gpd.read_file(ANCHORAGE_GEOJSON)
    quay = gpd.read_file(QUAY_GEOJSON)
    pir = harbours.loc[harbours["Port Name"] == "PIRAEUS", "geometry"].iloc[0]

    center = [37.94, 23.61]
    m = folium.Map(location=center, zoom_start=13, tiles="cartodbpositron")

    folium.GeoJson(
        port, name="Port officiel (piraeus_port.shp)",
        style_function=lambda _: {"color": "red", "weight": 2, "fillOpacity": 0.1},
    ).add_to(m)

    folium.GeoJson(
        anchorage, name="Zone de mouillage (CP1)",
        style_function=lambda _: {"color": "#228B22", "weight": 2, "fillColor": "#228B22", "fillOpacity": 0.15},
    ).add_to(m)

    folium.GeoJson(
        quay, name="Zone de quai (retenue)",
        style_function=lambda _: {"color": "#8B0000", "weight": 2, "fillColor": "#8B0000", "fillOpacity": 0.25},
        tooltip=folium.GeoJsonTooltip(fields=["n_points", "speed_stop_kn", "dbscan_eps_m", "dbscan_min_samples"]),
    ).add_to(m)

    folium.CircleMarker(
        location=[pir.y, pir.x], radius=6, color="black", fill=True, fill_opacity=1,
        tooltip="PIRAEUS (référence nord/sud)",
    ).add_to(m)

    north_ref_lat = pir.y
    stats = (
        clustered[clustered["cluster"] != -1]
        .groupby("cluster")
        .agg(n=("cluster", "size"), centroid_lat=("geometry", lambda g: g.y.mean()))
    )
    north = stats[stats["centroid_lat"] > north_ref_lat].sort_values("n", ascending=False)
    dominant_id = north.index[0]
    dominant_centroid_m = (
        clustered[clustered["cluster"] == dominant_id].to_crs("EPSG:2100").geometry.union_all().centroid
    )

    merged_ids, excluded_ids = [], []
    for cid in north.index:
        centroid_m = clustered[clustered["cluster"] == cid].to_crs("EPSG:2100").geometry.union_all().centroid
        (merged_ids if centroid_m.distance(dominant_centroid_m) <= qz.QUAY_MERGE_DIST_M else excluded_ids).append(cid)

    layer = folium.FeatureGroup(name="Amas DBSCAN (fusionnés / exclus)")
    for cid in merged_ids:
        sub = clustered[clustered["cluster"] == cid]
        for _, row in sub.sample(min(len(sub), 3000), random_state=0).iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x], radius=1.5,
                color="#8B0000", fill=True, fill_opacity=0.5, weight=0,
                tooltip=f"cluster {cid} (fusionné, quai)",
            ).add_to(layer)
    for cid in excluded_ids:
        sub = clustered[clustered["cluster"] == cid]
        for _, row in sub.sample(min(len(sub), 500), random_state=0).iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x], radius=1.5,
                color="#888888", fill=True, fill_opacity=0.5, weight=0,
                tooltip=f"cluster {cid} (exclu, hors terminal)",
            ).add_to(layer)
    layer.add_to(m)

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
