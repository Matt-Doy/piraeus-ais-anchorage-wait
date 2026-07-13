"""Dérive empiriquement la zone de quai cargo (terminal à conteneurs d'Ikonio).

Miroir de `anchorage.py` : le polygone officiel `piraeus_port.shp` ne couvre
que le port passagers/ferries, pas le cargo. Le vrai quai cargo est l'amas
dense identifié au checkpoint 1, au NORD du point harbour "PIRAEUS" (par
opposition à la zone de mouillage, au sud). Même méthode, seuils identiques :

1. Points cargo à l'arrêt (speed < SPEED_STOP_KN), hors du polygone port
   officiel (`in_port` = False).
2. Retrait d'un rayon (`NEIGHBOR_EXCL_M`) autour de chacun des 21 ports/
   marinas de `harbours.shp`.
3. DBSCAN (distances en mètres, projection EPSG:2100) sur ce qui reste.
4. Parmi les amas, on garde ceux dont le centroïde est au NORD du point
   "PIRAEUS" ET à moins de `QUAY_MERGE_DIST_M` du centroïde de l'amas nord
   dominant (fusion des bassins du même terminal). Constaté sur ces
   données : deux amas nord, ~685 m d'écart (probables deux bassins/postes
   du terminal Ikonio) -> fusionnés. Un troisième amas nord (139 pts) est à
   9,6 km, en bordure nord de la zone de couverture AIS -- hors critère de
   proximité, donc exclu (emplacement sans rapport, pas le terminal).
5. Enveloppe concave (Shapely) sur les points fusionnés + buffer de lissage.
6. Un seul garde-fou géométrique, explicite et imprimé : la zone de quai ne doit
   pas intersecter le polygone passager officiel (`piraeus_port.shp`). Séparation
   passager/cargo par la géométrie réelle des deux usages, pas par une ligne de
   latitude arbitraire (un clip par latitude a été essayé et rejeté : il ampute
   la partie du vrai terminal qui descend sous la latitude du point PIRAEUS).
   Si aucune intersection n'est détectée, rien n'est retiré.

Tous les seuils sont des constantes, réutilisées depuis `anchorage.py` pour
rester cohérentes avec la zone de mouillage.
"""

from pathlib import Path

import duckdb
import geopandas as gpd
from shapely import concave_hull
from shapely.geometry import MultiPoint

import anchorage as anch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
HARBOURS_SHP = PROJECT_ROOT / "geodata" / "harbours" / "harbours.shp"
PORT_SHP = PROJECT_ROOT / "geodata" / "piraeus_port" / "piraeus_port.shp"
OUT_GEOJSON = PROJECT_ROOT / "data" / "interim" / "quay_zone.geojson"

CARGO_TABLE = anch.CARGO_TABLE
WGS84 = anch.WGS84
GREEK_GRID = anch.GREEK_GRID

# --- Seuils explicites (identiques à anchorage.py, modifiables) ------------
SPEED_STOP_KN = anch.SPEED_STOP_KN
NEIGHBOR_EXCL_M = anch.NEIGHBOR_EXCL_M
DBSCAN_EPS_M = anch.DBSCAN_EPS_M
DBSCAN_MIN_SAMPLES = anch.DBSCAN_MIN_SAMPLES
CONCAVE_RATIO = anch.CONCAVE_RATIO
BUFFER_M = anch.BUFFER_M
NORTH_REF_HARBOUR = "PIRAEUS"  # amas retenus = au nord de ce point (quai)
QUAY_MERGE_DIST_M = 1500       # fusionne les amas nord dont les centroïdes sont proches
                                # (même échelle que NEIGHBOR_EXCL_M -- "même terminal")


def select_quay_clusters(points: gpd.GeoDataFrame, harbours: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    north_ref_lat = harbours.loc[harbours["Port Name"] == NORTH_REF_HARBOUR, "geometry"].iloc[0].y

    clustered = points[points["cluster"] != -1]
    stats = (
        clustered.groupby("cluster")
        .agg(n=("cluster", "size"), centroid_lat=("geometry", lambda g: g.y.mean()))
        .sort_values("n", ascending=False)
    )
    print("\nAmas détectés (avant filtre 'au nord') :")
    print(stats.to_string())

    north_clusters = stats[stats["centroid_lat"] > north_ref_lat]
    if north_clusters.empty:
        raise RuntimeError("Aucun amas au nord du point PIRAEUS -- seuils à revoir")

    dominant_id = north_clusters.index[0]
    dominant_centroid_m = (
        clustered[clustered["cluster"] == dominant_id].to_crs(GREEK_GRID).geometry.union_all().centroid
    )

    kept_ids = []
    for cid in north_clusters.index:
        centroid_m = clustered[clustered["cluster"] == cid].to_crs(GREEK_GRID).geometry.union_all().centroid
        dist = centroid_m.distance(dominant_centroid_m)
        n = int(north_clusters.loc[cid, "n"])
        if dist <= QUAY_MERGE_DIST_M:
            kept_ids.append(cid)
            print(f"  cluster {cid} ({n:,} pts) : {dist:.0f} m du dominant -> fusionné")
        else:
            print(f"  cluster {cid} ({n:,} pts) : {dist:.0f} m du dominant -> exclu "
                  f"(> QUAY_MERGE_DIST_M={QUAY_MERGE_DIST_M} m, hors terminal)")

    total_n = int(north_clusters.loc[kept_ids, "n"].sum())
    print(f"\nAmas nord retenus (fusionnés, au nord de PIRAEUS lat > {north_ref_lat:.5f}) : "
          f"{kept_ids}, {total_n:,} points au total")

    return clustered[clustered["cluster"].isin(kept_ids)]


def build_quay_polygon(cluster_points: gpd.GeoDataFrame, port_official: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    points_m = cluster_points.to_crs(GREEK_GRID)
    hull = concave_hull(MultiPoint(list(points_m.geometry)), ratio=CONCAVE_RATIO)
    hull_buffered = hull.buffer(BUFFER_M)
    area_before_guard = hull_buffered.area

    # Garde-fou unique : la zone de quai ne doit pas intersecter le polygone
    # passager officiel. Test direct -- si aucune intersection, rien n'est retiré.
    port_m = port_official.to_crs(GREEK_GRID).geometry.union_all()
    if hull_buffered.intersects(port_m):
        overlap_area = hull_buffered.intersection(port_m).area
        final_geom = hull_buffered.difference(port_m)
        pct_removed = 100 * overlap_area / area_before_guard
        print(f"\nGarde-fou (non-intersection avec piraeus_port.shp) : intersection détectée, "
              f"{overlap_area:,.0f} m² retirés ({pct_removed:.1f} % de l'aire) -> "
              f"{final_geom.area:,.0f} m² restants")
    else:
        final_geom = hull_buffered
        print(f"\nGarde-fou (non-intersection avec piraeus_port.shp) : aucune intersection "
              f"détectée, rien retiré ({area_before_guard:,.0f} m² conservés)")

    gdf = gpd.GeoDataFrame(
        {
            "name": ["quay_zone_sep2017"],
            "speed_stop_kn": [SPEED_STOP_KN],
            "neighbor_excl_m": [NEIGHBOR_EXCL_M],
            "dbscan_eps_m": [DBSCAN_EPS_M],
            "dbscan_min_samples": [DBSCAN_MIN_SAMPLES],
            "concave_ratio": [CONCAVE_RATIO],
            "buffer_m": [BUFFER_M],
            "quay_merge_dist_m": [QUAY_MERGE_DIST_M],
            "n_points": [len(cluster_points)],
        },
        geometry=[final_geom],
        crs=GREEK_GRID,
    ).to_crs(WGS84)

    return gdf


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    harbours = gpd.read_file(HARBOURS_SHP)
    print(f"CRS harbours : {harbours.crs} (attendu {WGS84})")

    candidates = anch.load_candidate_points(con)
    con.close()

    candidates = candidates[~candidates.geometry.is_empty]
    cleaned = anch.exclude_neighbours(candidates, harbours)
    clustered = anch.run_dbscan(cleaned)
    quay_points = select_quay_clusters(clustered, harbours)

    port_official = gpd.read_file(PORT_SHP)
    polygon = build_quay_polygon(quay_points, port_official)

    OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    polygon.to_file(OUT_GEOJSON, driver="GeoJSON")
    print(f"\nPolygone de quai écrit -> {OUT_GEOJSON}")
    print(polygon.drop(columns="geometry").to_string(index=False))


if __name__ == "__main__":
    main()
