"""Dérive empiriquement la zone de mouillage cargo (aucun polygone fourni).

Méthode (validée par l'utilisateur, révisée après constat que
`piraeus_port.shp` ne couvre que le port passagers/ferries et laisse
passer tout le trafic cargo réel, notamment le terminal à conteneurs) :

1. Points cargo à l'arrêt (speed < SPEED_STOP_KN), hors du polygone port
   officiel (`in_port` = False).
2. Retrait d'un rayon (`NEIGHBOR_EXCL_M`) autour de CHACUN des 21 ports/
   marinas de `harbours.shp`, Le Pirée inclus : son point tombe en plein
   dans l'amas de quai du terminal à conteneurs (constaté visuellement),
   pas dans la zone d'attente au large.
3. DBSCAN (distances en mètres, projection EPSG:2100) sur ce qui reste.
4. Parmi les amas, on ne garde que ceux dont le centroïde est au sud du
   point "PIRAEUS" (zone d'approche), puis on retient le plus grand.
5. Enveloppe concave (Shapely) + léger buffer de lissage -> polygone final.

Tous les seuils sont des constantes en tête de fichier, imprimés dans les
logs et écrits en propriétés du GeoJSON produit.
"""

from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
from shapely import concave_hull
from shapely.geometry import MultiPoint
from sklearn.cluster import DBSCAN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
HARBOURS_SHP = PROJECT_ROOT / "geodata" / "harbours" / "harbours.shp"
OUT_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"

CARGO_TABLE = "ais_dynamic_sep2017_cargo"

WGS84 = "EPSG:4326"
GREEK_GRID = "EPSG:2100"  # projection métrique pour distances/DBSCAN

# --- Seuils explicites (modifiables) ---------------------------------------
SPEED_STOP_KN = 0.5        # ~39% des points cargo ; convention "arrêt" AIS
NEIGHBOR_EXCL_M = 1500      # rayon d'exclusion autour de chaque port/marina voisin
DBSCAN_EPS_M = 300          # distance de voisinage DBSCAN
DBSCAN_MIN_SAMPLES = 50     # densité minimale d'un amas retenu
CONCAVE_RATIO = 0.3         # serrage de l'enveloppe concave (0=convexe, 1=très concave)
BUFFER_M = 150               # lissage final du polygone
SOUTH_REF_HARBOUR = "PIRAEUS"  # amas retenu = au sud de ce point (zone d'approche)


def load_candidate_points(con: duckdb.DuckDBPyConnection) -> gpd.GeoDataFrame:
    df = con.execute(f"""
        SELECT lon, lat
        FROM {CARGO_TABLE}
        WHERE speed < {SPEED_STOP_KN}
          AND NOT in_port
    """).fetch_df()

    print(f"Points cargo à l'arrêt hors polygone port : {len(df):,}")

    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=WGS84)


def exclude_neighbours(points: gpd.GeoDataFrame, harbours: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    points_m = points.to_crs(GREEK_GRID)
    harbours_m = harbours.to_crs(GREEK_GRID)

    near_any = np.zeros(len(points_m), dtype=bool)
    for _, h in harbours_m.iterrows():
        dist = points_m.geometry.distance(h.geometry)
        near_any |= (dist < NEIGHBOR_EXCL_M).to_numpy()

    kept = points[~near_any].copy()
    print(f"Points retirés (rayon {NEIGHBOR_EXCL_M} m autour des {len(harbours)} voisins) : {near_any.sum():,}")
    print(f"Points restants avant DBSCAN : {len(kept):,}")
    return kept


def run_dbscan(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    points_m = points.to_crs(GREEK_GRID)
    coords = np.column_stack([points_m.geometry.x, points_m.geometry.y])

    labels = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(coords)
    out = points.copy()
    out["cluster"] = labels

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"DBSCAN (eps={DBSCAN_EPS_M}m, min_samples={DBSCAN_MIN_SAMPLES}) : {n_clusters} amas, "
          f"{(labels == -1).sum():,} points bruit")
    return out


def select_anchorage_cluster(points: gpd.GeoDataFrame, harbours: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    south_ref_lat = harbours.loc[harbours["Port Name"] == SOUTH_REF_HARBOUR, "geometry"].iloc[0].y

    clustered = points[points["cluster"] != -1]
    stats = (
        clustered.groupby("cluster")
        .agg(n=("cluster", "size"), centroid_lat=("geometry", lambda g: g.y.mean()))
        .sort_values("n", ascending=False)
    )
    print("\nAmas détectés (avant filtre 'au sud') :")
    print(stats.to_string())

    south_clusters = stats[stats["centroid_lat"] < south_ref_lat]
    if south_clusters.empty:
        raise RuntimeError("Aucun amas au sud du point PIRAEUS -- seuils à revoir")

    chosen_id = south_clusters.index[0]
    print(f"\nAmas retenu (au sud de PIRAEUS, lat < {south_ref_lat:.5f}) : cluster {chosen_id}, "
          f"{int(south_clusters.loc[chosen_id, 'n']):,} points")

    return clustered[clustered["cluster"] == chosen_id]


def build_polygon(cluster_points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    points_m = cluster_points.to_crs(GREEK_GRID)
    hull = concave_hull(MultiPoint(list(points_m.geometry)), ratio=CONCAVE_RATIO)
    hull_buffered = hull.buffer(BUFFER_M)

    gdf = gpd.GeoDataFrame(
        {
            "name": ["anchorage_zone_sep2017"],
            "speed_stop_kn": [SPEED_STOP_KN],
            "neighbor_excl_m": [NEIGHBOR_EXCL_M],
            "dbscan_eps_m": [DBSCAN_EPS_M],
            "dbscan_min_samples": [DBSCAN_MIN_SAMPLES],
            "concave_ratio": [CONCAVE_RATIO],
            "buffer_m": [BUFFER_M],
            "n_points": [len(cluster_points)],
        },
        geometry=[hull_buffered],
        crs=GREEK_GRID,
    ).to_crs(WGS84)

    return gdf


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    harbours = gpd.read_file(HARBOURS_SHP)
    print(f"CRS harbours : {harbours.crs} (attendu {WGS84})")

    candidates = load_candidate_points(con)
    con.close()

    candidates = candidates[~candidates.geometry.is_empty]
    cleaned = exclude_neighbours(candidates, harbours)
    clustered = run_dbscan(cleaned)
    anchorage_points = select_anchorage_cluster(clustered, harbours)
    polygon = build_polygon(anchorage_points)

    OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    polygon.to_file(OUT_GEOJSON, driver="GeoJSON")
    print(f"\nPolygone de mouillage écrit -> {OUT_GEOJSON}")
    print(polygon.drop(columns="geometry").to_string(index=False))


if __name__ == "__main__":
    main()
