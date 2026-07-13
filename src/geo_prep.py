"""Marque chaque position cargo comme dans le port ou hors du port.

Charge le polygone `geodata/piraeus_port/piraeus_port.shp`, vérifie
explicitement son CRS par rapport aux positions AIS (WGS84 lon/lat), et
réécrit la table cargo avec une colonne booléenne `in_port` (jointure
spatiale point-dans-polygone via GeoPandas/Shapely).
"""

from pathlib import Path

import duckdb
import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
PORT_SHP = PROJECT_ROOT / "geodata" / "piraeus_port" / "piraeus_port.shp"

CARGO_TABLE = "ais_dynamic_sep2017_cargo"

AIS_CRS = "EPSG:4326"  # WGS84 lon/lat, cf. schéma des données dans CLAUDE.md


def load_port_polygon() -> gpd.GeoDataFrame:
    port = gpd.read_file(PORT_SHP)

    print(f"Polygone port : {len(port)} géométrie(s), type {port.geom_type.unique().tolist()}")
    print(f"CRS port      : {port.crs}")
    print(f"CRS AIS       : {AIS_CRS}")

    if port.crs is None:
        raise ValueError(f"CRS absent sur {PORT_SHP}, impossible de garantir l'alignement")

    if str(port.crs) != AIS_CRS:
        print(f"CRS différent de l'AIS ({port.crs} != {AIS_CRS}) -> reprojection vers {AIS_CRS}")
        port = port.to_crs(AIS_CRS)
    else:
        print("CRS déjà aligné sur l'AIS, aucune reprojection nécessaire")

    return port


def flag_in_port(
    con: duckdb.DuckDBPyConnection,
    port: gpd.GeoDataFrame,
    cargo_table: str = CARGO_TABLE,
) -> None:
    df = con.execute(f"SELECT * FROM {cargo_table}").fetch_df()

    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs=AIS_CRS,
    )

    port_union = port.union_all()
    df["in_port"] = points.within(port_union)

    con.register("cargo_with_flag", df)
    con.execute(f"CREATE OR REPLACE TABLE {cargo_table} AS SELECT * FROM cargo_with_flag")
    con.unregister("cargo_with_flag")


def health_check(con: duckdb.DuckDBPyConnection) -> None:
    n_in, n_out, n_total = con.execute(f"""
        SELECT
            SUM(in_port::INT),
            SUM((NOT in_port)::INT),
            COUNT(*)
        FROM {CARGO_TABLE}
    """).fetchone()

    print()
    print(f"Positions dans le port : {n_in:,} ({n_in / n_total:.1%})")
    print(f"Positions hors du port : {n_out:,} ({n_out / n_total:.1%})")
    print(f"Total                  : {n_total:,}")


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    port = load_port_polygon()
    flag_in_port(con, port)
    health_check(con)

    con.close()


if __name__ == "__main__":
    main()
