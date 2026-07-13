"""Checkpoint 5, étape 0 : couche unifiée des pings cargo (32 mois, 2017-2019).

Les tables mensuelles `ais_dynamic_<mois><année>_cargo` ne portent pas les
drapeaux `in_anchorage`/`in_quay` (seul `in_port` est persisté, cf.
`geo_prep.py`). Les features de congestion et de fiabilité du jeu de
modélisation doivent voir TOUS les mois à la fois -- une escale en tout début
de mois doit pouvoir regarder en arrière dans le mois précédent pour son
lookback 24h/48h, ce que ne permet pas le traitement par mois utilisé pour la
détection d'escales (CP3/CP4, où la coupure mensuelle est un choix délibéré).

Traité mois par mois (mémoire bornée, même style que `build_escales_all.py`),
puis consolidé en une seule table triée `cargo_pings_all`, source unique des
étapes suivantes (features de congestion + fiabilité).
"""

from pathlib import Path

import duckdb
import geopandas as gpd
import polars as pl

import ingest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
ANCHORAGE_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"
QUAY_GEOJSON = PROJECT_ROOT / "data" / "interim" / "quay_zone.geojson"
OUT_PARQUET = PROJECT_ROOT / "data" / "interim" / "cargo_pings_all.parquet"

PINGS_TABLE = "cargo_pings_all"

MONTHS_2017 = ingest.MONTHS  # ["may", ..., "dec"]
MONTHS_FULL = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
YEAR_MONTHS = [(2017, MONTHS_2017), (2018, MONTHS_FULL), (2019, MONTHS_FULL)]

WGS84 = "EPSG:4326"


def load_zones():
    anchorage = gpd.read_file(ANCHORAGE_GEOJSON).to_crs(WGS84).geometry.union_all()
    quay = gpd.read_file(QUAY_GEOJSON).to_crs(WGS84).geometry.union_all()
    return anchorage, quay


def build_cargo_pings_all(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    con.execute("SET TimeZone = 'UTC'")
    existing = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables"
    ).fetchall()}
    anchorage, quay = load_zones()

    frames = []
    for year, months in YEAR_MONTHS:
        for m in months:
            cargo_table = f"ais_dynamic_{m}{year}_cargo"
            if cargo_table not in existing:
                continue
            df = con.execute(f"""
                SELECT ts, vessel_id, lon, lat, speed
                FROM {cargo_table}
            """).fetch_df()
            if len(df) == 0:
                continue
            g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=WGS84)
            df["in_anchorage"] = g.within(anchorage)
            df["in_quay"] = g.within(quay)
            frames.append(pl.from_pandas(df.drop(columns=["lon", "lat"])))
            print(f"  {cargo_table:<28} {len(df):>9,} pings")

    pings = pl.concat(frames, how="vertical").sort(["vessel_id", "ts"])
    return pings


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    print("Construction de la couche unifiée des pings cargo (32 mois, 2017-2019)...")
    pings = build_cargo_pings_all(con)

    print(f"\nTotal pings cargo unifiés : {len(pings):,} ({pings['vessel_id'].n_unique():,} navires)")
    print(f"  dans la zone de mouillage : {pings['in_anchorage'].sum():,}")
    print(f"  dans la zone de quai      : {pings['in_quay'].sum():,}")
    print(f"  plage temporelle          : {pings['ts'].min()} -> {pings['ts'].max()}")

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pings.write_parquet(OUT_PARQUET)
    con.register("pings_tmp", pings.to_pandas())
    con.execute(f"CREATE OR REPLACE TABLE {PINGS_TABLE} AS SELECT * FROM pings_tmp")
    con.unregister("pings_tmp")
    con.close()

    print(f"\nTable écrite -> DuckDB.{PINGS_TABLE} et {OUT_PARQUET}")


if __name__ == "__main__":
    main()
