"""Filtre les positions AIS de septembre 2017 sur les navires cargo.

Croise `ais_dynamic_sep2017` avec le static (`unipi_ais_static.csv`) sur
`vessel_id`, ne garde que les codes AIS 70-79 (cargo, cf.
ais_static/ais_static/ais_codes_descriptions.csv), et écrit le résultat
dans une nouvelle table DuckDB `ais_dynamic_sep2017_cargo`.
"""

from pathlib import Path

import duckdb
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
STATIC_CSV = PROJECT_ROOT / "ais_static" / "ais_static" / "unipi_ais_static.csv"

SOURCE_TABLE = "ais_dynamic_sep2017"
CARGO_TABLE = "ais_dynamic_sep2017_cargo"

CARGO_CODE_MIN = 70
CARGO_CODE_MAX = 79


def load_cargo_vessel_ids() -> list[str]:
    static = pl.read_csv(STATIC_CSV)
    n_total = static.height
    n_null = static.filter(pl.col("shiptype").is_null()).height

    cargo = static.filter(
        (pl.col("shiptype") >= CARGO_CODE_MIN) & (pl.col("shiptype") <= CARGO_CODE_MAX)
    )

    print(f"Navires au static           : {n_total:,}")
    print(f"  dont shiptype nul (exclus): {n_null:,}")
    print(f"  dont cargo ({CARGO_CODE_MIN}-{CARGO_CODE_MAX})     : {cargo.height:,}")

    return cargo["vessel_id"].to_list()


def build_cargo_table(
    con: duckdb.DuckDBPyConnection,
    vessel_ids: list[str],
    source_table: str = SOURCE_TABLE,
    cargo_table: str = CARGO_TABLE,
) -> None:
    con.execute("CREATE OR REPLACE TEMP TABLE cargo_ids(vessel_id VARCHAR)")
    con.executemany("INSERT INTO cargo_ids VALUES (?)", [(v,) for v in vessel_ids])

    con.execute(f"""
        CREATE OR REPLACE TABLE {cargo_table} AS
        SELECT d.*
        FROM {source_table} d
        JOIN cargo_ids c USING (vessel_id)
    """)


def health_check(con: duckdb.DuckDBPyConnection) -> None:
    n_rows_total, n_vessels_total = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT vessel_id) FROM {SOURCE_TABLE}"
    ).fetchone()
    n_rows_cargo, n_vessels_cargo = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT vessel_id) FROM {CARGO_TABLE}"
    ).fetchone()

    print()
    print(f"Table source ({SOURCE_TABLE}) : {n_rows_total:,} lignes, {n_vessels_total:,} navires")
    print(f"Table cargo ({CARGO_TABLE})   : {n_rows_cargo:,} lignes, {n_vessels_cargo:,} navires")


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    vessel_ids = load_cargo_vessel_ids()
    build_cargo_table(con, vessel_ids)
    health_check(con)

    con.close()


if __name__ == "__main__":
    main()
