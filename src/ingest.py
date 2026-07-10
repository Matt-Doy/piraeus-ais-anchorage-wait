"""Ingestion d'un mois de positions AIS cinématiques 2017 dans DuckDB.

DuckDB lit le CSV directement depuis le disque (out-of-core) : le fichier
n'est jamais chargé intégralement en mémoire Python.
"""

import argparse
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DYNAMIC_DIR = PROJECT_ROOT / "unipi_ais_dynamic_2017"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"

MONTHS = ["may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def ingest_month(con: duckdb.DuckDBPyConnection, month: str) -> str:
    if month not in MONTHS:
        raise ValueError(f"Mois inconnu: {month!r}. Attendu parmi {MONTHS}")

    csv_path = RAW_DYNAMIC_DIR / f"unipi_ais_dynamic_{month}2017.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    table_name = f"ais_dynamic_{month}2017"

    # Le epoch AIS est en UTC. On fixe explicitement le fuseau de session à UTC
    # pour que `ts` reste non ambigu (sinon DuckDB affiche dans le fuseau système
    # détecté par pytz, qui n'a aucune raison de correspondre à Athènes/Pirée).
    con.execute("SET TimeZone = 'UTC'")

    con.execute(f"""
        CREATE OR REPLACE TABLE {table_name} AS
        SELECT
            t AS t_epoch_ms,
            to_timestamp(t / 1000.0) AS ts,
            vessel_id,
            lon,
            lat,
            heading,
            speed,
            course
        FROM read_csv(
            '{csv_path.as_posix()}',
            columns = {{
                't': 'BIGINT',
                'vessel_id': 'VARCHAR',
                'lon': 'DOUBLE',
                'lat': 'DOUBLE',
                'heading': 'DOUBLE',
                'speed': 'DOUBLE',
                'course': 'DOUBLE'
            }},
            header = true
        )
    """)
    return table_name


def health_check(con: duckdb.DuckDBPyConnection, table_name: str) -> None:
    row = con.execute(f"""
        SELECT
            COUNT(*)                       AS n_rows,
            MIN(ts)                        AS ts_min,
            MAX(ts)                        AS ts_max,
            MIN(lon)                       AS lon_min,
            MAX(lon)                       AS lon_max,
            MIN(lat)                       AS lat_min,
            MAX(lat)                       AS lat_max,
            COUNT(DISTINCT vessel_id)      AS n_vessels
        FROM {table_name}
    """).fetchone()

    (n_rows, ts_min, ts_max, lon_min, lon_max, lat_min, lat_max, n_vessels) = row

    print(f"Table               : {table_name}")
    print(f"Lignes              : {n_rows:,}")
    print(f"Plage temporelle    : {ts_min}  ->  {ts_max}")
    print(f"Emprise longitude   : [{lon_min:.4f}, {lon_max:.4f}]")
    print(f"Emprise latitude    : [{lat_min:.4f}, {lat_max:.4f}]")
    print(f"Navires distincts   : {n_vessels:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("month", choices=MONTHS, help="Mois à ingérer, ex: jul")
    args = parser.parse_args()

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    table_name = ingest_month(con, args.month)
    health_check(con, table_name)

    con.close()


if __name__ == "__main__":
    main()
