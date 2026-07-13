"""Ingestion des 12 mois 2018 et des 12 mois 2019 + contrôle de continuité.

Même schéma et même conversion epoch (ms, UTC) -> ts que `ingest.py` (2017) :
la colonne d'horodatage est renommée explicitement en position (`t_epoch_ms`),
ce qui absorbe sans changement de logique la différence d'en-tête constatée
entre les CSV (2017/2019 : `t` ; 2018 : `timestamp` — même sémantique, même
unité, vérifié sur les 24 fichiers). Aucune modification de la logique
d'ingestion ni des seuils : réutilise `ingest.health_check` et
`ingest_year.continuity_report` tels quels.
"""

from pathlib import Path

import duckdb

import ingest
from ingest_year import continuity_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
YEARS = [2018, 2019]


def raw_dir(year: int) -> Path:
    return PROJECT_ROOT / f"unipi_ais_dynamic_{year}"


def ingest_month(con: duckdb.DuckDBPyConnection, month: str, year: int) -> str:
    if month not in MONTHS:
        raise ValueError(f"Mois inconnu: {month!r}. Attendu parmi {MONTHS}")

    csv_path = raw_dir(year) / f"unipi_ais_dynamic_{month}{year}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    table_name = f"ais_dynamic_{month}{year}"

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


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    summary = {}
    for year in YEARS:
        for m in MONTHS:
            csv_path = raw_dir(year) / f"unipi_ais_dynamic_{m}{year}.csv"
            print("=" * 78)
            if not csv_path.exists():
                print(f"MOIS MANQUANT : {csv_path.name} absent -> ignoré")
                summary[(year, m)] = {"status": "manquant"}
                continue

            print(f"Ingestion {m}{year} ...")
            table_name = ingest_month(con, m, year)
            ingest.health_check(con, table_name)
            print("Continuité quotidienne :")
            rep = continuity_report(con, table_name)
            summary[(year, m)] = {"status": "ok", **rep}

    print("=" * 78)
    print("\n--- Récapitulatif ingestion 2018-2019 ---")
    for year in YEARS:
        for m in MONTHS:
            s = summary.get((year, m), {})
            if s.get("status") == "manquant":
                print(f"  {m}{year} : MANQUANT")
            else:
                n_missing = len(s.get("missing", []))
                n_sparse = len(s.get("sparse", []))
                print(f"  {m}{year} : {s.get('days', 0)} jours avec données, "
                      f"{n_missing} vides, {n_sparse} creux")

    con.close()


if __name__ == "__main__":
    main()
