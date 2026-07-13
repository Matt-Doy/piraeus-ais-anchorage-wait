"""Ingestion des 8 mois 2017 disponibles + contrôle de continuité quotidien.

Rejoue `ingest.ingest_month` (même schéma, même conversion epoch->UTC) sur
tous les mois du dataset (mai à décembre 2017), puis affiche, pour chaque
mois, le nombre de lignes par jour et repère les jours vides ou creux.

Aucun traitement spécial des trous ici : ils sont seulement signalés. Ils
seront absorbés en aval par le seuil de trou douteux existant
(`SUSPECT_GAP_H`) de `build_escales.py`, conformément à la consigne.
"""

from pathlib import Path

import duckdb

import ingest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"

MONTHS = ingest.MONTHS  # ["may","jun","jul","aug","sep","oct","nov","dec"]

# Seuil d'alerte "jour creux" : purement descriptif (signalement), n'altère
# aucune détection. Un jour sous ce nombre de lignes est marqué comme trou
# potentiel de signal (cf. 13/09 = 959 lignes au mois pilote).
SPARSE_DAY_ROWS = 10_000


def continuity_report(con: duckdb.DuckDBPyConnection, table_name: str) -> dict:
    con.execute("SET TimeZone = 'UTC'")
    daily = con.execute(f"""
        SELECT CAST(ts AS DATE) AS d, COUNT(*) AS n
        FROM {table_name}
        GROUP BY d ORDER BY d
    """).fetchall()

    if not daily:
        print("  (aucune donnée)")
        return {"days": 0, "sparse": [], "span": None}

    first_day, last_day = daily[0][0], daily[-1][0]
    present = {d: n for d, n in daily}
    span_days = (last_day - first_day).days + 1

    print(f"  Plage : {first_day} -> {last_day} ({span_days} jours calendaires, "
          f"{len(daily)} jours avec données)")

    sparse = []
    # jours calendaires manquants dans la plage observée
    missing = []
    for i in range(span_days):
        from datetime import timedelta
        day = first_day + timedelta(days=i)
        n = present.get(day, 0)
        if n == 0:
            missing.append(day)
        elif n < SPARSE_DAY_ROWS:
            sparse.append((day, n))

    if missing:
        print(f"  Jours VIDES dans la plage ({len(missing)}) : "
              f"{', '.join(str(d) for d in missing)}")
    if sparse:
        print(f"  Jours CREUX (< {SPARSE_DAY_ROWS:,} lignes) ({len(sparse)}) : "
              f"{', '.join(f'{d} ({n:,})' for d, n in sparse)}")
    if not missing and not sparse:
        print(f"  Aucun jour vide ni creux (< {SPARSE_DAY_ROWS:,} lignes) dans la plage observée.")

    return {"days": len(daily), "sparse": sparse, "missing": missing, "span": (first_day, last_day)}


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    summary = {}
    for m in MONTHS:
        csv_path = ingest.RAW_DYNAMIC_DIR / f"unipi_ais_dynamic_{m}2017.csv"
        print("=" * 78)
        if not csv_path.exists():
            print(f"MOIS MANQUANT : {csv_path.name} absent -> ignoré")
            summary[m] = {"status": "manquant"}
            continue

        print(f"Ingestion {m}2017 ...")
        table_name = ingest.ingest_month(con, m)
        ingest.health_check(con, table_name)
        print("Continuité quotidienne :")
        rep = continuity_report(con, table_name)
        summary[m] = {"status": "ok", **rep}

    print("=" * 78)
    print("\n--- Récapitulatif ingestion 2017 ---")
    for m in MONTHS:
        s = summary.get(m, {})
        if s.get("status") == "manquant":
            print(f"  {m}2017 : MANQUANT")
        else:
            n_missing = len(s.get("missing", []))
            n_sparse = len(s.get("sparse", []))
            print(f"  {m}2017 : {s.get('days', 0)} jours avec données, "
                  f"{n_missing} vides, {n_sparse} creux")

    con.close()


if __name__ == "__main__":
    main()
