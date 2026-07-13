"""Montée en échelle checkpoint 4 : rejoue la chaîne validée sur 2017+2018+2019,
mois par mois, puis consolide en `escales_cargo_all`.

Aucune modification de la logique de détection ni des seuils : réutilise à
l'identique `filter_cargo`, `geo_prep` et les fonctions de `build_escales`
(mêmes zones mouillage/quai figées, mêmes constantes, même traitement PAR
MOIS puis union que le checkpoint 3 -- mêmes raisons : cohérence bord à bord,
escale à cheval sur une frontière de mois tronquée des deux côtés et écartée).

2017 est retraité ici avec exactement le même code que 2018/2019 (au lieu
d'être copié depuis `escales_cargo_2017`), ce qui sert de preuve de
non-régression directe : la tranche 2017 recalculée doit être bit-à-bit
identique à la table déjà validée au checkpoint 3.
"""

from pathlib import Path

import duckdb
import polars as pl

import build_escales as be
import filter_cargo as fc
import geo_prep as gp
import ingest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "escales_cargo_all.parquet"

MONTHS_2017 = ingest.MONTHS  # ["may", ..., "dec"] -- mois disponibles en 2017
MONTHS_FULL = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
YEAR_MONTHS = [(2017, MONTHS_2017), (2018, MONTHS_FULL), (2019, MONTHS_FULL)]

ESCALES_TABLE = "escales_cargo_all"

FINAL_COLS = [
    "vessel_id", "country", "shiptype",
    "arr_anchorage_ts", "dep_anchorage_ts", "quay_entry_ts",
    "wait_anchorage_h", "wait_total_h", "direct_to_quay", "n_pings", "gap_max_h",
    "year", "month",
]


def process_month(con: duckdb.DuckDBPyConnection, month: str, year: int,
                   cargo_ids: list[str], port) -> tuple[pl.DataFrame, dict]:
    raw_table = f"ais_dynamic_{month}{year}"
    cargo_table = f"ais_dynamic_{month}{year}_cargo"

    fc.build_cargo_table(con, cargo_ids, source_table=raw_table, cargo_table=cargo_table)
    gp.flag_in_port(con, port, cargo_table=cargo_table)

    pdf = be.load_positions_with_zones(con, cargo_table=cargo_table)
    segments = be.build_raw_stop_segments(pdf)
    quay_events = be.build_quay_entry_events(pdf)
    escales, counts = be.build_escales(pdf, segments, quay_events)
    escales = escales.with_columns([
        pl.lit(year).alias("year"),
        pl.lit(month).alias("month"),
    ])
    return escales, counts


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    existing = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables"
    ).fetchall()}

    cargo_ids = fc.load_cargo_vessel_ids()
    port = gp.load_port_polygon()
    static = be.load_static_attrs()

    # Anomalie constatée dans le référentiel statique : 2 vessel_id y ont 2 lignes
    # avec un shiptype différent (ex. 7cddb5b0... : 70 et 188). Un left-join brut
    # duplique alors chaque escale de ce navire. Correction (pas un changement de
    # seuil/logique) : dédupliquer par vessel_id, en gardant la ligne cargo
    # (70-79) quand elle existe -- cohérent avec le critère qui a inclus ce
    # navire dans `cargo_ids` -- sinon la première ligne rencontrée.
    n_static_before = static.height
    static = (
        static
        .with_columns(
            (~((pl.col("shiptype") >= fc.CARGO_CODE_MIN) & (pl.col("shiptype") <= fc.CARGO_CODE_MAX)))
            .alias("_not_cargo_row")
        )
        .sort(["vessel_id", "_not_cargo_row"])
        .unique(subset=["vessel_id"], keep="first")
        .drop("_not_cargo_row")
    )
    n_dropped = n_static_before - static.height
    if n_dropped:
        print(f"\nRéférentiel statique : {n_dropped} ligne(s) en double par vessel_id écartée(s) "
              f"(garde la ligne cargo 70-79 quand elle existe) -> {static.height:,} navires uniques.")

    all_escales = []
    agg_counts: dict[str, int] = {}
    per_year_gardees: dict[int, dict[str, int]] = {}
    per_month_gardees = {}

    for year, months in YEAR_MONTHS:
        per_year_gardees[year] = {"avec_mouillage": 0, "direct_quai": 0}
        for m in months:
            raw_table = f"ais_dynamic_{m}{year}"
            print("=" * 78)
            if raw_table not in existing:
                print(f"{m}{year} : table brute absente (mois non ingéré) -> ignoré")
                continue
            print(f"--- Traitement {m}{year} ---")
            escales, counts = process_month(con, m, year, cargo_ids, port)
            all_escales.append(escales)
            for k, v in counts.items():
                agg_counts[k] = agg_counts.get(k, 0) + v
            per_month_gardees[(year, m)] = {
                "avec_mouillage": counts["escales_gardees_avec_mouillage"],
                "direct_quai": counts["direct_au_quai_gardees"],
            }
            per_year_gardees[year]["avec_mouillage"] += counts["escales_gardees_avec_mouillage"]
            per_year_gardees[year]["direct_quai"] += counts["direct_au_quai_gardees"]

    consolidated = pl.concat(all_escales, how="vertical")
    consolidated = consolidated.join(static, on="vessel_id", how="left")
    consolidated = consolidated.select(FINAL_COLS).sort(["year", "month", "vessel_id", "quay_entry_ts"])

    be.print_summary(agg_counts, len(consolidated))

    print("\n--- Escales GARDÉES par mois ---")
    print(f"  {'annee':<6} {'mois':<6} {'avec_mouillage':>15} {'direct_quai':>12}")
    for year, months in YEAR_MONTHS:
        for m in months:
            if (year, m) in per_month_gardees:
                g = per_month_gardees[(year, m)]
                print(f"  {year:<6} {m:<6} {g['avec_mouillage']:>15,} {g['direct_quai']:>12,}")

    print("\n--- Escales GARDÉES par année ---")
    total_wait = 0
    total_direct = 0
    for year, _ in YEAR_MONTHS:
        g = per_year_gardees[year]
        total_wait += g["avec_mouillage"]
        total_direct += g["direct_quai"]
        print(f"  {year} : {g['avec_mouillage']:>4} avec mouillage, {g['direct_quai']:>5,} direct au quai, "
              f"{g['avec_mouillage'] + g['direct_quai']:>5,} total")
    print(f"  TOTAL 2017-2019 : {total_wait:,} avec mouillage, {total_direct:,} direct au quai, "
          f"{total_wait + total_direct:,} total")

    with_wait = consolidated.filter(~pl.col("direct_to_quay"))
    print(f"\nEscales avec attente observée (2017-2019) : {len(with_wait):,}")
    if len(with_wait) > 0:
        q = with_wait.select([
            pl.col("wait_anchorage_h").min().alias("min"),
            pl.col("wait_anchorage_h").quantile(0.25).alias("q25"),
            pl.col("wait_anchorage_h").median().alias("median"),
            pl.col("wait_anchorage_h").quantile(0.75).alias("q75"),
            pl.col("wait_anchorage_h").quantile(0.90).alias("q90"),
            pl.col("wait_anchorage_h").max().alias("max"),
        ]).row(0, named=True)
        print(f"  wait_anchorage_h : min={q['min']:.1f} q25={q['q25']:.1f} "
              f"median={q['median']:.1f} q75={q['q75']:.1f} q90={q['q90']:.1f} max={q['max']:.1f}")

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    consolidated.write_parquet(OUT_PARQUET)
    con.register("escales_all_tmp", consolidated.to_pandas())
    con.execute(f"CREATE OR REPLACE TABLE {ESCALES_TABLE} AS SELECT * FROM escales_all_tmp")
    con.unregister("escales_all_tmp")

    print(f"\nTable consolidée écrite -> DuckDB.{ESCALES_TABLE} et {OUT_PARQUET}")

    # --- Vérification de non-régression : tranche 2017 vs escales_cargo_2017 ---
    print("\n" + "=" * 78)
    print("Vérification non-régression 2017 (escales_cargo_all[year=2017] vs escales_cargo_2017)")
    cols_2017 = [c for c in FINAL_COLS if c != "year"]
    cols_sql = ", ".join(cols_2017)
    pilot = con.execute(
        f"SELECT {cols_sql} FROM escales_cargo_2017 ORDER BY month, vessel_id, quay_entry_ts"
    ).fetch_df()
    all_2017 = con.execute(
        f"SELECT {cols_sql} FROM {ESCALES_TABLE} WHERE year = 2017 ORDER BY month, vessel_id, quay_entry_ts"
    ).fetch_df()
    print(f"  escales_cargo_2017            : {len(pilot):,} lignes")
    print(f"  escales_cargo_all[year=2017]  : {len(all_2017):,} lignes")
    identical = pilot.reset_index(drop=True).equals(all_2017.reset_index(drop=True))
    if identical:
        print("  OK : tranche 2017 IDENTIQUE à escales_cargo_2017 (aucune régression).")
    else:
        print("  ECHEC : différence détectée entre la tranche 2017 et escales_cargo_2017.")
        if len(pilot) != len(all_2017):
            print(f"    Nombre de lignes différent : {len(pilot)} vs {len(all_2017)}")
        else:
            neq = (pilot.reset_index(drop=True) != all_2017.reset_index(drop=True))
            print("    Colonnes divergentes :", [c for c in cols_2017 if neq[c].any()])

    con.close()


if __name__ == "__main__":
    main()
