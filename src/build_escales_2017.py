"""Montée en échelle CP2 : rejoue la chaîne validée sur les 8 mois 2017, mois
par mois, puis consolide en `escales_cargo_2017`.

Aucune modification de la logique de détection ni des seuils : réutilise à
l'identique `filter_cargo`, `geo_prep` et les fonctions de `build_escales`
(mêmes zones mouillage/quai figées, mêmes constantes). Seule la table source
change d'un mois à l'autre.

--- Décision de conception : traitement PAR MOIS puis union ----------------

Chaque mois est traité indépendamment (comme le mois pilote), puis les
tables d'escales par mois sont concaténées. Ce choix est imposé par
l'exigence de cohérence : ainsi la tranche « septembre » de la table
annuelle est identique, ligne pour ligne, au mois pilote `escales_cargo_sep2017`
(vérifié par `check_september_consistency`). Un flux annuel continu aurait
au contraire redéfini le premier/dernier ping de chaque navire à l'échelle
de l'année, changeant les bords (troncatures) de septembre.

Conséquence assumée : une escale à cheval sur une frontière de mois est
tronquée de chaque côté (droite au mois N, gauche au mois N+1) et écartée
des deux côtés (comptée). C'est le choix conservateur sans fuite ; il est
sans grand coût réel car le dataset présente déjà des trous de plusieurs
jours à chaque fin de mois (cf. contrôle de continuité).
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
OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "escales_cargo_2017.parquet"

MONTHS = ingest.MONTHS
ESCALES_TABLE = "escales_cargo_2017"


def process_month(con: duckdb.DuckDBPyConnection, month: str, cargo_ids: list[str],
                  port) -> tuple[pl.DataFrame, dict]:
    raw_table = f"ais_dynamic_{month}2017"
    cargo_table = f"ais_dynamic_{month}2017_cargo"

    # Chaîne identique au mois pilote, seule la table varie.
    fc.build_cargo_table(con, cargo_ids, source_table=raw_table, cargo_table=cargo_table)
    gp.flag_in_port(con, port, cargo_table=cargo_table)

    pdf = be.load_positions_with_zones(con, cargo_table=cargo_table)
    segments = be.build_raw_stop_segments(pdf)
    quay_events = be.build_quay_entry_events(pdf)
    escales, counts = be.build_escales(pdf, segments, quay_events)
    escales = escales.with_columns(pl.lit(month).alias("month"))
    return escales, counts


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    existing = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables"
    ).fetchall()}

    cargo_ids = fc.load_cargo_vessel_ids()
    port = gp.load_port_polygon()
    static = be.load_static_attrs()

    all_escales = []
    agg_counts: dict[str, int] = {}
    per_month_gardees = {}

    for m in MONTHS:
        raw_table = f"ais_dynamic_{m}2017"
        print("=" * 78)
        if raw_table not in existing:
            print(f"{m}2017 : table brute absente (mois non ingéré) -> ignoré")
            continue
        print(f"--- Traitement {m}2017 ---")
        escales, counts = process_month(con, m, cargo_ids, port)
        all_escales.append(escales)
        for k, v in counts.items():
            agg_counts[k] = agg_counts.get(k, 0) + v
        per_month_gardees[m] = {
            "avec_mouillage": counts["escales_gardees_avec_mouillage"],
            "direct_quai": counts["direct_au_quai_gardees"],
        }

    consolidated = pl.concat(all_escales, how="vertical")
    consolidated = consolidated.join(static, on="vessel_id", how="left")
    consolidated = consolidated.select([
        "vessel_id", "country", "shiptype",
        "arr_anchorage_ts", "dep_anchorage_ts", "quay_entry_ts",
        "wait_anchorage_h", "wait_total_h", "direct_to_quay", "n_pings", "gap_max_h",
        "month",
    ]).sort(["month", "vessel_id", "quay_entry_ts"])

    be.print_summary(agg_counts, len(consolidated))

    print("\n--- Escales GARDÉES par mois ---")
    print(f"  {'mois':<6} {'avec_mouillage':>15} {'direct_quai':>12}")
    for m in MONTHS:
        if m in per_month_gardees:
            g = per_month_gardees[m]
            print(f"  {m:<6} {g['avec_mouillage']:>15,} {g['direct_quai']:>12,}")

    with_wait = consolidated.filter(~pl.col("direct_to_quay"))
    print(f"\nEscales avec attente observée (année) : {len(with_wait):,} "
          f"(vs 12 pour septembre seul au mois pilote)")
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
    con.register("escales_2017_tmp", consolidated.to_pandas())
    con.execute(f"CREATE OR REPLACE TABLE {ESCALES_TABLE} AS SELECT * FROM escales_2017_tmp")
    con.unregister("escales_2017_tmp")

    print(f"\nTable consolidée écrite -> DuckDB.{ESCALES_TABLE} et {OUT_PARQUET}")
    con.close()


if __name__ == "__main__":
    main()
