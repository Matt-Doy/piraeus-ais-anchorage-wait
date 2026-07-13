"""Construit la table des escales cargo (checkpoint 2) : détection des arrêts,
appariement mouillage -> quai, temps d'attente.

Aucune boîte noire : tous les seuils sont des constantes ci-dessous, chaque
catégorie d'escale gardée/écartée est comptée et imprimée. Aucune fuite
temporelle : l'appariement mouillage -> quai ne regarde que vers le futur.

--- Mécanique de détection (justification des deux seuils de trou) --------

Deux seuils jouent des rôles distincts et volontairement différents :

1. `MERGE_GAP_H` (tolérance de "même endroit") : sur la sous-séquence des
   pings à l'arrêt d'un navire (speed < SPEED_STOP_KN), deux pings arrêtés
   séparés de moins de MERGE_GAP_H sont considérés comme le même arrêt
   continu ("segment brut"). Au-delà, nouveau segment. q99 des écarts entre
   pings consécutifs = 12 min (cf. CLAUDE.md) ; 1 h laisse une marge large
   pour le bruit AIS normal sans fusionner des arrêts réellement distincts.
   Par construction, l'écart interne maximal d'un segment brut est donc
   toujours <= MERGE_GAP_H.

2. `SUSPECT_GAP_H` (tolérance de "réapparition ambiguë") : une escale au
   mouillage peut être formée en chaînant plusieurs segments bruts
   consécutifs du même navire, classés majoritairement "mouillage", tant que
   l'écart entre la fin d'un segment et le début du suivant est <=
   SUSPECT_GAP_H. Au-delà de SUSPECT_GAP_H, on ne peut plus distinguer une
   vraie disparition-réapparition AIS (navire resté sur place, signal coupé)
   d'un départ suivi d'un retour (nouvelle escale). Conformément à la
   consigne, on ne tranche pas au hasard : le segment qui suit un tel trou
   est marqué douteux et écarté (ni fusionné, ni compté comme nouvelle
   arrivée). Le trou connu du 13/09 (jour creux, 959 lignes sur l'ensemble
   du dataset) est couvert par cette règle.

`gap_max_h`, rapporté dans la table finale, est le plus grand écart utilisé
pour former l'escale (interne à un segment, ou entre segments chaînés) :
toujours <= SUSPECT_GAP_H par construction, informatif sur la confiance à
accorder à la continuité de l'escale.

--- Appariement mouillage -> quai : délai maximal (MAX_MATCH_GAP_H) --------

Première version : on appariait chaque départ de mouillage avec la
PROCHAINE entrée au quai dans le temps, sans limite. Constat sur les
données : nette césure entre un transit anchorage->quai < 3.7 h (17 cas,
plausible : quelques km à parcourir) et des délais de 9.2 h à 456 h (11 cas)
-- un navire qui quitte le mouillage, repart faire autre chose, puis
touche le quai des jours plus tard n'est manifestement pas le même
événement. Un délai maximal `MAX_MATCH_GAP_H` (6h, dans ce creux) est donc
appliqué : au-delà, l'entrée au quai n'est pas retenue comme liée à ce
départ de mouillage -- l'escale devient "incomplète" (pas de quai observé
dans le délai crédible), écartée et comptée.
"""

from pathlib import Path

import duckdb
import geopandas as gpd
import polars as pl

import anchorage as anch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
STATIC_CSV = PROJECT_ROOT / "ais_static" / "ais_static" / "unipi_ais_static.csv"
ANCHORAGE_GEOJSON = PROJECT_ROOT / "data" / "interim" / "anchorage_zone.geojson"
QUAY_GEOJSON = PROJECT_ROOT / "data" / "interim" / "quay_zone.geojson"
OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "escales_cargo_sep2017.parquet"

CARGO_TABLE = anch.CARGO_TABLE
ESCALES_TABLE = "escales_cargo_sep2017"

# --- Seuils explicites (modifiables) ----------------------------------------
SPEED_STOP_KN = anch.SPEED_STOP_KN   # 0.5 kn, cohérent avec CP1
MIN_STOP_MIN = 30                     # durée min d'un arrêt pour compter comme attente réelle
MERGE_GAP_H = 1.0                     # tolérance "même endroit" (segment brut)
SUSPECT_GAP_H = 6.0                   # tolérance "réapparition ambiguë" (chaînage d'escale)
MAX_MATCH_GAP_H = 6.0                 # délai max toléré entre départ du mouillage et entrée au
                                       # quai pour les considérer liés (cf. docstring appariement) ;
                                       # même valeur que SUSPECT_GAP_H par choix de simplicité,
                                       # tombe dans le creux net observé sur les données (3.7h/9.2h)


def load_positions_with_zones(con: duckdb.DuckDBPyConnection, cargo_table: str = CARGO_TABLE) -> pl.DataFrame:
    df = con.execute(f"""
        SELECT vessel_id, ts, lon, lat, speed
        FROM {cargo_table}
        ORDER BY vessel_id, ts
    """).fetch_df()

    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
    anchorage = gpd.read_file(ANCHORAGE_GEOJSON).to_crs("EPSG:4326").geometry.union_all()
    quay = gpd.read_file(QUAY_GEOJSON).to_crs("EPSG:4326").geometry.union_all()
    df["in_anchorage"] = g.within(anchorage)
    df["in_quay"] = g.within(quay)

    print(f"Positions cargo chargées : {len(df):,} ({df.vessel_id.nunique()} navires)")
    print(f"  dans la zone de mouillage : {df.in_anchorage.sum():,}")
    print(f"  dans la zone de quai      : {df.in_quay.sum():,}")

    return pl.from_pandas(df.drop(columns=["lon", "lat"]))


def load_static_attrs() -> pl.DataFrame:
    return pl.read_csv(STATIC_CSV)


def build_raw_stop_segments(pdf: pl.DataFrame) -> pl.DataFrame:
    """Segments bruts : pings arrêtés consécutifs, écart <= MERGE_GAP_H."""
    stopped = pdf.filter(pl.col("speed") < SPEED_STOP_KN).sort(["vessel_id", "ts"])
    stopped = stopped.with_columns(
        pl.col("ts").shift(1).over("vessel_id").alias("prev_ts")
    ).with_columns(
        ((pl.col("ts") - pl.col("prev_ts")).dt.total_seconds() / 3600.0).alias("dt_h")
    ).with_columns(
        (pl.col("prev_ts").is_null() | (pl.col("dt_h") > MERGE_GAP_H)).alias("is_new_segment")
    ).with_columns(
        pl.col("is_new_segment").cum_sum().over("vessel_id").alias("segment_id")
    )

    segments = (
        stopped.group_by(["vessel_id", "segment_id"])
        .agg([
            pl.col("ts").min().alias("arr"),
            pl.col("ts").max().alias("dep"),
            pl.len().alias("n_pings"),
            pl.col("in_anchorage").mean().alias("share_anchorage"),
            pl.col("in_quay").mean().alias("share_quay"),
            pl.col("dt_h").max().alias("internal_gap_max_h"),
        ])
        .sort(["vessel_id", "arr"])
    )
    segments = segments.with_columns(
        ((pl.col("dep") - pl.col("arr")).dt.total_seconds() / 60.0).alias("duration_min")
    )
    print(f"\nSegments bruts d'arrêt (speed<{SPEED_STOP_KN}, écart<={MERGE_GAP_H}h) : {len(segments):,}")
    return segments


def build_quay_entry_events(pdf: pl.DataFrame) -> pl.DataFrame:
    """Première position de chaque présence dans la zone de quai.

    Une simple transition faux->vrai est trop sensible au bruit GPS : un
    navire quasi immobile juste à la frontière du polygone peut y entrer et
    en sortir des dizaines de fois (constaté : un navire, 102 transitions,
    alors qu'il s'agit d'un seul arrêt). On regroupe donc les positions
    "dans le quai" comme des segments bruts (même tolérance MERGE_GAP_H que
    les arrêts au mouillage, sur la sous-séquence in_quay=True, en ignorant
    les éventuels pings hors-zone intercalés) et on ne garde que le premier
    ping de chaque segment comme horodatage d'entrée.
    """
    in_quay_pings = pdf.filter(pl.col("in_quay")).sort(["vessel_id", "ts"])
    in_quay_pings = in_quay_pings.with_columns(
        pl.col("ts").shift(1).over("vessel_id").alias("prev_ts")
    ).with_columns(
        ((pl.col("ts") - pl.col("prev_ts")).dt.total_seconds() / 3600.0).alias("dt_h")
    ).with_columns(
        (pl.col("prev_ts").is_null() | (pl.col("dt_h") > MERGE_GAP_H)).alias("is_new_segment")
    ).with_columns(
        pl.col("is_new_segment").cum_sum().over("vessel_id").alias("segment_id")
    )

    events = (
        in_quay_pings.group_by(["vessel_id", "segment_id"])
        .agg(pl.col("ts").min().alias("quay_entry_ts"))
        .drop("segment_id")
        .sort(["vessel_id", "quay_entry_ts"])
    )

    naive = pdf.sort(["vessel_id", "ts"]).with_columns(
        pl.col("in_quay").shift(1).over("vessel_id").alias("prev_in_quay")
    )
    n_naive_transitions = naive.filter(
        pl.col("in_quay") & (pl.col("prev_in_quay").is_null() | (~pl.col("prev_in_quay")))
    ).height

    print(f"Événements d'entrée au quai (segments in_quay, écart<={MERGE_GAP_H}h) : {len(events):,} "
          f"(vs {n_naive_transitions:,} franchissements bruts de frontière avant regroupement -- "
          "le bruit GPS en bordure de zone gonflait ce chiffre)")
    return events


def build_escales(pdf: pl.DataFrame, segments: pl.DataFrame, quay_events: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    counts = {
        "segments_bruts": len(segments),
        "bruit_duree_min": 0,
        "anchorage_segments_qualifies": 0,
        "quai_segments_qualifies": 0,
        "hors_zone_segments_qualifies": 0,
        "escales_douteuses_ecartees": 0,
        "tronquee_bord_gauche": 0,
        "incomplete_sans_quai": 0,
        "dont_tronquee_bord_droit": 0,
        "escales_gardees_avec_mouillage": 0,
        "direct_au_quai_gardees": 0,
        "quay_entry_ambigue_ecartee": 0,
    }

    qualified = segments.filter(pl.col("duration_min") >= MIN_STOP_MIN)
    counts["bruit_duree_min"] = len(segments) - len(qualified)

    anchorage_segs = qualified.filter(pl.col("share_anchorage") > 0.5).sort(["vessel_id", "arr"])
    counts["anchorage_segments_qualifies"] = len(anchorage_segs)
    counts["quai_segments_qualifies"] = qualified.filter(pl.col("share_quay") > 0.5).height
    counts["hors_zone_segments_qualifies"] = (
        len(qualified) - counts["anchorage_segments_qualifies"] - counts["quai_segments_qualifies"]
    )

    vessel_bounds = pdf.group_by("vessel_id").agg([
        pl.col("ts").min().alias("vessel_first_ts"),
        pl.col("ts").max().alias("vessel_last_ts"),
    ])
    first_ts_map = dict(zip(vessel_bounds["vessel_id"], vessel_bounds["vessel_first_ts"]))
    last_ts_map = dict(zip(vessel_bounds["vessel_id"], vessel_bounds["vessel_last_ts"]))

    # première STOP (pas simple survol) en zone de mouillage par navire, pour direct_to_quay :
    # un passage en croisière à travers le polygone (approche du port) ne compte pas comme mouillage.
    first_anchorage_stop = (
        segments.filter(pl.col("share_anchorage") > 0.5)
        .group_by("vessel_id").agg(pl.col("arr").min().alias("first_anchorage_stop_ts"))
    )
    first_anchorage_map = dict(zip(first_anchorage_stop["vessel_id"], first_anchorage_stop["first_anchorage_stop_ts"]))

    rows = []
    quay_by_vessel: dict[str, list] = {}
    for vid, ts in zip(quay_events["vessel_id"], quay_events["quay_entry_ts"]):
        quay_by_vessel.setdefault(vid, []).append(ts)

    segs_by_vessel: dict[str, list] = {}
    for r in anchorage_segs.iter_rows(named=True):
        segs_by_vessel.setdefault(r["vessel_id"], []).append(r)

    for vid, vsegs in segs_by_vessel.items():
        quay_ts_list = quay_by_vessel.get(vid, [])
        used_quay_idx = set()

        i = 0
        stays = []
        while i < len(vsegs):
            stay_arr = vsegs[i]["arr"]
            stay_dep = vsegs[i]["dep"]
            gap_max = vsegs[i]["internal_gap_max_h"] or 0.0
            n_pings = vsegs[i]["n_pings"]
            j = i + 1
            while j < len(vsegs):
                gap_h = (vsegs[j]["arr"] - stay_dep).total_seconds() / 3600.0
                if gap_h <= SUSPECT_GAP_H:
                    stay_dep = vsegs[j]["dep"]
                    gap_max = max(gap_max, gap_h, vsegs[j]["internal_gap_max_h"] or 0.0)
                    n_pings += vsegs[j]["n_pings"]
                    j += 1
                else:
                    counts["escales_douteuses_ecartees"] += 1
                    j += 1
                    break
            stays.append({"arr": stay_arr, "dep": stay_dep, "gap_max_h": gap_max, "n_pings": n_pings})
            i = j

        for stay in stays:
            if stay["arr"] == first_ts_map[vid]:
                counts["tronquee_bord_gauche"] += 1
                continue

            match_idx, match_ts = None, None
            for idx, qts in enumerate(quay_ts_list):
                if idx in used_quay_idx:
                    continue
                if qts >= stay["dep"]:
                    gap_to_quay_h = (qts - stay["dep"]).total_seconds() / 3600.0
                    if gap_to_quay_h <= MAX_MATCH_GAP_H:
                        match_idx, match_ts = idx, qts
                    break  # la première entrée >= dep, liée ou non : les suivantes sont plus tardives

            if match_idx is None:
                counts["incomplete_sans_quai"] += 1
                if stay["dep"] == last_ts_map[vid]:
                    counts["dont_tronquee_bord_droit"] += 1
                continue

            used_quay_idx.add(match_idx)
            wait_anchorage_h = (stay["dep"] - stay["arr"]).total_seconds() / 3600.0
            wait_total_h = (match_ts - stay["arr"]).total_seconds() / 3600.0
            counts["escales_gardees_avec_mouillage"] += 1
            rows.append({
                "vessel_id": vid,
                "arr_anchorage_ts": stay["arr"],
                "dep_anchorage_ts": stay["dep"],
                "quay_entry_ts": match_ts,
                "wait_anchorage_h": wait_anchorage_h,
                "wait_total_h": wait_total_h,
                "direct_to_quay": False,
                "n_pings": stay["n_pings"],
                "gap_max_h": stay["gap_max_h"],
            })

        for idx, qts in enumerate(quay_ts_list):
            if idx in used_quay_idx:
                continue
            first_anch = first_anchorage_map.get(vid)
            if first_anch is None or first_anch >= qts:
                counts["direct_au_quai_gardees"] += 1
                rows.append({
                    "vessel_id": vid,
                    "arr_anchorage_ts": None,
                    "dep_anchorage_ts": None,
                    "quay_entry_ts": qts,
                    "wait_anchorage_h": 0.0,
                    "wait_total_h": 0.0,
                    "direct_to_quay": True,
                    "n_pings": None,
                    "gap_max_h": None,
                })
            else:
                counts["quay_entry_ambigue_ecartee"] += 1

    # navires cargo sans aucun segment mouillage qualifié mais avec entrées quai
    for vid, quay_ts_list in quay_by_vessel.items():
        if vid in segs_by_vessel:
            continue
        first_anch = first_anchorage_map.get(vid)
        for qts in quay_ts_list:
            if first_anch is None or first_anch >= qts:
                counts["direct_au_quai_gardees"] += 1
                rows.append({
                    "vessel_id": vid,
                    "arr_anchorage_ts": None,
                    "dep_anchorage_ts": None,
                    "quay_entry_ts": qts,
                    "wait_anchorage_h": 0.0,
                    "wait_total_h": 0.0,
                    "direct_to_quay": True,
                    "n_pings": None,
                    "gap_max_h": None,
                })
            else:
                counts["quay_entry_ambigue_ecartee"] += 1

    escales = pl.DataFrame(rows) if rows else pl.DataFrame(schema={
        "vessel_id": pl.Utf8, "arr_anchorage_ts": pl.Datetime, "dep_anchorage_ts": pl.Datetime,
        "quay_entry_ts": pl.Datetime, "wait_anchorage_h": pl.Float64, "wait_total_h": pl.Float64,
        "direct_to_quay": pl.Boolean, "n_pings": pl.Int64, "gap_max_h": pl.Float64,
    })
    return escales, counts


def print_summary(counts: dict, n_escales_final: int) -> None:
    print("\n--- Comptage des segments/escales (gardées vs écartées) ---")
    print(f"Segments bruts détectés                         : {counts['segments_bruts']:,}")
    print(f"  écartés (durée < {MIN_STOP_MIN} min, bruit)         : {counts['bruit_duree_min']:,}")
    print(f"Segments 'mouillage' qualifiés (>50% dans zone)  : {counts['anchorage_segments_qualifies']:,}")
    print(f"  dont réapparitions douteuses écartées (trou>{SUSPECT_GAP_H}h) : {counts['escales_douteuses_ecartees']:,}")
    print(f"Segments 'quai' qualifiés (>50% dans zone, arrêt côté quai) : {counts['quai_segments_qualifies']:,}")
    print(f"Segments 'hors zone' qualifiés (ni mouillage ni quai, ex. bassin central) : "
          f"{counts['hors_zone_segments_qualifies']:,} -- non utilisés pour les escales, mais comptés ici")
    print(f"Escales tronquées bord gauche (déjà mouillé au 31/08), écartées : {counts['tronquee_bord_gauche']:,}")
    print(f"Escales incomplètes (pas d'entrée quai observée), écartées     : {counts['incomplete_sans_quai']:,}")
    print(f"  dont tronquées bord droit (dernier ping du navire)          : {counts['dont_tronquee_bord_droit']:,}")
    print(f"Entrées quai ambiguës (mouillage antérieur non qualifié), écartées : {counts['quay_entry_ambigue_ecartee']:,}")
    print(f"\nEscales GARDÉES avec mouillage observé : {counts['escales_gardees_avec_mouillage']:,}")
    print(f"Escales GARDÉES directes au quai (wait=0) : {counts['direct_au_quai_gardees']:,}")
    print(f"TOTAL escales dans la table finale : {n_escales_final:,}")


def main() -> None:
    con = duckdb.connect(str(DB_PATH))
    pdf = load_positions_with_zones(con)
    static = load_static_attrs()

    segments = build_raw_stop_segments(pdf)
    quay_events = build_quay_entry_events(pdf)
    escales, counts = build_escales(pdf, segments, quay_events)

    escales = escales.join(static, on="vessel_id", how="left")
    escales = escales.select([
        "vessel_id", "country", "shiptype",
        "arr_anchorage_ts", "dep_anchorage_ts", "quay_entry_ts",
        "wait_anchorage_h", "wait_total_h", "direct_to_quay", "n_pings", "gap_max_h",
    ]).sort(["vessel_id", "quay_entry_ts"])

    print_summary(counts, len(escales))

    print("\nQuantiles wait_anchorage_h (h), escales avec mouillage observé :")
    with_wait = escales.filter(~pl.col("direct_to_quay"))
    if len(with_wait) > 0:
        q = with_wait.select([
            pl.col("wait_anchorage_h").min().alias("min"),
            pl.col("wait_anchorage_h").quantile(0.25).alias("q25"),
            pl.col("wait_anchorage_h").median().alias("median"),
            pl.col("wait_anchorage_h").quantile(0.75).alias("q75"),
            pl.col("wait_anchorage_h").max().alias("max"),
        ])
        row = q.row(0, named=True)
        print(f"  n={len(with_wait)} | min={row['min']:.1f}h q25={row['q25']:.1f}h "
              f"median={row['median']:.1f}h q75={row['q75']:.1f}h max={row['max']:.1f}h")

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    escales.write_parquet(OUT_PARQUET)
    con.register("escales_tmp", escales.to_pandas())
    con.execute(f"CREATE OR REPLACE TABLE {ESCALES_TABLE} AS SELECT * FROM escales_tmp")
    con.unregister("escales_tmp")
    con.close()

    print(f"\nTable écrite -> DuckDB.{ESCALES_TABLE} et {OUT_PARQUET}")


if __name__ == "__main__":
    main()
