"""Checkpoint 5 : jeu de modélisation « temps d'attente au mouillage ».

Construit, pour chaque escale AVEC ATTENTE OBSERVÉE (397, `direct_to_quay =
False` dans `escales_cargo_all`), un ensemble de features SANS FUITE
TEMPORELLE : chaque feature n'utilise que des pings dont l'horodatage est
<= `arr_anchorage_ts` (point de prédiction = arrivée au mouillage). Le navire
qui arrive n'est jamais compté dans ses propres features de congestion
("self-exclusion").

Trois familles de features (cf. docs/leakage_audit.md pour la démonstration
feature par feature) :
  1. Navire (statique, intemporel) : shiptype, pavillon.
  2. Temporel (fonction déterministe de arr_anchorage_ts, heure locale
     Athènes) : heure, jour de semaine, mois, encodage cyclique.
  3. Congestion à l'arrivée : nombre de cargos présents dans chaque zone à
     l'instant T (snapshot dernier ping, fenêtre de fraîcheur PRESENCE_W_MIN),
     rythme d'arrivées récent (entrées en zone reconstruites, 24h/48h).

Traitement obligatoire des trous de données : une congestion calculée près
d'un trou AIS est faussement basse (le port n'est pas vide, on ne le voit
juste pas). Fiabilité mesurée par la densité du flux cargo GLOBAL sur 48h
AVANT l'arrivée, navire arrivant exclu (sinon un navire qui pingue en continu
masquerait un trou dans la visibilité des AUTRES navires, dont dépendent les
features de congestion) -> colonne `congestion_reliable`.

Aucun modèle, aucun découpage train/test ici.
"""

import math
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
STATIC_CSV = PROJECT_ROOT / "ais_static" / "ais_static" / "unipi_ais_static.csv"
PINGS_PARQUET = PROJECT_ROOT / "data" / "interim" / "cargo_pings_all.parquet"
OUT_FULL = PROJECT_ROOT / "data" / "processed" / "model_dataset_wait.parquet"
OUT_RELIABLE = PROJECT_ROOT / "data" / "processed" / "model_dataset_wait_reliable.parquet"

ESCALES_TABLE = "escales_cargo_all"

CARGO_CODE_MIN = 70
CARGO_CODE_MAX = 79
ATHENS_TZ = "Europe/Athens"

# --- Seuils explicites (modifiables) ----------------------------------------
PRESENCE_W_MIN = 60            # fraîcheur (min) du dernier ping pour compter une présence en zone
ENTRY_MERGE_GAP_H = 1.0        # tolérance "même présence continue" pour détecter 1 entrée en zone
                               # (identique à MERGE_GAP_H de build_escales.py)
RATE_WINDOWS_H = [24.0, 48.0]  # fenêtres de rythme d'arrivées
RELIAB_WINDOW_H = 48.0         # fenêtre de mesure de la fiabilité de la congestion
RELIAB_GAP_MAX_H = 6.0         # au-delà, congestion jugée non fiable (cf. SUSPECT_GAP_H, build_escales.py)

SHIPTYPE_GROUPS = {
    # cf. ais_static/ais_static/ais_codes_descriptions.csv
    70: "general",        # "Cargo, all ships of this type" -- code générique par défaut
    71: "hazardous_A_D", 72: "hazardous_A_D", 73: "hazardous_A_D", 74: "hazardous_A_D",
    75: "reserved", 76: "reserved", 77: "reserved", 78: "reserved",
    79: "no_info",
}


# --- Chargement --------------------------------------------------------------

def load_escales(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    con.execute("SET TimeZone = 'UTC'")
    df = con.execute(f"""
        SELECT vessel_id, country, shiptype, arr_anchorage_ts, year, month, wait_anchorage_h
        FROM {ESCALES_TABLE}
        WHERE NOT direct_to_quay
        ORDER BY arr_anchorage_ts
    """).fetch_df()
    return pl.from_pandas(df)


def load_static_dedup() -> pl.DataFrame:
    """Référentiel statique dédoublonné par vessel_id (cf. bug CP4 : 2
    vessel_id ont 2 lignes avec un shiptype différent). Utilisé ici seulement
    pour `country_freq` (fréquence du pavillon sur toutes les escales) --
    `shiptype`/`country` de chaque escale viennent déjà de escales_cargo_all,
    déjà dédoublonnés en amont par build_escales_all.py."""
    static = pl.read_csv(STATIC_CSV)
    static = (
        static
        .with_columns(
            (~((pl.col("shiptype") >= CARGO_CODE_MIN) & (pl.col("shiptype") <= CARGO_CODE_MAX)))
            .alias("_not_cargo_row")
        )
        .sort(["vessel_id", "_not_cargo_row"])
        .unique(subset=["vessel_id"], keep="first")
        .drop("_not_cargo_row")
    )
    return static


# --- Étape 1 : features navire ------------------------------------------------

def add_vessel_features(escales: pl.DataFrame, all_escales_country: pl.DataFrame) -> pl.DataFrame:
    escales = escales.with_columns(
        pl.col("shiptype").map_elements(
            lambda s: SHIPTYPE_GROUPS.get(int(s)) if s is not None else None,
            return_dtype=pl.Utf8,
        ).alias("shiptype_grp")
    )
    # Fréquence du pavillon : comptage NON ciblé (indépendant de wait_anchorage_h),
    # sur les 6 264 escales de escales_cargo_all (pas seulement les 397 à attente).
    n_total = all_escales_country.height
    freq = (
        all_escales_country.group_by("country")
        .agg(pl.len().alias("n"))
        .with_columns((pl.col("n") / n_total).alias("country_freq"))
        .select(["country", "country_freq"])
    )
    escales = escales.join(freq, on="country", how="left")
    return escales


# --- Étape 2 : features temporelles (heure locale Athènes) -------------------

def add_temporal_features(escales: pl.DataFrame) -> pl.DataFrame:
    local_ts = pl.col("arr_anchorage_ts").dt.convert_time_zone(ATHENS_TZ)
    escales = escales.with_columns([
        local_ts.dt.hour().alias("hour"),
        local_ts.dt.weekday().alias("dow"),      # Polars : 1=lundi ... 7=dimanche
        local_ts.dt.month().alias("month_num"),
    ])
    escales = escales.with_columns([
        (pl.col("hour") * (2 * math.pi / 24)).sin().alias("hour_sin"),
        (pl.col("hour") * (2 * math.pi / 24)).cos().alias("hour_cos"),
        ((pl.col("dow") - 1) * (2 * math.pi / 7)).sin().alias("dow_sin"),
        ((pl.col("dow") - 1) * (2 * math.pi / 7)).cos().alias("dow_cos"),
        ((pl.col("month_num") - 1) * (2 * math.pi / 12)).sin().alias("month_sin"),
        ((pl.col("month_num") - 1) * (2 * math.pi / 12)).cos().alias("month_cos"),
        (pl.col("dow") >= 6).alias("is_weekend"),
    ])
    return escales


# --- Étape 0 bis : entrées en zone reconstruites (pour le rythme d'arrivées) -

def build_zone_entry_events(pings: pl.DataFrame, zone_col: str, merge_gap_h: float) -> pl.DataFrame:
    """Première position de chaque présence continue dans une zone : même
    logique que build_quay_entry_events (build_escales.py), généralisée à
    n'importe quelle colonne de zone et appliquée ici sur les 32 mois unifiés
    (une présence à cheval sur une frontière de mois est bien vue comme
    continue, contrairement au traitement par mois de la détection d'escales)."""
    in_zone = pings.filter(pl.col(zone_col)).sort(["vessel_id", "ts"])
    in_zone = in_zone.with_columns(
        pl.col("ts").shift(1).over("vessel_id").alias("prev_ts")
    ).with_columns(
        ((pl.col("ts") - pl.col("prev_ts")).dt.total_seconds() / 3600.0).alias("dt_h")
    ).with_columns(
        (pl.col("prev_ts").is_null() | (pl.col("dt_h") > merge_gap_h)).alias("is_new_segment")
    ).with_columns(
        pl.col("is_new_segment").cum_sum().over("vessel_id").alias("segment_id")
    )
    events = (
        in_zone.group_by(["vessel_id", "segment_id"])
        .agg(pl.col("ts").min().alias("entry_ts"))
        .drop("segment_id")
        .sort("entry_ts")
    )
    return events


# --- Étapes 3-4 : congestion à l'arrivée + fiabilité -------------------------

def compute_congestion_and_reliability(escales: pl.DataFrame, pings: pl.DataFrame) -> pl.DataFrame:
    pings_sorted = pings.sort("ts")
    ts_ns = pings_sorted["ts"].to_physical().to_numpy()          # int64, tri croissant
    vessel_arr = pings_sorted["vessel_id"].to_numpy()
    anch_arr = pings_sorted["in_anchorage"].to_numpy()
    quay_arr = pings_sorted["in_quay"].to_numpy()

    anchorage_entries = build_zone_entry_events(pings, "in_anchorage", ENTRY_MERGE_GAP_H)
    entry_ts_ns = anchorage_entries["entry_ts"].to_physical().to_numpy()
    entry_vessel = anchorage_entries["vessel_id"].to_numpy()

    # Les deux colonnes source (pings, escales) sont en microsecondes (time_unit='us')
    # -- to_physical() renvoie l'entier brut dans cette unité, pas des nanosecondes.
    US_PER_MIN = 60_000_000
    US_PER_H = 3_600_000_000

    rows = []
    for vid, t in zip(escales["vessel_id"].to_list(), escales["arr_anchorage_ts"].to_list()):
        t_ns = np.int64(round(t.timestamp() * 1e6))

        # --- Présence en zone à T (snapshot dernier ping, self exclu) ---
        w_ns = PRESENCE_W_MIN * US_PER_MIN
        lo = np.searchsorted(ts_ns, t_ns - w_ns, side="left")
        hi = np.searchsorted(ts_ns, t_ns, side="right")
        assert hi == 0 or ts_ns[hi - 1] <= t_ns, "fuite : ping futur inclus dans la fenêtre de présence"
        mask = vessel_arr[lo:hi] != vid
        sub_vessel, sub_anch, sub_quay = vessel_arr[lo:hi][mask], anch_arr[lo:hi][mask], quay_arr[lo:hi][mask]
        if len(sub_vessel) > 0:
            last_df = (
                pl.DataFrame({"vessel_id": sub_vessel, "in_anchorage": sub_anch, "in_quay": sub_quay})
                .group_by("vessel_id", maintain_order=True)
                .agg([pl.col("in_anchorage").last(), pl.col("in_quay").last()])
            )
            n_cargos_anchorage = int(last_df["in_anchorage"].sum())
            n_cargos_quay = int(last_df["in_quay"].sum())
        else:
            n_cargos_anchorage = 0
            n_cargos_quay = 0

        # --- Rythme d'arrivées (entrées en zone reconstruites, self exclu) ---
        rates = {}
        for window_h in RATE_WINDOWS_H:
            w_ns_r = int(window_h * US_PER_H)
            lo_e = np.searchsorted(entry_ts_ns, t_ns - w_ns_r, side="left")
            hi_e = np.searchsorted(entry_ts_ns, t_ns, side="right")
            assert hi_e == 0 or entry_ts_ns[hi_e - 1] <= t_ns, "fuite : entrée future incluse dans le rythme"
            sub_e_vessel = entry_vessel[lo_e:hi_e]
            rates[window_h] = int((sub_e_vessel != vid).sum())

        # --- Fiabilité (flux cargo global sur 48h, self exclu) ---
        w_ns_rel = int(RELIAB_WINDOW_H * US_PER_H)
        lo_r = np.searchsorted(ts_ns, t_ns - w_ns_rel, side="left")
        hi_r = np.searchsorted(ts_ns, t_ns, side="right")
        assert hi_r == 0 or ts_ns[hi_r - 1] <= t_ns, "fuite : ping futur inclus dans la fenêtre de fiabilité"
        mask_r = vessel_arr[lo_r:hi_r] != vid
        sub_ts_rel = ts_ns[lo_r:hi_r][mask_r]
        cov_ping_count_48h = int(len(sub_ts_rel))
        bounded = np.concatenate(([t_ns - w_ns_rel], sub_ts_rel, [t_ns]))
        cov_gap_max_h_48h = float(np.diff(bounded).max()) / US_PER_H

        rows.append({
            "vessel_id": vid,
            "arr_anchorage_ts": t,
            "n_cargos_anchorage": n_cargos_anchorage,
            "n_cargos_quay": n_cargos_quay,
            "arr_rate_24h": rates[24.0],
            "arr_rate_48h": rates[48.0],
            "cov_ping_count_48h": cov_ping_count_48h,
            "cov_gap_max_h_48h": cov_gap_max_h_48h,
            "congestion_reliable": cov_gap_max_h_48h <= RELIAB_GAP_MAX_H,
        })

    cong = pl.DataFrame(rows)
    print(f"\nVérification non-fuite : {len(escales):,} escales, aucune assertion levée "
          f"-> aucun ping/entrée postérieur à arr_anchorage_ts utilisé.")
    return cong


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)

    escales = load_escales(con)
    print(f"Escales avec attente observée chargées : {len(escales):,}")

    all_escales_country = pl.from_pandas(
        con.execute(f"SELECT country FROM {ESCALES_TABLE}").fetch_df()
    )
    con.close()

    escales = add_vessel_features(escales, all_escales_country)
    escales = add_temporal_features(escales)

    print("\nChargement de la couche unifiée des pings cargo...")
    pings = pl.read_parquet(PINGS_PARQUET)
    print(f"  {len(pings):,} pings, {pings['vessel_id'].n_unique():,} navires, "
          f"{pings['ts'].min()} -> {pings['ts'].max()}")

    print("\nCalcul des features de congestion et de fiabilité (397 escales)...")
    cong = compute_congestion_and_reliability(escales, pings)
    escales = escales.join(cong, on=["vessel_id", "arr_anchorage_ts"], how="left")

    escales = escales.with_columns(
        (pl.col("wait_anchorage_h") + 1).log().alias("wait_anchorage_h_log1p")
    )

    n_unreliable = escales.filter(~pl.col("congestion_reliable")).height
    print(f"\nCongestion non fiable (gap flux cargo global > {RELIAB_GAP_MAX_H}h sur "
          f"{RELIAB_WINDOW_H}h) : {n_unreliable:,} / {len(escales):,} escales")
    if n_unreliable:
        by_year = (
            escales.filter(~pl.col("congestion_reliable"))
            .group_by(["year", "month"]).agg(pl.len().alias("n"))
            .sort(["year", "month"])
        )
        for row in by_year.iter_rows(named=True):
            print(f"  {row['year']} {row['month']:<4} : {row['n']:>3} non fiable(s)")

    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    escales.write_parquet(OUT_FULL)
    reliable = escales.filter(pl.col("congestion_reliable"))
    reliable.write_parquet(OUT_RELIABLE)

    print(f"\nTable complète marquée écrite -> {OUT_FULL} ({len(escales):,} lignes)")
    print(f"Variante fiable écrite         -> {OUT_RELIABLE} ({len(reliable):,} lignes)")


if __name__ == "__main__":
    main()
