"""Distribution des temps d'attente sur l'année (table escales_cargo_2017).

Histogrammes de `wait_anchorage_h` (cible principale) et `wait_total_h`, et
répartition mensuelle des escales gardées. Contrôle d'honnêteté : signale
toute valeur aberrante (au-delà des bornes crédibles) sans la masquer.
"""

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"
OUT_HIST_PNG = PROJECT_ROOT / "notebooks" / "escales_2017_wait_distribution.png"

MONTHS = ["may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET TimeZone = 'UTC'")

    with_wait = con.execute(
        "SELECT month, wait_anchorage_h, wait_total_h FROM escales_cargo_2017 WHERE NOT direct_to_quay"
    ).fetch_df()
    direct = con.execute(
        "SELECT COUNT(*) FROM escales_cargo_2017 WHERE direct_to_quay"
    ).fetchone()[0]

    n = len(with_wait)
    print(f"Escales avec attente observée : {n:,} | directes au quai : {direct:,} | "
          f"total : {n + direct:,}")

    # contrôle d'honnêteté : bornes de crédibilité (attente au mouillage en heures)
    CRED_MAX_H = 24 * 14  # 14 jours : au-delà, à examiner (mouillage longue durée improbable comme attente)
    aberrant = with_wait[with_wait["wait_anchorage_h"] > CRED_MAX_H]
    if len(aberrant):
        print(f"ATTENTION : {len(aberrant)} escale(s) avec wait_anchorage_h > {CRED_MAX_H} h "
              f"(> 14 j) -- à examiner, non masquées :")
        print(aberrant.to_string(index=False))
    else:
        print(f"Aucune valeur aberrante : toutes les attentes <= {CRED_MAX_H} h (14 j).")

    # histogrammes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(with_wait["wait_anchorage_h"], bins=30, color="#228B22", edgecolor="white")
    axes[0].set_title(f"wait_anchorage_h (cible), n={n}")
    axes[0].set_xlabel("heures")
    axes[1].hist(with_wait["wait_total_h"], bins=30, color="#8B0000", edgecolor="white")
    axes[1].set_title(f"wait_total_h (secondaire), n={n}")
    axes[1].set_xlabel("heures")
    fig.suptitle("escales_cargo_2017 — distribution des temps d'attente (mouillage observé)")
    fig.tight_layout()
    fig.savefig(OUT_HIST_PNG, dpi=110)
    print(f"Histogramme écrit -> {OUT_HIST_PNG}")

    con.close()


if __name__ == "__main__":
    main()
