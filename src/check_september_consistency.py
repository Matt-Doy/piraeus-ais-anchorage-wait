"""Vérifie qu'aucune régression n'a été introduite par la montée en échelle.

Compare la tranche « septembre » de la table annuelle `escales_cargo_2017`
à la table du mois pilote `escales_cargo_sep2017`, sur les colonnes communes
(hors provenance `month`). Les deux doivent être identiques ligne pour ligne :
c'est la garantie que le traitement par mois n'a pas altéré la logique.
"""

from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "piraeus.duckdb"

COMMON_COLS = [
    "vessel_id", "country", "shiptype",
    "arr_anchorage_ts", "dep_anchorage_ts", "quay_entry_ts",
    "wait_anchorage_h", "wait_total_h", "direct_to_quay", "n_pings", "gap_max_h",
]


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET TimeZone = 'UTC'")
    cols = ", ".join(COMMON_COLS)

    pilot = con.execute(f"SELECT {cols} FROM escales_cargo_sep2017 ORDER BY vessel_id, quay_entry_ts").fetch_df()
    annual_sep = con.execute(
        f"SELECT {cols} FROM escales_cargo_2017 WHERE month = 'sep' ORDER BY vessel_id, quay_entry_ts"
    ).fetch_df()

    print(f"Mois pilote (escales_cargo_sep2017)        : {len(pilot):,} lignes")
    print(f"Tranche sep de escales_cargo_2017          : {len(annual_sep):,} lignes")

    n_pilot_wait = int((~pilot["direct_to_quay"]).sum())
    n_annual_wait = int((~annual_sep["direct_to_quay"]).sum())
    print(f"  avec mouillage : pilote={n_pilot_wait}, annuel={n_annual_wait}")
    print(f"  direct au quai : pilote={int(pilot['direct_to_quay'].sum())}, "
          f"annuel={int(annual_sep['direct_to_quay'].sum())}")

    identical = pilot.reset_index(drop=True).equals(annual_sep.reset_index(drop=True))
    if identical:
        print("\nOK : tranche septembre IDENTIQUE au mois pilote (aucune régression).")
    else:
        print("\nECHEC : différence détectée entre la tranche septembre et le mois pilote.")
        # diagnostic minimal
        if len(pilot) != len(annual_sep):
            print(f"  Nombre de lignes différent : {len(pilot)} vs {len(annual_sep)}")
        else:
            neq = (pilot.reset_index(drop=True) != annual_sep.reset_index(drop=True))
            print("  Colonnes divergentes :", [c for c in COMMON_COLS if neq[c].any()])

    con.close()


if __name__ == "__main__":
    main()
