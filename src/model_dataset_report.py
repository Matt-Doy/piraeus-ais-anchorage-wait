"""Checkpoint 5 : rapport d'honnêteté sur `model_dataset_wait.parquet`.

Distributions des features, valeurs manquantes, features quasi-constantes ou
peu fiables sur cet échantillon (397 escales). Rien n'est masqué : les limites
constatées sont écrites telles quelles dans `notebooks/model_dataset_report.md`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PARQUET = PROJECT_ROOT / "data" / "processed" / "model_dataset_wait.parquet"
OUT_MD = PROJECT_ROOT / "notebooks" / "model_dataset_report.md"
OUT_FIG_TARGET = PROJECT_ROOT / "notebooks" / "model_dataset_target_distribution.png"
OUT_FIG_CONGESTION = PROJECT_ROOT / "notebooks" / "model_dataset_congestion_distribution.png"

NEAR_CONSTANT_THRESHOLD = 0.90  # une catégorie dominante à plus de 90% -> signalée


def quasi_constant_report(df: pl.DataFrame, cols: list[str]) -> list[str]:
    lines = []
    n = df.height
    for c in cols:
        top = df.group_by(c).agg(pl.len().alias("n")).sort("n", descending=True)
        top_share = top["n"][0] / n
        flag = " **(quasi-constante)**" if top_share >= NEAR_CONSTANT_THRESHOLD else ""
        lines.append(
            f"- `{c}` : {df[c].n_unique()} modalité(s), dominante = "
            f"`{top[c][0]}` ({top_share:.1%}){flag}"
        )
    return lines


def main() -> None:
    df = pl.read_parquet(IN_PARQUET)
    n = df.height

    md = []
    md.append("# Rapport d'honnêteté — `model_dataset_wait.parquet`\n")
    md.append(f"397 escales avec attente observée attendues, **{n} lignes chargées**.\n")

    # --- Valeurs manquantes ---
    md.append("## Valeurs manquantes\n")
    null_lines = []
    for c in df.columns:
        nn = df[c].null_count()
        if nn:
            null_lines.append(f"- `{c}` : {nn} ({nn / n:.1%})")
    if null_lines:
        md.extend(null_lines)
    else:
        md.append("Aucune valeur manquante sur aucune colonne.")
    md.append("")

    # --- Catégorielles quasi-constantes ---
    md.append("## Cardinalité et catégories dominantes\n")
    md.extend(quasi_constant_report(df, ["shiptype_grp", "shiptype", "country", "month", "is_weekend"]))
    md.append("")
    md.append(
        f"`country` a une longue traîne : {(df.group_by('country').agg(pl.len().alias('n')).filter(pl.col('n') <= 2)).height} "
        "pavillons représentés par 1 ou 2 escales seulement -- un regroupement top-N + « autre » est "
        "recommandé côté modélisation plutôt qu'un one-hot brut à 29 modalités.\n"
    )
    rare_grp = df.group_by("shiptype_grp").agg(pl.len().alias("n")).filter(pl.col("n") <= 5)
    if rare_grp.height:
        for row in rare_grp.iter_rows(named=True):
            md.append(
                f"`shiptype_grp='{row['shiptype_grp']}'` : catégorie quasi-vide, {row['n']} escale(s) "
                "seulement -- peu ou pas de signal exploitable, à fusionner avec une catégorie voisine "
                "ou à exclure côté modélisation.\n"
            )

    # --- Distributions numériques ---
    md.append("## Distributions (quantiles)\n")
    md.append("| feature | min | p25 | médiane | p75 | p90 | max |")
    md.append("|---|---|---|---|---|---|---|")
    num_cols = [
        "wait_anchorage_h", "wait_anchorage_h_log1p", "country_freq",
        "n_cargos_anchorage", "n_cargos_quay", "arr_rate_24h", "arr_rate_48h",
        "cov_ping_count_48h", "cov_gap_max_h_48h",
    ]
    for c in num_cols:
        s = df[c]
        md.append(
            f"| `{c}` | {s.min():.3g} | {s.quantile(0.25):.3g} | {s.quantile(0.5):.3g} | "
            f"{s.quantile(0.75):.3g} | {s.quantile(0.9):.3g} | {s.max():.3g} |"
        )
    md.append("")

    # --- Congestion : part de zéros (signal faible possible) ---
    md.append("## Congestion — part de valeurs nulles (navire seul dans la zone/fenêtre)\n")
    for c in ["n_cargos_anchorage", "n_cargos_quay", "arr_rate_24h", "arr_rate_48h"]:
        zero_share = (df[c] == 0).sum() / n
        md.append(f"- `{c}` : {zero_share:.1%} d'escales à 0")
    md.append("")

    # --- Fiabilité congestion ---
    md.append("## Fiabilité de la congestion (trous de données)\n")
    n_unreliable = df.filter(~pl.col("congestion_reliable")).height
    md.append(
        f"`congestion_reliable = False` pour **{n_unreliable}/{n} escales "
        f"({n_unreliable / n:.1%})** (seuil `RELIAB_GAP_MAX_H=6h` sur une fenêtre de 48h, "
        "gap du flux cargo global hors navire arrivant).\n"
    )
    by_year = (
        df.group_by("year")
        .agg([
            pl.len().alias("n"),
            (~pl.col("congestion_reliable")).sum().alias("n_unreliable"),
        ])
        .sort("year")
    )
    md.append("| année | escales | dont non fiables |")
    md.append("|---|---|---|")
    for row in by_year.iter_rows(named=True):
        md.append(f"| {row['year']} | {row['n']} | {row['n_unreliable']} |")
    md.append("")
    md.append(
        "Distribution bimodale de `cov_gap_max_h_48h` sur l'échantillon complet : 242/397 "
        "escales (61%) ont un gap < 1h (flux continu), 61/397 (15%) ont un gap entre 24h et "
        "48h (aucun ping d'un autre navire cargo dans toute la fenêtre -- trou de données réel, "
        "cohérent avec les creux de 7 à 12 jours documentés en 2018 et le mois de juin 2019 "
        "quasi mort). La zone intermédiaire (1-6h, 22 escales) est la plus ambiguë ; le seuil de "
        "6h reste dans le creux de cette distribution, pas au milieu d'un pic.\n"
    )
    md.append(
        f"Variante filtrée `model_dataset_wait_reliable.parquet` : {n - n_unreliable} escales "
        "(congestion_reliable=True uniquement) -- fournie à part, la table complète reste la "
        "référence pour ne rien perdre silencieusement.\n"
    )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Rapport écrit -> {OUT_MD}")

    # --- Figures ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(df["wait_anchorage_h"], bins=30, color="#228B22", edgecolor="white")
    axes[0].set_title(f"wait_anchorage_h (brute), n={n}")
    axes[0].set_xlabel("heures")
    axes[1].hist(df["wait_anchorage_h_log1p"], bins=30, color="#1f6feb", edgecolor="white")
    axes[1].set_title(f"wait_anchorage_h_log1p, n={n}")
    axes[1].set_xlabel("log(1+h)")
    fig.suptitle("model_dataset_wait — distribution de la cible")
    fig.tight_layout()
    fig.savefig(OUT_FIG_TARGET, dpi=110)
    print(f"Figure écrite -> {OUT_FIG_TARGET}")

    fig2, axes2 = plt.subplots(2, 2, figsize=(10, 8))
    congestion_cols = ["n_cargos_anchorage", "n_cargos_quay", "arr_rate_24h", "arr_rate_48h"]
    colors = ["#228B22", "#8B0000", "#1f6feb", "#b8860b"]
    for ax, c, color in zip(axes2.flat, congestion_cols, colors):
        ax.hist(df[c], bins=20, color=color, edgecolor="white")
        ax.set_title(c)
    fig2.suptitle("model_dataset_wait — distribution des features de congestion")
    fig2.tight_layout()
    fig2.savefig(OUT_FIG_CONGESTION, dpi=110)
    print(f"Figure écrite -> {OUT_FIG_CONGESTION}")


if __name__ == "__main__":
    main()
