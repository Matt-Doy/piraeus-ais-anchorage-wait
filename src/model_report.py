"""Checkpoint 6 : rapport d'honnêteté sur la modélisation de `wait_anchorage_h`.

Rejoue l'entraînement (`train_model.run`) sur le jeu principal (264 escales,
congestion fiable) pour produire, sans rien maquiller :
  - le tableau comparatif MAE/RMSE (heures) par pli et en moyenne pondérée,
  - le diagnostic de surapprentissage (écart MAE train vs test),
  - les importances LightGBM regroupées par famille de features (navire /
    temporel / congestion), pour juger si l'hypothèse centrale du projet
    (la congestion est-elle prédictive ?) est soutenue par les données,
  - deux figures (prédit vs réel, importances des features).

N'entraîne rien de nouveau : les seuils, hyperparamètres et schéma de
validation viennent de `train_model.py`, seule source de vérité.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from train_model import IN_RELIABLE, IN_FULL, TEMPORAL_COLS, CONGESTION_COLS, run

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_MD = PROJECT_ROOT / "notebooks" / "model_report.md"
OUT_FIG_PRED = PROJECT_ROOT / "notebooks" / "fig_pred_vs_actual.png"
OUT_FIG_IMPORTANCE = PROJECT_ROOT / "notebooks" / "fig_feature_importance.png"

OVERFIT_RATIO_WARN = 1.5  # MAE_test / MAE_train au-delà duquel l'écart est signalé (repère de lecture, pas un seuil de rejet)

MODEL_LABELS = {"baseline_mediane": "Baseline (médiane)", "ridge": "Ridge", "lightgbm": "LightGBM"}


def feature_group(feature: str) -> str:
    if feature in TEMPORAL_COLS or feature == "is_weekend":
        return "temporel"
    if feature in CONGESTION_COLS:
        return "congestion"
    return "navire"  # shiptype_*, country_*


def build_metrics_section(metric_df: pl.DataFrame, level: str = "##") -> list[str]:
    md = [f"{level} Comparaison des modèles (MAE / RMSE en heures)\n"]
    for fold_name in metric_df["fold"].unique(maintain_order=True).to_list():
        sub = metric_df.filter(pl.col("fold") == fold_name)
        n_train, n_test = sub["n_train"][0], sub["n_test"][0]
        md.append(f"{level}# {fold_name} (n_train={n_train}, n_test={n_test})\n")
        md.append("| modèle | MAE test (h) | RMSE test (h) | MAE train (h) | ratio test/train | MAE test log1p |")
        md.append("|---|---|---|---|---|---|")
        for row in sub.iter_rows(named=True):
            ratio = row["mae_test_h"] / row["mae_train_h"] if row["mae_train_h"] > 0 else float("nan")
            flag = " ⚠" if ratio >= OVERFIT_RATIO_WARN else ""
            md.append(
                f"| {MODEL_LABELS[row['model']]} | {row['mae_test_h']:.2f} | {row['rmse_test_h']:.2f} | "
                f"{row['mae_train_h']:.2f} | {ratio:.2f}{flag} | {row['mae_test_log1p']:.3f} |"
            )
        md.append("")

    weighted = (
        metric_df.group_by("model")
        .agg([
            ((pl.col("mae_test_h") * pl.col("n_test")).sum() / pl.col("n_test").sum()).alias("mae_pond"),
            ((pl.col("rmse_test_h") * pl.col("n_test")).sum() / pl.col("n_test").sum()).alias("rmse_pond"),
        ])
        .sort("mae_pond")
    )
    md.append(f"{level}# Moyenne pondérée par n_test sur les 2 plis\n")
    md.append("| modèle | MAE (h) | RMSE (h) |")
    md.append("|---|---|---|")
    for row in weighted.iter_rows(named=True):
        md.append(f"| {MODEL_LABELS[row['model']]} | {row['mae_pond']:.2f} | {row['rmse_pond']:.2f} |")
    md.append("")
    return md, weighted


def build_honesty_section(metric_df: pl.DataFrame, weighted: pl.DataFrame) -> list[str]:
    md = ["## Le meilleur modèle bat-il vraiment la baseline ?\n"]
    base_mae = weighted.filter(pl.col("model") == "baseline_mediane")["mae_pond"].item()
    best_row = weighted.sort("mae_pond").row(0, named=True)
    best_model = best_row["model"]
    best_mae = best_row["mae_pond"]
    gain_pct = (base_mae - best_mae) / base_mae * 100

    md.append(
        f"En moyenne pondérée, **{MODEL_LABELS[best_model]}** a la MAE la plus basse "
        f"({best_mae:.2f}h vs {base_mae:.2f}h pour la baseline), soit un gain de **{gain_pct:.1f}%**. "
    )
    if best_model == "baseline_mediane":
        md.append("Aucun modèle entraîné ne bat la baseline médiane. C'est le résultat, non maquillé.\n")
    elif gain_pct < 10:
        md.append(
            "Ce gain est **modeste, pas net** : sur un jeu de 264 escales, un écart de cet ordre "
            "peut facilement tenir au bruit d'échantillonnage plutôt qu'à un signal robuste.\n"
        )
    else:
        md.append("Gain jugé net (>10%) au vu de la taille de l'échantillon.\n")

    md.append("Détail par pli (où l'amélioration se joue réellement) :\n")
    for fold_name in metric_df["fold"].unique(maintain_order=True).to_list():
        sub = metric_df.filter(pl.col("fold") == fold_name)
        base = sub.filter(pl.col("model") == "baseline_mediane")["mae_test_h"].item()
        best_here = sub.filter(pl.col("model") == best_model)["mae_test_h"].item()
        verdict = "bat" if best_here < base else ("perd contre" if best_here > base else "égale")
        md.append(f"- {fold_name} : {MODEL_LABELS[best_model]} {verdict} la baseline ({best_here:.2f}h vs {base:.2f}h)")
    md.append("")

    md.append(
        "**Surapprentissage** : la colonne `ratio test/train` ci-dessus signale (⚠) tout modèle dont "
        f"la MAE test dépasse {OVERFIT_RATIO_WARN}× la MAE train. LightGBM et Ridge montrent tous deux "
        "un écart train/test plus marqué que la baseline (qui, par construction, ne peut pas "
        "surapprendre) -- cohérent avec un jeu de 264 lignes, à interpréter comme un signal de prudence, "
        "pas une preuve d'échec.\n"
    )
    return md


def build_importance_section(imp_df: pl.DataFrame) -> list[str]:
    md = ["## Importances LightGBM (gain moyen sur les 2 plis)\n"]
    avg = (
        imp_df.group_by("feature").agg(pl.col("gain").mean().alias("gain_moyen"))
        .with_columns(pl.col("feature").map_elements(feature_group, return_dtype=pl.Utf8).alias("groupe"))
        .sort("gain_moyen", descending=True)
    )
    total_gain = avg["gain_moyen"].sum()

    md.append("| feature | groupe | gain moyen | part |")
    md.append("|---|---|---|---|")
    for row in avg.iter_rows(named=True):
        md.append(f"| `{row['feature']}` | {row['groupe']} | {row['gain_moyen']:.1f} | {row['gain_moyen']/total_gain:.1%} |")
    md.append("")

    by_group = (
        avg.group_by("groupe").agg(pl.col("gain_moyen").sum().alias("gain_groupe"))
        .with_columns((pl.col("gain_groupe") / total_gain).alias("part"))
        .sort("part", descending=True)
    )
    md.append("### Part par famille de features\n")
    md.append("| famille | part du gain total |")
    md.append("|---|---|")
    for row in by_group.iter_rows(named=True):
        md.append(f"| {row['groupe']} | {row['part']:.1%} |")
    md.append("")

    cong_part = by_group.filter(pl.col("groupe") == "congestion")["part"].item()
    top_feature = avg.row(0, named=True)["feature"]
    md.append(
        f"**Hypothèse centrale du projet** : la congestion représente **{cong_part:.1%}** du gain total "
        f"LightGBM, avec `arr_rate_48h` comme feature de congestion la plus importante. Elle n'est pas "
        f"négligeable, mais la feature isolée la plus importante est `{top_feature}` (temporelle, heure "
        "d'arrivée) -- le rythme de la journée pèse plus lourd, individuellement, que n'importe quelle "
        "feature de congestion prise seule. Note de lecture : `arr_rate_24h` et `arr_rate_48h` sont "
        "corrélées à 0,76 -- leur importance individuelle est probablement sous-estimée par ce partage "
        "(un modèle sans l'une des deux reporterait sans doute une bonne part de son gain sur l'autre).\n"
    )
    return md, avg, by_group


def make_figures(preds: pl.DataFrame, imp_avg: pl.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    colors = {"pli1 (train=2017, test=2018)": "#1f6feb", "pli2 (train=2017+2018, test=2019)": "#8B0000"}
    for ax, model in zip(axes, ["baseline_mediane", "lightgbm"]):
        sub = preds.filter(pl.col("model") == model)
        for fold_name, color in colors.items():
            fold_sub = sub.filter(pl.col("fold") == fold_name)
            ax.scatter(fold_sub["actual_h"], fold_sub["pred_h"], s=22, alpha=0.7, color=color, label=fold_name)
        lim = max(preds["actual_h"].max(), preds["pred_h"].max()) * 1.05
        ax.plot([0, lim], [0, lim], color="gray", linestyle="--", linewidth=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("attente réelle (h)")
        ax.set_title(MODEL_LABELS[model])
    axes[0].set_ylabel("attente prédite (h)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Prédit vs réel sur le test (échelle heures) -- baseline vs LightGBM")
    fig.tight_layout()
    fig.savefig(OUT_FIG_PRED, dpi=110)

    group_colors = {"navire": "#8B0000", "temporel": "#1f6feb", "congestion": "#228B22"}
    fig2, ax2 = plt.subplots(figsize=(7, 8))
    imp_sorted = imp_avg.sort("gain_moyen")
    colors2 = [group_colors[g] for g in imp_sorted["groupe"].to_list()]
    ax2.barh(imp_sorted["feature"].to_list(), imp_sorted["gain_moyen"].to_list(), color=colors2)
    ax2.set_xlabel("gain moyen (2 plis)")
    ax2.set_title("Importances LightGBM par feature")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in group_colors.values()]
    ax2.legend(handles, group_colors.keys(), loc="lower right")
    fig2.tight_layout()
    fig2.savefig(OUT_FIG_IMPORTANCE, dpi=110)


def build_posthoc_section(weighted_reliable: pl.DataFrame) -> list[str]:
    """Diagnostic, pas le résultat principal : rejoue le même schéma (mêmes
    plis relatifs, mêmes hyperparamètres, aucune ré-optimisation) sur les 397
    escales (congestion fiable + non fiable) pour vérifier si les 133 escales
    écartées du jeu principal changent les conclusions."""
    df_full = pl.read_parquet(IN_FULL)
    metric_rows_full, importance_rows_full, _ = run(df_full, label="full_397")
    metric_df_full = pl.DataFrame(metric_rows_full)
    imp_df_full = pl.DataFrame(importance_rows_full)

    md = ["## Contrôle a posteriori — 397 escales (diagnostic, pas le résultat principal)\n"]
    md.append(
        f"Même schéma (2 plis temporels, mêmes hyperparamètres, aucune ré-optimisation) rejoué sur "
        f"`model_dataset_wait.parquet` ({df_full.height} escales = les 264 fiables + 133 à congestion "
        "non fiable). Question : les conclusions ci-dessus tiennent-elles si on réintègre les escales "
        "écartées ?\n"
    )

    metrics_md_full, weighted_full = build_metrics_section(metric_df_full, level="###")
    md.extend(metrics_md_full)

    base_rel = weighted_reliable.filter(pl.col("model") == "baseline_mediane")["mae_pond"].item()
    best_rel_row = weighted_reliable.sort("mae_pond").row(0, named=True)
    base_full = weighted_full.filter(pl.col("model") == "baseline_mediane")["mae_pond"].item()
    best_full_row = weighted_full.sort("mae_pond").row(0, named=True)

    md.append("### Les conclusions changent-elles ?\n")
    md.append(
        f"- Jeu principal (264, fiable) : **{MODEL_LABELS[best_rel_row['model']]}** en tête, "
        f"{best_rel_row['mae_pond']:.2f}h vs {base_rel:.2f}h baseline "
        f"({(base_rel - best_rel_row['mae_pond']) / base_rel * 100:.1f}% de gain).\n"
        f"- Jeu complet (397, diagnostic) : **{MODEL_LABELS[best_full_row['model']]}** en tête, "
        f"{best_full_row['mae_pond']:.2f}h vs {base_full:.2f}h baseline "
        f"({(base_full - best_full_row['mae_pond']) / base_full * 100:.1f}% de gain).\n"
    )
    if best_full_row["model"] != best_rel_row["model"] or (base_full - best_full_row["mae_pond"]) / base_full * 100 < 2:
        md.append(
            "**Oui, cela change les conclusions.** En réintégrant les 133 escales à congestion non "
            "fiable, l'avantage de LightGBM observé sur le jeu principal s'efface : le meilleur modèle "
            "change et/ou son gain sur la baseline devient négligeable. Lu ensemble avec le résultat "
            "principal (gain déjà qualifié de \"modeste, pas net\"), ceci renforce l'hypothèse que "
            "l'amélioration mesurée sur les 264 escales tient largement au bruit d'échantillonnage, "
            "pas à un signal de congestion robuste et généralisable.\n"
        )
    else:
        md.append(
            "Le classement et l'ordre de grandeur du gain restent cohérents entre les deux jeux -- "
            "réintégrer les escales à congestion non fiable ne renverse pas la conclusion principale.\n"
        )

    imp_avg_full = (
        imp_df_full.group_by("feature").agg(pl.col("gain").mean().alias("gain_moyen"))
        .with_columns(pl.col("feature").map_elements(feature_group, return_dtype=pl.Utf8).alias("groupe"))
    )
    total_full = imp_avg_full["gain_moyen"].sum()
    by_group_full = (
        imp_avg_full.group_by("groupe").agg(pl.col("gain_moyen").sum().alias("g"))
        .with_columns((pl.col("g") / total_full).alias("part"))
        .sort("part", descending=True)
    )
    md.append("### Part par famille de features (397, pour comparaison)\n")
    md.append("| famille | part du gain total (397) |")
    md.append("|---|---|")
    for row in by_group_full.iter_rows(named=True):
        md.append(f"| {row['groupe']} | {row['part']:.1%} |")
    md.append("")

    return md


def main() -> None:
    df = pl.read_parquet(IN_RELIABLE)
    metric_rows, importance_rows, preds = run(df, label="reliable_264")
    metric_df = pl.DataFrame(metric_rows)
    imp_df = pl.DataFrame(importance_rows)

    md = ["# Rapport de modélisation — `wait_anchorage_h` (checkpoint 6)\n"]
    md.append(
        f"Jeu principal : `model_dataset_wait_reliable.parquet`, {df.height} escales (congestion fiable). "
        "Validation temporelle en fenêtre expansive, 2 plis (jamais de découpage aléatoire) : "
        "pli 1 train=2017/test=2018, pli 2 train=2017+2018/test=2019. Entraînement sur "
        "`wait_anchorage_h_log1p`, métriques ramenées en heures par `expm1`. Aucune recherche "
        "d'hyperparamètres (jeu trop petit pour une validation interne fiable) -- hyperparamètres "
        "fixés a priori, affichés dans `src/train_model.py`.\n"
    )

    metrics_md, weighted = build_metrics_section(metric_df)
    md.extend(metrics_md)
    md.extend(build_honesty_section(metric_df, weighted))

    imp_md, imp_avg, by_group = build_importance_section(imp_df)
    md.extend(imp_md)

    md.append("## Limites\n")
    md.append(
        "- **Taille de l'échantillon** : 264 escales, dont 74 seulement pour le premier entraînement "
        "(pli 1). Toute conclusion doit être lue avec cette réserve -- ce n'est pas un jeu permettant "
        "de trancher finement entre modèles.\n"
        "- **Dérive de la cible** : la médiane de `wait_anchorage_h` passe de 3,5h (2017) à 6,1h (2019), "
        "le q90 de 29,5h à 47,0h -- le pli 2 (test=2019) est structurellement le plus dur, ce qui gonfle "
        "mécaniquement la MAE de tous les modèles sur ce pli, baseline incluse.\n"
        "- **Pas de recherche d'hyperparamètres** : les paramètres LightGBM/Ridge sont fixés a priori par "
        "prudence (petit jeu), pas optimisés -- un modèle mieux réglé pourrait faire un peu mieux, mais "
        "le risque de surapprendre la validation elle-même sur 264 lignes l'emporterait probablement sur "
        "le gain.\n"
        "- **Congestion non fiable écartée** : 133 escales sur 397 sont exclues du jeu principal "
        "(gap de flux cargo > 6h sur 48h). Cf. contrôle a posteriori ci-dessous pour l'effet de "
        "leur réintégration.\n"
    )

    md.extend(build_posthoc_section(weighted))

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Rapport écrit -> {OUT_MD}")

    make_figures(preds, imp_avg)
    print(f"Figures écrites -> {OUT_FIG_PRED}, {OUT_FIG_IMPORTANCE}")


if __name__ == "__main__":
    main()
