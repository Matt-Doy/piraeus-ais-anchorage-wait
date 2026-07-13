"""Checkpoint 6 : modélisation de `wait_anchorage_h` (temps d'attente au mouillage).

Validation TEMPORELLE (jamais aléatoire) en fenêtre expansive, 2 plis :
  - pli 1 : train = 2017 (74 escales)        -> test = 2018 (104 escales)
  - pli 2 : train = 2017+2018 (178 escales)  -> test = 2019 (86 escales)

Chaque test est strictement postérieur à son entraînement (assertion automatique).
Entraînement sur `wait_anchorage_h_log1p`, toutes les métriques ramenées en heures
réelles par `expm1` (plancher à 0). Aucune recherche d'hyperparamètres : le jeu est
trop petit (264 lignes) pour une validation interne fiable -- hyperparamètres fixés
a priori et affichés, choix assumé (cf. plan checkpoint 6).

3 modèles, dans l'ordre : baseline médiane -> Ridge -> LightGBM régularisé.
Le regroupement du pavillon `country` (modalités >= COUNTRY_MIN_COUNT dans le train
du pli, sinon "other") est appris SUR LE TRAIN SEUL et appliqué au test -- aucune
fuite. `country_freq` (CP5) est écarté ici : calculé sur l'ensemble des 6 264
escales, il utilise implicitement des comptages futurs.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_RELIABLE = PROJECT_ROOT / "data" / "processed" / "model_dataset_wait_reliable.parquet"
IN_FULL = PROJECT_ROOT / "data" / "processed" / "model_dataset_wait.parquet"
OUT_RESULTS = PROJECT_ROOT / "data" / "processed" / "model_results.parquet"
OUT_RESULTS_POSTHOC = PROJECT_ROOT / "data" / "processed" / "model_results_posthoc397.parquet"

COUNTRY_MIN_COUNT = 10  # modalité de pavillon gardée seule si >= ce nombre d'escales dans le train du pli

RIDGE_ALPHA = 1.0

LGB_PARAMS = dict(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=7,
    max_depth=3,
    min_child_samples=15,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    random_state=42,
    verbosity=-1,
)

TEMPORAL_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
CONGESTION_COLS = ["n_cargos_anchorage", "n_cargos_quay", "arr_rate_24h", "arr_rate_48h"]
NUMERIC_COLS = TEMPORAL_COLS + CONGESTION_COLS  # standardisés pour Ridge


# --- Plis temporels ----------------------------------------------------------

def make_folds(df: pl.DataFrame) -> list[dict]:
    y2017 = df.filter(pl.col("year") == 2017)
    y2018 = df.filter(pl.col("year") == 2018)
    y2019 = df.filter(pl.col("year") == 2019)
    folds = [
        {"name": "pli1 (train=2017, test=2018)", "train": y2017, "test": y2018},
        {"name": "pli2 (train=2017+2018, test=2019)", "train": pl.concat([y2017, y2018]), "test": y2019},
    ]
    for f in folds:
        t_max = f["train"]["arr_anchorage_ts"].max()
        te_min = f["test"]["arr_anchorage_ts"].min()
        assert t_max < te_min, (
            f"FUITE TEMPORELLE dans {f['name']} : max(train)={t_max} >= min(test)={te_min}"
        )
    return folds


# --- Features catégorielles : regroupement pavillon appris sur le train seul -

def build_country_mapping(train: pl.DataFrame) -> dict:
    counts = train.group_by("country").agg(pl.len().alias("n"))
    kept = set(counts.filter(pl.col("n") >= COUNTRY_MIN_COUNT)["country"].to_list())
    return {c: (c if c in kept else "other") for c in train["country"].unique().to_list()}


def add_country_grp(df: pl.DataFrame, mapping: dict) -> pl.DataFrame:
    return df.with_columns(
        pl.col("country").replace_strict(mapping, default="other", return_dtype=pl.Utf8).alias("country_grp")
    )


def add_shiptype_grp_merged(df: pl.DataFrame) -> pl.DataFrame:
    # reserved (1 escale sur 264) fusionné avec no_info : catégorie quasi-vide, pas de signal exploitable seule.
    return df.with_columns(
        pl.when(pl.col("shiptype_grp") == "reserved")
        .then(pl.lit("no_info"))
        .otherwise(pl.col("shiptype_grp"))
        .alias("shiptype_grp")
    )


def build_design_matrix(train: pl.DataFrame, test: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """One-hot cohérent train/test : vocabulaire (modalités) fixé sur le train ;
    toute modalité de test absente du train (déjà réduite à `other`/groupes fixes ici) => colonne à 0."""
    train = add_shiptype_grp_merged(train)
    test = add_shiptype_grp_merged(test)

    country_mapping = build_country_mapping(train)
    train = add_country_grp(train, country_mapping)
    test = add_country_grp(test, country_mapping)  # modalité de test inconnue du train -> "other" (default)

    shiptype_levels = sorted(train["shiptype_grp"].unique().to_list())
    country_levels = sorted(train["country_grp"].unique().to_list())

    def onehot(df: pl.DataFrame) -> pl.DataFrame:
        cols = {}
        for lvl in shiptype_levels:
            cols[f"shiptype_{lvl}"] = (pl.col("shiptype_grp") == lvl).cast(pl.Int8)
        for lvl in country_levels:
            cols[f"country_{lvl}"] = (pl.col("country_grp") == lvl).cast(pl.Int8)
        return df.with_columns(**cols)

    train_oh = onehot(train)
    test_oh = onehot(test)

    cat_cols = [f"shiptype_{lvl}" for lvl in shiptype_levels] + [f"country_{lvl}" for lvl in country_levels]
    feature_cols = NUMERIC_COLS + ["is_weekend"] + cat_cols

    train_oh = train_oh.with_columns(pl.col("is_weekend").cast(pl.Int8))
    test_oh = test_oh.with_columns(pl.col("is_weekend").cast(pl.Int8))

    assert train_oh.select(feature_cols).null_count().sum_horizontal().item() == 0, "NaN dans les features (train)"
    assert test_oh.select(feature_cols).null_count().sum_horizontal().item() == 0, "NaN dans les features (test)"

    return train_oh, test_oh, feature_cols


# --- Modèles -------------------------------------------------------------------

def fit_predict_baseline(train: pl.DataFrame, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    median_h = train["wait_anchorage_h"].median()
    pred_train = np.full(train.height, median_h)
    pred_test = np.full(test.height, median_h)
    return pred_train, pred_test


def fit_predict_ridge(train: pl.DataFrame, test: pl.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X_train = train.select(feature_cols).to_numpy()
    X_test = test.select(feature_cols).to_numpy()
    y_train_log = train["wait_anchorage_h_log1p"].to_numpy()

    numeric_idx = [feature_cols.index(c) for c in NUMERIC_COLS]
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[:, numeric_idx] = scaler.fit_transform(X_train[:, numeric_idx])
    X_test_scaled[:, numeric_idx] = scaler.transform(X_test[:, numeric_idx])

    model = Ridge(alpha=RIDGE_ALPHA)
    model.fit(X_train_scaled, y_train_log)

    pred_train_log = model.predict(X_train_scaled)
    pred_test_log = model.predict(X_test_scaled)
    pred_train = np.maximum(np.expm1(pred_train_log), 0.0)
    pred_test = np.maximum(np.expm1(pred_test_log), 0.0)
    return pred_train, pred_test


def fit_predict_lgb(train: pl.DataFrame, test: pl.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray, lgb.LGBMRegressor]:
    X_train = train.select(feature_cols).to_pandas()
    X_test = test.select(feature_cols).to_pandas()
    y_train_log = train["wait_anchorage_h_log1p"].to_numpy()

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(X_train, y_train_log)

    pred_train_log = model.predict(X_train)
    pred_test_log = model.predict(X_test)
    pred_train = np.maximum(np.expm1(pred_train_log), 0.0)
    pred_test = np.maximum(np.expm1(pred_test_log), 0.0)
    return pred_train, pred_test, model


# --- Métriques -----------------------------------------------------------------

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# --- Boucle principale ---------------------------------------------------------

def run(df: pl.DataFrame, label: str) -> tuple[list[dict], list[dict], pl.DataFrame]:
    """Retourne (lignes de métriques, importances LightGBM, table de prédictions)."""
    folds = make_folds(df)
    metric_rows = []
    importance_rows = []
    pred_rows = []

    for fold in folds:
        train, test = fold["train"], fold["test"]
        train_oh, test_oh, feature_cols = build_design_matrix(train, test)

        y_train_h = train_oh["wait_anchorage_h"].to_numpy()
        y_test_h = test_oh["wait_anchorage_h"].to_numpy()
        y_train_log = train_oh["wait_anchorage_h_log1p"].to_numpy()
        y_test_log = test_oh["wait_anchorage_h_log1p"].to_numpy()

        preds = {}
        preds["baseline_mediane"] = fit_predict_baseline(train_oh, test_oh)
        preds["ridge"] = fit_predict_ridge(train_oh, test_oh, feature_cols)
        pred_train_lgb, pred_test_lgb, lgb_model = fit_predict_lgb(train_oh, test_oh, feature_cols)
        preds["lightgbm"] = (pred_train_lgb, pred_test_lgb)

        for model_name, (pred_train, pred_test) in preds.items():
            log_pred_train = np.log1p(pred_train)
            log_pred_test = np.log1p(pred_test)
            metric_rows.append({
                "dataset": label, "fold": fold["name"], "model": model_name,
                "n_train": train_oh.height, "n_test": test_oh.height,
                "mae_train_h": mae(y_train_h, pred_train), "mae_test_h": mae(y_test_h, pred_test),
                "rmse_train_h": rmse(y_train_h, pred_train), "rmse_test_h": rmse(y_test_h, pred_test),
                "mae_test_log1p": mae(y_test_log, log_pred_test),
            })
            for vid, ts, y_true, y_pred in zip(
                test_oh["vessel_id"].to_list(), test_oh["arr_anchorage_ts"].to_list(), y_test_h, pred_test
            ):
                pred_rows.append({
                    "dataset": label, "fold": fold["name"], "model": model_name,
                    "vessel_id": vid, "arr_anchorage_ts": ts,
                    "actual_h": float(y_true), "pred_h": float(y_pred),
                })

        gains = lgb_model.booster_.feature_importance(importance_type="gain")
        for col, gain in zip(feature_cols, gains):
            importance_rows.append({"dataset": label, "fold": fold["name"], "feature": col, "gain": float(gain)})

    return metric_rows, importance_rows, pl.DataFrame(pred_rows)


def print_comparison_table(metric_rows: list[dict]) -> None:
    df = pl.DataFrame(metric_rows)
    print("\n=== Comparaison des modèles (MAE / RMSE en heures) ===\n")
    for fold_name in df["fold"].unique(maintain_order=True).to_list():
        sub = df.filter(pl.col("fold") == fold_name)
        n_test = sub["n_test"][0]
        n_train = sub["n_train"][0]
        print(f"-- {fold_name} (n_train={n_train}, n_test={n_test}) --")
        for row in sub.iter_rows(named=True):
            print(
                f"  {row['model']:<18} MAE_test={row['mae_test_h']:.2f}h  RMSE_test={row['rmse_test_h']:.2f}h  "
                f"(MAE_train={row['mae_train_h']:.2f}h)  MAE_test_log1p={row['mae_test_log1p']:.3f}"
            )
        print()

    print("-- Moyenne pondérée par n_test sur les 2 plis --")
    weighted = (
        df.group_by("model")
        .agg([
            (pl.col("mae_test_h") * pl.col("n_test")).sum() / pl.col("n_test").sum(),
            (pl.col("rmse_test_h") * pl.col("n_test")).sum() / pl.col("n_test").sum(),
        ])
    )
    weighted.columns = ["model", "mae_test_h_pond", "rmse_test_h_pond"]
    for row in weighted.sort("mae_test_h_pond").iter_rows(named=True):
        print(f"  {row['model']:<18} MAE={row['mae_test_h_pond']:.2f}h  RMSE={row['rmse_test_h_pond']:.2f}h")


def main() -> None:
    df = pl.read_parquet(IN_RELIABLE)
    print(f"Jeu principal chargé (congestion fiable) : {df.height} escales -> {IN_RELIABLE.name}")

    metric_rows, importance_rows, preds = run(df, label="reliable_264")
    print_comparison_table(metric_rows)

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    preds.write_parquet(OUT_RESULTS)
    print(f"\nPrédictions écrites -> {OUT_RESULTS}")

    imp_df = pl.DataFrame(importance_rows)
    imp_avg = (
        imp_df.group_by("feature").agg(pl.col("gain").mean().alias("gain_moyen"))
        .sort("gain_moyen", descending=True)
    )
    print("\n=== Importances LightGBM (gain moyen sur les 2 plis) ===")
    for row in imp_avg.iter_rows(named=True):
        print(f"  {row['feature']:<24} {row['gain_moyen']:.1f}")

    imp_df.write_parquet(PROJECT_ROOT / "data" / "processed" / "model_feature_importance.parquet")

    run_posthoc()


def run_posthoc() -> None:
    """Contrôle a posteriori (diagnostic, PAS le résultat principal) : rejoue le
    même schéma (mêmes plis, mêmes hyperparamètres, aucune ré-optimisation) sur
    les 397 escales (congestion fiable + non fiable). Répond à une seule
    question : réintégrer les 133 escales à congestion non fiable change-t-il
    les conclusions tirées sur les 264 ?"""
    df_full = pl.read_parquet(IN_FULL)
    print(f"\n\n########## CONTROLE A POSTERIORI (diagnostic, 397 escales) ##########")
    print(f"Jeu complet chargé (congestion fiable + non fiable) : {df_full.height} escales -> {IN_FULL.name}")

    metric_rows, importance_rows, preds = run(df_full, label="full_397")
    print_comparison_table(metric_rows)

    preds.write_parquet(OUT_RESULTS_POSTHOC)
    imp_df = pl.DataFrame(importance_rows)
    imp_df.write_parquet(PROJECT_ROOT / "data" / "processed" / "model_feature_importance_posthoc397.parquet")
    print(f"\nPrédictions a posteriori écrites -> {OUT_RESULTS_POSTHOC}")


if __name__ == "__main__":
    main()
