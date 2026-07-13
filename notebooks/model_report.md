# Rapport de modélisation — `wait_anchorage_h` (checkpoint 6)

Jeu principal : `model_dataset_wait_reliable.parquet`, 264 escales (congestion fiable). Validation temporelle en fenêtre expansive, 2 plis (jamais de découpage aléatoire) : pli 1 train=2017/test=2018, pli 2 train=2017+2018/test=2019. Entraînement sur `wait_anchorage_h_log1p`, métriques ramenées en heures par `expm1`. Aucune recherche d'hyperparamètres (jeu trop petit pour une validation interne fiable) -- hyperparamètres fixés a priori, affichés dans `src/train_model.py`.

## Comparaison des modèles (MAE / RMSE en heures)

### pli1 (train=2017, test=2018) (n_train=74, n_test=104)

| modèle | MAE test (h) | RMSE test (h) | MAE train (h) | ratio test/train | MAE test log1p |
|---|---|---|---|---|---|
| Baseline (médiane) | 7.65 | 12.74 | 8.79 | 0.87 | 0.890 |
| Ridge | 8.67 | 12.27 | 6.77 | 1.28 | 0.919 |
| LightGBM | 7.81 | 11.68 | 5.98 | 1.30 | 0.868 |

### pli2 (train=2017+2018, test=2019) (n_train=178, n_test=86)

| modèle | MAE test (h) | RMSE test (h) | MAE train (h) | ratio test/train | MAE test log1p |
|---|---|---|---|---|---|
| Baseline (médiane) | 13.47 | 21.54 | 8.12 | 1.66 ⚠ | 1.145 |
| Ridge | 12.84 | 19.84 | 6.86 | 1.87 ⚠ | 1.091 |
| LightGBM | 12.49 | 19.94 | 5.18 | 2.41 ⚠ | 1.033 |

### Moyenne pondérée par n_test sur les 2 plis

| modèle | MAE (h) | RMSE (h) |
|---|---|---|
| LightGBM | 9.93 | 15.42 |
| Baseline (médiane) | 10.29 | 16.72 |
| Ridge | 10.56 | 15.70 |

## Le meilleur modèle bat-il vraiment la baseline ?

En moyenne pondérée, **LightGBM** a la MAE la plus basse (9.93h vs 10.29h pour la baseline), soit un gain de **3.5%**. 
Ce gain est **modeste, pas net** : sur un jeu de 264 escales, un écart de cet ordre peut facilement tenir au bruit d'échantillonnage plutôt qu'à un signal robuste.

Détail par pli (où l'amélioration se joue réellement) :

- pli1 (train=2017, test=2018) : LightGBM perd contre la baseline (7.81h vs 7.65h)
- pli2 (train=2017+2018, test=2019) : LightGBM bat la baseline (12.49h vs 13.47h)

**Surapprentissage** : la colonne `ratio test/train` ci-dessus signale (⚠) tout modèle dont la MAE test dépasse 1.5× la MAE train. LightGBM et Ridge montrent tous deux un écart train/test plus marqué que la baseline (qui, par construction, ne peut pas surapprendre) -- cohérent avec un jeu de 264 lignes, à interpréter comme un signal de prudence, pas une preuve d'échec.

## Importances LightGBM (gain moyen sur les 2 plis)

| feature | groupe | gain moyen | part |
|---|---|---|---|
| `hour_sin` | temporel | 217.2 | 20.0% |
| `arr_rate_48h` | congestion | 133.1 | 12.3% |
| `dow_sin` | temporel | 86.1 | 7.9% |
| `month_sin` | temporel | 82.4 | 7.6% |
| `arr_rate_24h` | congestion | 79.7 | 7.3% |
| `shiptype_hazardous_A_D` | navire | 77.9 | 7.2% |
| `hour_cos` | temporel | 72.6 | 6.7% |
| `n_cargos_anchorage` | congestion | 71.2 | 6.6% |
| `dow_cos` | temporel | 58.7 | 5.4% |
| `month_cos` | temporel | 52.9 | 4.9% |
| `country_Liberia` | navire | 51.0 | 4.7% |
| `n_cargos_quay` | congestion | 46.5 | 4.3% |
| `country_other` | navire | 24.0 | 2.2% |
| `shiptype_general` | navire | 13.6 | 1.3% |
| `is_weekend` | temporel | 10.4 | 1.0% |
| `country_Panama` | navire | 3.0 | 0.3% |
| `country_Turkey` | navire | 2.8 | 0.3% |
| `country_Malta` | navire | 1.0 | 0.1% |
| `country_Marshall Is` | navire | 0.0 | 0.0% |
| `country_Cyprus` | navire | 0.0 | 0.0% |
| `country_Portugal` | navire | 0.0 | 0.0% |
| `shiptype_no_info` | navire | 0.0 | 0.0% |

### Part par famille de features

| famille | part du gain total |
|---|---|
| temporel | 53.5% |
| congestion | 30.5% |
| navire | 16.0% |

**Hypothèse centrale du projet** : la congestion représente **30.5%** du gain total LightGBM, avec `arr_rate_48h` comme feature de congestion la plus importante. Elle n'est pas négligeable, mais la feature isolée la plus importante est `hour_sin` (temporelle, heure d'arrivée) -- le rythme de la journée pèse plus lourd, individuellement, que n'importe quelle feature de congestion prise seule. Note de lecture : `arr_rate_24h` et `arr_rate_48h` sont corrélées à 0,76 -- leur importance individuelle est probablement sous-estimée par ce partage (un modèle sans l'une des deux reporterait sans doute une bonne part de son gain sur l'autre).

## Limites

- **Taille de l'échantillon** : 264 escales, dont 74 seulement pour le premier entraînement (pli 1). Toute conclusion doit être lue avec cette réserve -- ce n'est pas un jeu permettant de trancher finement entre modèles.
- **Dérive de la cible** : la médiane de `wait_anchorage_h` passe de 3,5h (2017) à 6,1h (2019), le q90 de 29,5h à 47,0h -- le pli 2 (test=2019) est structurellement le plus dur, ce qui gonfle mécaniquement la MAE de tous les modèles sur ce pli, baseline incluse.
- **Pas de recherche d'hyperparamètres** : les paramètres LightGBM/Ridge sont fixés a priori par prudence (petit jeu), pas optimisés -- un modèle mieux réglé pourrait faire un peu mieux, mais le risque de surapprendre la validation elle-même sur 264 lignes l'emporterait probablement sur le gain.
- **Congestion non fiable écartée** : 133 escales sur 397 sont exclues du jeu principal (gap de flux cargo > 6h sur 48h). Cf. contrôle a posteriori ci-dessous pour l'effet de leur réintégration.

## Contrôle a posteriori — 397 escales (diagnostic, pas le résultat principal)

Même schéma (2 plis temporels, mêmes hyperparamètres, aucune ré-optimisation) rejoué sur `model_dataset_wait.parquet` (397 escales = les 264 fiables + 133 à congestion non fiable). Question : les conclusions ci-dessus tiennent-elles si on réintègre les escales écartées ?

### Comparaison des modèles (MAE / RMSE en heures)

#### pli1 (train=2017, test=2018) (n_train=94, n_test=142)

| modèle | MAE test (h) | RMSE test (h) | MAE train (h) | ratio test/train | MAE test log1p |
|---|---|---|---|---|---|
| Baseline (médiane) | 10.12 | 17.51 | 9.22 | 1.10 | 0.981 |
| Ridge | 10.35 | 17.20 | 6.92 | 1.50 | 1.008 |
| LightGBM | 10.60 | 17.53 | 5.60 | 1.89 ⚠ | 0.999 |

#### pli2 (train=2017+2018, test=2019) (n_train=236, n_test=161)

| modèle | MAE test (h) | RMSE test (h) | MAE train (h) | ratio test/train | MAE test log1p |
|---|---|---|---|---|---|
| Baseline (médiane) | 13.33 | 21.24 | 9.73 | 1.37 | 1.125 |
| Ridge | 12.75 | 20.16 | 8.42 | 1.51 ⚠ | 1.051 |
| LightGBM | 12.83 | 19.93 | 6.36 | 2.02 ⚠ | 1.062 |

#### Moyenne pondérée par n_test sur les 2 plis

| modèle | MAE (h) | RMSE (h) |
|---|---|---|
| Ridge | 11.62 | 18.77 |
| LightGBM | 11.79 | 18.81 |
| Baseline (médiane) | 11.82 | 19.49 |

### Les conclusions changent-elles ?

- Jeu principal (264, fiable) : **LightGBM** en tête, 9.93h vs 10.29h baseline (3.5% de gain).
- Jeu complet (397, diagnostic) : **Ridge** en tête, 11.62h vs 11.82h baseline (1.7% de gain).

**Oui, cela change les conclusions.** En réintégrant les 133 escales à congestion non fiable, l'avantage de LightGBM observé sur le jeu principal s'efface : le meilleur modèle change et/ou son gain sur la baseline devient négligeable. Lu ensemble avec le résultat principal (gain déjà qualifié de "modeste, pas net"), ceci renforce l'hypothèse que l'amélioration mesurée sur les 264 escales tient largement au bruit d'échantillonnage, pas à un signal de congestion robuste et généralisable.

### Part par famille de features (397, pour comparaison)

| famille | part du gain total (397) |
|---|---|
| temporel | 51.2% |
| congestion | 27.9% |
| navire | 20.8% |
