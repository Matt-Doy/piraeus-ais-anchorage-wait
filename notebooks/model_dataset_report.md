# Rapport d'honnêteté — `model_dataset_wait.parquet`

397 escales avec attente observée attendues, **397 lignes chargées**.

## Valeurs manquantes

Aucune valeur manquante sur aucune colonne.

## Cardinalité et catégories dominantes

- `shiptype_grp` : 4 modalité(s), dominante = `general` (48.6%)
- `shiptype` : 7 modalité(s), dominante = `70.0` (48.6%)
- `country` : 29 modalité(s), dominante = `Panama` (20.7%)
- `month` : 12 modalité(s), dominante = `dec` (12.6%)
- `is_weekend` : 2 modalité(s), dominante = `False` (73.6%)

`country` a une longue traîne : 17 pavillons représentés par 1 ou 2 escales seulement -- un regroupement top-N + « autre » est recommandé côté modélisation plutôt qu'un one-hot brut à 29 modalités.

`shiptype_grp='reserved'` : catégorie quasi-vide, 2 escale(s) seulement -- peu ou pas de signal exploitable, à fusionner avec une catégorie voisine ou à exclure côté modélisation.

## Distributions (quantiles)

| feature | min | p25 | médiane | p75 | p90 | max |
|---|---|---|---|---|---|---|
| `wait_anchorage_h` | 0.505 | 1.36 | 5.35 | 18.9 | 36 | 89.8 |
| `wait_anchorage_h_log1p` | 0.409 | 0.861 | 1.85 | 2.99 | 3.61 | 4.51 |
| `country_freq` | 0.00016 | 0.0496 | 0.108 | 0.168 | 0.193 | 0.193 |
| `n_cargos_anchorage` | 0 | 1 | 2 | 3 | 4 | 7 |
| `n_cargos_quay` | 0 | 4 | 5 | 6 | 7 | 9 |
| `arr_rate_24h` | 0 | 17 | 22 | 27 | 31 | 40 |
| `arr_rate_48h` | 0 | 30 | 42 | 50 | 57 | 70 |
| `cov_ping_count_48h` | 9 | 3.53e+04 | 5.88e+04 | 8.77e+04 | 1.26e+05 | 2.64e+05 |
| `cov_gap_max_h_48h` | 0.0075 | 0.0244 | 0.0606 | 14.3 | 24 | 48 |

## Congestion — part de valeurs nulles (navire seul dans la zone/fenêtre)

- `n_cargos_anchorage` : 10.1% d'escales à 0
- `n_cargos_quay` : 1.3% d'escales à 0
- `arr_rate_24h` : 0.8% d'escales à 0
- `arr_rate_48h` : 0.5% d'escales à 0

## Fiabilité de la congestion (trous de données)

`congestion_reliable = False` pour **133/397 escales (33.5%)** (seuil `RELIAB_GAP_MAX_H=6h` sur une fenêtre de 48h, gap du flux cargo global hors navire arrivant).

| année | escales | dont non fiables |
|---|---|---|
| 2017 | 94 | 20 |
| 2018 | 142 | 38 |
| 2019 | 161 | 75 |

Distribution bimodale de `cov_gap_max_h_48h` sur l'échantillon complet : 242/397 escales (61%) ont un gap < 1h (flux continu), 61/397 (15%) ont un gap entre 24h et 48h (aucun ping d'un autre navire cargo dans toute la fenêtre -- trou de données réel, cohérent avec les creux de 7 à 12 jours documentés en 2018 et le mois de juin 2019 quasi mort). La zone intermédiaire (1-6h, 22 escales) est la plus ambiguë ; le seuil de 6h reste dans le creux de cette distribution, pas au milieu d'un pic.

Variante filtrée `model_dataset_wait_reliable.parquet` : 264 escales (congestion_reliable=True uniquement) -- fournie à part, la table complète reste la référence pour ne rien perdre silencieusement.
