# Projet Piraeus AIS — Temps d'attente au mouillage

## Objectif

Prédire le temps d'attente d'un navire cargo au mouillage avant son accostage au port du Pirée,
à partir de données AIS brutes. Projet de portfolio en data engineering + ML appliqué, transparent
et défendable (aucune boîte noire, seuils justifiés et validés par l'utilisateur).
Ce document couvre la construction de la base propre (table des escales), du jeu de modélisation
sans fuite temporelle (checkpoint 5) et la modélisation elle-même (checkpoint 6).

## Source et schéma des données

- Source : Piraeus AIS Dataset, Université du Pirée, Zenodo, DOI 10.5281/zenodo.5562629.
- **Licence réelle constatée : CC BY-NC-SA 4.0** (non commercial, partage à l'identique) — écart avec la
  licence CC BY 4.0 annoncée initialement. À garder en tête si republication du portfolio.
- Données déjà téléchargées et extraites localement (pas de zip à défaire) :
  - `unipi_ais_dynamic_2017/unipi_ais_dynamic_<mois>2017.csv` — positions AIS cinématiques, mai à décembre 2017.
    Schéma réel : `t,vessel_id,lon,lat,heading,speed,course`.
    - `t` : epoch en **millisecondes**.
    - `vessel_id` : hash anonymisé stable (le README dataset dit "integer", c'est faux/générique — en réalité
      une chaîne hexadécimale, stable dans le temps).
    - `lon`/`lat` : degrés décimaux, WGS84 (EPSG:4326).
    - `speed` : vitesse sur le fond ; proche de zéro et soutenue = signal d'arrêt (mouillage ou quai).
    - Pas de champ de statut de navigation → détection d'arrêt par vitesse + position uniquement.
  - `geodata/` : polygones officiels (port du Pirée, ports voisins, îles, eaux territoriales, couverture
    spatiale, position du récepteur). Pas de polygone de mouillage fourni — à définir empiriquement.
  - `ais_static/ais_static/unipi_ais_static.csv` : métadonnées navire par `vessel_id`. Filtrage cargo sur
    les codes de type AIS 70 à 79.
  - `noaa_weather/` : données météo NOAA (non utilisées au checkpoint 0/1/2, présentes pour plus tard).

## Stack

`uv` (env + deps), `DuckDB` + extension spatiale, `Polars` (priorité sur pandas), `GeoPandas`/`Shapely`,
`matplotlib`/`folium` pour validation visuelle, `git`.

## Règles non négociables

- Séquencé par point de contrôle, validation explicite de l'utilisateur avant de passer au suivant.
- Aucune boîte noire : tout seuil/règle est explicite, justifié, ajustable par l'utilisateur.
- Honnêteté sur les limites des données, jamais de valeur fabriquée sans le signaler.
- Pas de fuite temporelle (garder à l'esprit dès la construction de la table, servira à l'entraînement).
- PowerShell : jamais `wget`. Téléchargements via Python `requests` (streaming) ou `curl.exe`.
  Fichiers volumineux lus en flux, jamais chargés intégralement en mémoire.

## Statut des points de contrôle

- **Checkpoint 0 — Mise en place et ingestion** : validé.
  - `uv` + dépendances (duckdb, polars, geopandas, shapely, matplotlib, folium, pyarrow, pytz, scikit-learn).
  - Mois pilote : **septembre 2017** (meilleure continuité, cf. Points ouverts). `src/ingest.py` lit
    le CSV en flux (DuckDB `read_csv`, out-of-core) → `ais_dynamic_sep2017` dans
    `data/processed/piraeus.duckdb`. Santé : 7 622 161 lignes, 2017-08-31→2017-09-28 UTC, 1 135 navires.
- **Checkpoint 1 — Polygones, filtre cargo, zone de mouillage** : validé.
  - `geodata/piraeus_port/piraeus_port.shp` (EPSG:4326) ne couvre que le port passagers/ferries — 0 %
    des positions cargo, même à l'arrêt. Vrai trafic cargo (terminal à conteneurs) hors de son emprise.
  - `src/filter_cargo.py` : filtre cargo (codes AIS 70-79) → **269 navires, 465 472 lignes** (94 navires
    `shiptype` nul exclus). `src/geo_prep.py` : `in_port` par jointure spatiale GeoPandas.
  - `src/anchorage.py` : zone de mouillage dérivée empiriquement (aucun polygone fourni). Points cargo à
    l'arrêt hors port → retrait d'un rayon autour des 21 ports/marinas de `harbours.shp` (Le Pirée inclus,
    son point tombe dans l'amas de quai, pas le mouillage) → DBSCAN → amas dominant au sud de PIRAEUS →
    enveloppe concave + buffer → `data/interim/anchorage_zone.geojson`.
    Seuils : `SPEED_STOP_KN=0.5` · `NEIGHBOR_EXCL_M=1500` · `DBSCAN_EPS_M=300` · `DBSCAN_MIN_SAMPLES=50` ·
    `CONCAVE_RATIO=0.3` · `BUFFER_M=150`. Amas retenu : 37 568 points (vs 5 449 suivant).
- **Checkpoint 2 — Détection des arrêts, table des escales** : validé.
  - `src/quay_zone.py` : zone de quai (terminal d'Ikonio), même méthode DBSCAN, amas **au nord** de
    PIRAEUS. Deux amas fusionnés (`QUAY_MERGE_DIST_M=1500`, 685 m d'écart, même terminal) ; garde-fou =
    non-intersection avec `piraeus_port.shp` (pas de clip par latitude, testé et rejeté : amputait 59 %
    du vrai terminal). 44 446 points, 0 % retiré → `data/interim/quay_zone.geojson`.
  - Bassin central (166 navires, 88 % sur 5 navires quasi immobiles 18-27j) **non retenu** au quai —
    décision utilisateur ; classé "hors zone" (352 segments qualifiés, comptés explicitement).
  - `src/build_escales.py` : détection d'épisodes d'arrêt + appariement mouillage→quai. Seuils :
    `SPEED_STOP_KN=0.5` · `MIN_STOP_MIN=30` · `MERGE_GAP_H=1.0` (même segment brut, q99 écarts=12min) ·
    `SUSPECT_GAP_H=6.0` (au-delà, réapparition trop ambiguë, écartée — couvre trou du 13/09) ·
    `MAX_MATCH_GAP_H=6.0` (délai max mouillage→quai, césure nette 3,7h vs 9,2h+ dans les données).
    Entrée quai détectée par regroupement en segments (`MERGE_GAP_H`), pas par transition naïve
    (bruit GPS en bordure : 382 transitions brutes → 261 événements réels).
  - **Cible : `wait_anchorage_h`** (départ − arrivée mouillage) ; secondaire `wait_total_h` (+transit).
  - Comptages (segments bruts 781) → **12 escales avec mouillage observé** (min 0,8h médiane 6,7h max
    45,3h) **+ 183 directes au quai = 195 escales**. Table `escales_cargo_sep2017` (DuckDB + parquet) :
    `vessel_id, country, shiptype, arr_anchorage_ts, dep_anchorage_ts, quay_entry_ts, wait_anchorage_h,
    wait_total_h, direct_to_quay, n_pings, gap_max_h`.
- **Checkpoint 3 — Montée en échelle sur l'année 2017** : validé.
  - 12 escales avec attente en septembre seul, insuffisant → rejoue la chaîne (**sans modification de
    logique/seuils**) sur mai-décembre 2017. **Traitement PAR MOIS puis union** (pas un flux continu) :
    la tranche `sep` reste identique ligne pour ligne au mois pilote ; une escale à cheval sur une
    frontière de mois est tronquée des deux côtés et écartée (conservateur, sans fuite).
  - `src/ingest_year.py` : continuité quotidienne par mois, trous seulement signalés (absorbés par
    `SUSPECT_GAP_H`). `src/build_escales_2017.py` → `escales_cargo_2017` (+ colonne `month`).
  - **Gardées : 94 escales avec attente** (min 0,6h médiane 3,5h q90 34,9h max 60,7h) **+ 1 241 directes
    = 1 335 escales**. Gain ~8× vs septembre seul. Par mois : may 5, jun 13, jul 8, aug 8, sep 12,
    oct 16, nov 16, dec 16. Cohérence vérifiée (`check_september_consistency.py`) : tranche `sep`
    identique à `escales_cargo_sep2017` (195 lignes), aucune régression.
- **Checkpoint 4 — Montée en échelle 2018-2019, table consolidée** : validé. Objectif : dépasser les 94
  escales de 2017 avec 2018-2019 (jan-déc complet). **Aucune modification de logique/seuils** ; zones
  réutilisées telles que figées au CP1/CP2.
  - `src/ingest_2018_2019.py` : 24 mois. Continuité moins bonne qu'en 2017 : chaque mois 2018 a un trou
    complet de 7-12j (vs 1 seul jour creux en 2017) ; juin 2019 quasi mort. Signalé, absorbé par
    `SUSPECT_GAP_H`. `src/build_escales_all.py` : rejoue 2017+2018+2019 (2017 recalculé à l'identique,
    preuve de non-régression).
  - **Bug corrigé** : 2 `vessel_id` du référentiel statique ont 2 lignes avec `shiptype` différent →
    jointure dupliquait leurs escales. Corrigé par dédoublonnage par `vessel_id` (garde la ligne cargo
    70-79 si elle existe). N'affectait pas `escales_cargo_2017`.
  - **Gardées : 397 escales avec attente observée** (min 0,5h médiane 5,4h q90 36,0h max 89,8h) **+ 5 867
    directes = 6 264 escales**. Par année : 2017:94 (1 335 total) · 2018:142 (2 481) · 2019:161 (2 448).
    Table `escales_cargo_all` (DuckDB + parquet), mêmes colonnes + `year`. Cohérence `year=2017`
    vérifiée identique à `escales_cargo_2017` (1 335 lignes).
- **Checkpoint 5 — Jeu de modélisation (features sans fuite)** : validé. Cible = `wait_anchorage_h`
  sur les 397 escales à attente observée ;
  point de prédiction `T = arr_anchorage_ts` ; toute feature n'utilise que `ts <= T`, navire arrivant
  **exclu de ses propres comptages** (self-exclusion). Aucune fuite : voir `docs/leakage_audit.md`
  (une ligne par feature, démonstration + assertions automatisées exécutées sur les 397 escales,
  aucune levée).
  - `src/features_prep.py` : couche unifiée `cargo_pings_all` (32 mois, 23 204 091 pings, 2 142 navires)
    avec `in_anchorage`/`in_quay` recalculés une fois (non persistés dans les tables mensuelles) —
    nécessaire car la congestion doit voir tous les mois, contrairement à la détection d'escales.
    Sortie : DuckDB + `data/interim/cargo_pings_all.parquet`.
  - `src/build_model_dataset.py` : features navire (`shiptype`, `shiptype_grp` regroupé par sémantique
    AIS, `country`, `country_freq` non ciblé) ; temporel (heure/jour/mois en **heure locale Athènes**,
    encodage cyclique sin/cos, `is_weekend`) ; congestion à `T` (`n_cargos_anchorage`, `n_cargos_quay` —
    snapshot dernier ping, fraîcheur `PRESENCE_W_MIN=60min` ; `arr_rate_24h`/`arr_rate_48h` — entrées en
    zone reconstruites, `ENTRY_MERGE_GAP_H=1.0h`).
  - **Fiabilité congestion** : `cov_gap_max_h_48h` = plus grand écart du flux cargo global (hors navire
    arrivant) sur 48h ; `congestion_reliable = (gap <= RELIAB_GAP_MAX_H=6.0h)`. Distribution bimodale
    constatée (61 % <1h flux continu, 15 % entre 24-48h trou réel) — seuil dans le creux, pas arbitraire.
    **133/397 escales (33,5 %) non fiables**, concentrées 2018-2019 (creux documentés au CP4) ; comptées,
    jamais masquées. Livrables : `data/processed/model_dataset_wait.parquet` (397, marqué) et
    `..._reliable.parquet` (264, filtré). Cible aussi en `wait_anchorage_h_log1p` (asymétrie forte).
  - `src/model_dataset_report.py` → `notebooks/model_dataset_report.md` (+ 2 figures) : aucune valeur
    manquante ; `country` longue traîne (17/29 pavillons à ≤2 escales) ; `shiptype_grp='reserved'`
    quasi-vide (2 escales) — signalés, pas masqués.
- **Checkpoint 6 — Modélisation de `wait_anchorage_h`** : validé. Jeu principal =
  `model_dataset_wait_reliable.parquet` (264 escales, congestion fiable) ; les 397 (`model_dataset_wait.parquet`)
  réservées à un contrôle a posteriori. Entraînement sur `wait_anchorage_h_log1p`, métriques ramenées
  en heures par `expm1`. **Validation temporelle en fenêtre expansive, 2 plis, jamais aléatoire** :
  pli 1 train=2017 (74) → test=2018 (104) ; pli 2 train=2017+2018 (178) → test=2019 (86). Aucune
  recherche d'hyperparamètres (jeu trop petit pour une validation interne fiable) — hyperparamètres
  fixés a priori, affichés dans `src/train_model.py`.
  - Regroupement pavillon (`country_grp`, modalités ≥10 escales dans le train du pli sinon "other")
    appris **sur le train seul**, appliqué au test. `country_freq` (CP5) écarté du jeu de features :
    calculé sur les 6 264 escales, il utilise implicitement des comptages futurs (fuite légère).
    `shiptype_grp='reserved'` (1 escale) fusionné avec `no_info`.
  - 3 modèles : baseline médiane du train, Ridge (`alpha=1.0`, numériques standardisés sur train seul),
    LightGBM régularisé petit jeu (`n_estimators=200, num_leaves=7, max_depth=3, min_child_samples=15,
    feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=1.0`).
  - **Résultat, MAE pondérée (2 plis)** : LightGBM 9,93h, baseline 10,29h, Ridge 10,56h. LightGBM gagne
    en moyenne (+3,5 %) mais **gain jugé non net** : il perd contre la baseline sur le pli 1
    (7,81h vs 7,65h), tout son avantage vient du pli 2. Surapprentissage réel et signalé (MAE train
    LightGBM 5,18h vs test 12,49h sur le pli 2, ratio 2,41×) — la baseline, elle, ne peut pas surapprendre.
  - **Importances LightGBM** : congestion = 30,5 % du gain total (`arr_rate_48h` en tête de cette
    famille), mais la feature isolée la plus importante est `hour_sin` (temporelle, 20 %) — le rythme
    journalier pèse plus lourd, à lui seul, que n'importe quelle feature de congestion. Corrélation
    `arr_rate_24h`/`arr_rate_48h` = 0,76, signalée : leur importance combinée est probablement
    sous-estimée par ce partage entre les deux.
  - **Contrôle a posteriori (397 escales, diagnostic — pas le résultat principal)** : réintégrer les 133
    escales à congestion non fiable **change les conclusions**. Ridge devient le meilleur modèle
    (11,62h vs 11,82h baseline, +1,7 %) et LightGBM perd contre la baseline (11,79h vs 11,82h, quasi
    nul), y compris sur le pli 1 où il est franchement moins bon (10,60h vs 10,12h). Lu avec le
    résultat principal, ceci renforce l'hypothèse que le gain de LightGBM sur les 264 tient largement
    au bruit d'échantillonnage plutôt qu'à un signal robuste. La part de congestion dans les
    importances reste stable (27,9 % sur 397) — ce n'est pas son rôle qui est remis en cause, mais la
    fiabilité du gain du modèle.
  - `src/train_model.py` (entraînement + posthoc, écrit `data/processed/model_results.parquet`,
    `model_feature_importance.parquet` et leurs variantes `_posthoc397`) ; `src/model_report.py` →
    `notebooks/model_report.md` + `fig_pred_vs_actual.png` + `fig_feature_importance.png`.

## Décisions de cadrage prises

- `ts` stocké en **UTC explicite** (`SET TimeZone = 'UTC'` avant conversion). Le epoch AIS est en UTC ;
  sans ce réglage, DuckDB affiche dans le fuseau système détecté par `pytz`, qui ne correspond pas
  forcément à Athènes/Pirée (constaté : Europe/Berlin par défaut, soit un décalage d'1h avec l'heure
  d'été grecque EEST). La table de base reste non ambiguë en UTC ; l'heure locale Athènes n'est dérivée
  qu'au checkpoint 5, pour les features temporelles du jeu de modélisation.

## Points ouverts

- **Comparaison de continuité des mois pilotes 2017** (comptage quotidien direct sur les CSV, avant de
  retenir le mois pilote) : septembre retenu (29/30 jours avec données, un seul jour creux le 13/09 à
  959 lignes) contre juillet (coupure brutale le 27/07, trous complets mi-mois) et août (5 jours
  manquants en fin de mois, un jour quasi mort le 18/08). Aucun mois testé n'est couvert à 100 % du 1er
  au dernier jour — trait structurel du dataset, confirmé à plus grande échelle aux checkpoints 3 et 4
  (2018 en particulier, cf. checkpoint 4).
