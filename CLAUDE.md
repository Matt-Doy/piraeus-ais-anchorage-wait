# Projet Piraeus AIS — Temps d'attente au mouillage

## Objectif

Prédire le temps d'attente d'un navire cargo au mouillage avant son accostage au port du Pirée,
à partir de données AIS brutes. Projet de portfolio en data engineering + ML appliqué, transparent
et défendable (aucune boîte noire, seuils justifiés et validés par l'utilisateur).
Ce prompt/document couvre uniquement la construction de la base propre, jusqu'à la table des escales.
La modélisation fait l'objet d'un second prompt.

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
  - Repo git initialisé, `uv` installé (0.11.28) et configuré, dépendances installées
    (duckdb, polars, geopandas, shapely, matplotlib, folium, pyarrow, pytz).
  - Structure : `data/{raw,interim,processed}`, `src/`, `notebooks/`.
  - Mois pilote choisi : **septembre 2017** (voir comparaison de continuité ci-dessous). Juillet a été
    essayé en premier puis écarté, août a aussi été comparé et écarté.
  - Script `src/ingest.py` : lit le CSV en flux via DuckDB (`read_csv`, out-of-core, jamais chargé
    intégralement en mémoire), écrit la table `ais_dynamic_sep2017` dans `data/processed/piraeus.duckdb`.
  - Contrôle de santé septembre 2017 :
    - Lignes : 7 622 161
    - Plage temporelle (UTC) : 2017-08-31 21:00 → 2017-09-28 02:21
    - Emprise longitude : [23.0322, 23.9065] / latitude : [37.5164, 38.0359] — cohérent avec le golfe Saronique
    - Navires distincts : 1 135
- **Checkpoint 1 — Polygones, filtre cargo, zone de mouillage** : validé.
  - `geodata/piraeus_port/piraeus_port.shp` : CRS EPSG:4326, déjà aligné sur l'AIS (aucune reprojection).
    **Constat important** : ce polygone ne couvre que le port passagers/ferries (bassins près de ZEA) —
    0 % des positions cargo (même à l'arrêt) n'y tombent. Le vrai trafic cargo (terminal à conteneurs)
    est hors de son emprise. Documenté dans `src/geo_prep.py`, à rappeler si republication du portfolio.
  - Script `src/filter_cargo.py` : filtre cargo (codes AIS 70-79) sur `unipi_ais_static.csv`, écrit
    `ais_dynamic_sep2017_cargo`. Résultat : **269 navires cargo, 465 472 lignes** (sur 1 135 navires /
    7 622 161 lignes) ; 94 navires à `shiptype` nul exclus.
  - Script `src/geo_prep.py` : drapeau `in_port` par jointure spatiale GeoPandas (point-dans-polygone).
  - Script `src/anchorage.py` : zone de mouillage dérivée empiriquement (aucun polygone fourni). Méthode :
    points cargo à l'arrêt hors port → retrait d'un rayon autour des 21 ports/marinas de `harbours.shp`
    (**Le Pirée inclus**, car son point tombe dans l'amas de quai du terminal, pas dans le mouillage) →
    DBSCAN → amas dominant au sud du point PIRAEUS → enveloppe concave + buffer. Sortie :
    `data/interim/anchorage_zone.geojson`.
  - **Seuils retenus** (constantes en tête de `src/anchorage.py`, tous modifiables) :
    `SPEED_STOP_KN=0.5` (~39 % des points cargo) · `NEIGHBOR_EXCL_M=1500` · `DBSCAN_EPS_M=300` ·
    `DBSCAN_MIN_SAMPLES=50` · `CONCAVE_RATIO=0.3` · `BUFFER_M=150`. Amas retenu : 37 568 points
    (largement devant le suivant, 5 449).
  - Carte de validation : `src/map_checkpoint1.py` → `notebooks/checkpoint1_map.html`.
  - Notes reprises au checkpoint 2 : l'amas de quai nord-ouest écarté ici (terminal à conteneurs, lat
    ~37.94-37.96, près du point PIRAEUS) est l'**accostage réel** ; et au-delà de l'amas dominant, DBSCAN
    a détecté de nombreux **arrêts secondaires hors zone** (jusqu'à 38 amas avant filtre) à trancher
    explicitement, pas à ignorer.
- **Checkpoint 2 — Détection des arrêts, table des escales** : validé.
  - Script `src/quay_zone.py` : zone de quai cargo (terminal à conteneurs d'Ikonio) dérivée par la
    même méthode que le mouillage (DBSCAN, mêmes seuils), amas retenus **au nord** du point PIRAEUS
    au lieu du sud. Deux amas nord détectés (29 837 et 14 609 points, 685 m d'écart, deux bassins du
    même terminal) → **fusionnés** (`QUAY_MERGE_DIST_M=1500`) après validation utilisateur ; un
    troisième amas nord (139 pts, à 9,6 km, bord de couverture AIS) exclu, hors terminal.
    Garde-fou unique retenu après itération : non-intersection avec le polygone passager officiel
    (`piraeus_port.shp`), testée directement (pas de clip par latitude — un premier essai de clip
    "au nord de PIRAEUS" amputait à tort 59 % du vrai terminal, qui descend sous cette latitude ;
    rejeté). Résultat : 44 446 points, 0 % retiré (aucune intersection constatée). Sortie :
    `data/interim/quay_zone.geojson`.
  - **Bassin central non retenu** (23.60–23.62 lon / 37.94–37.95 lat, entre le terminal et le port
    passagers) : 34 483 positions cargo, 166 navires, mais 88 % concentrés sur 5 navires quasi
    immobiles 18 à 27 jours (mouillage longue durée, pas du chargement/déchargement) — décision
    utilisateur : ne pas l'ajouter au quai. Ces positions retombent, avec les autres arrêts
    secondaires hors zone notés au CP1, dans la catégorie "hors zone" de la détection d'épisodes
    ci-dessous : **352 segments qualifiés** (ni mouillage ni quai), comptés explicitement, jamais
    silencieusement ignorés — tranche la note CP1 sur les arrêts secondaires hors zone.
  - Carte de validation : `src/map_quay.py` → `notebooks/checkpoint2_quay_map.html`.
  - Script `src/build_escales.py` : détection d'épisodes d'arrêt + appariement mouillage → quai.
    **Seuils retenus** (constantes en tête du script, tous modifiables) :
    - `SPEED_STOP_KN=0.5` (repris du CP1) · `MIN_STOP_MIN=30` (durée min pour compter comme attente).
    - `MERGE_GAP_H=1.0` : deux pings arrêtés consécutifs séparés de moins d'1 h ⇒ même segment brut
      (q99 des écarts inter-pings = 12 min, marge large).
    - `SUSPECT_GAP_H=6.0` : au-delà, un segment mouillage suivant est trop ambigu pour être fusionné
      OU compté comme nouvelle arrivée ⇒ écarté (couvre le trou connu du 13/09).
    - `MAX_MATCH_GAP_H=6.0` : délai max toléré entre départ du mouillage et entrée au quai pour les
      apparier — ajouté après constat d'une césure nette dans les données (transit réel < 3,7 h vs
      délais de 9,2 h à 456 h pour des paires clairement sans rapport) ; au-delà, escale "incomplète".
    - Détection d'entrée au quai corrigée : une transition naïve hors-quai→quai comptait le bruit
      GPS en bordure de polygone (jusqu'à 102 fausses entrées pour un seul navire immobile à la
      frontière) ; remplacée par un regroupement par segments (même tolérance `MERGE_GAP_H`) →
      382 transitions brutes ramenées à 261 événements réels.
  - **Cible principale : `wait_anchorage_h`** (départ − arrivée mouillage). Colonne secondaire :
    `wait_total_h` (entrée quai − arrivée mouillage, inclut le transit).
  - **Comptages** (segments bruts 781) : écartés bruit durée <30 min (203) ; segments mouillage
    qualifiés (81) dont réapparitions douteuses écartées (10) ; tronquées bord gauche (1) ;
    incomplètes sans quai dans le délai (44, dont 2 tronquées bord droit) ; entrées quai ambiguës
    avec mouillage antérieur non qualifié (66). **Gardées : 12 escales avec mouillage observé**
    (wait_anchorage_h : min 0,8 h, médiane 6,7 h, max 45,3 h) **+ 183 escales directes au quai**
    (wait=0, navire jamais vu à l'arrêt en mouillage) = **195 escales dans la table finale**.
  - Table livrée : `escales_cargo_sep2017` (DuckDB + `data/processed/escales_cargo_sep2017.parquet`) :
    `vessel_id, country, shiptype, arr_anchorage_ts, dep_anchorage_ts, quay_entry_ts,
    wait_anchorage_h, wait_total_h, direct_to_quay, n_pings, gap_max_h`.
  - Validation : `src/map_checkpoint2.py` → `notebooks/checkpoint2_trajectories_map.html`
    (4 navires : attente courte/médiane/longue + direct au quai) et
    `notebooks/checkpoint2_wait_distribution.png` (histogrammes).
- **Checkpoint 3 — Montée en échelle sur l'année 2017** : validé.
  - Objectif : 12 escales avec attente en septembre seul, insuffisant pour modéliser → rejouer la
    chaîne validée sur les 8 mois disponibles (mai-décembre 2017). **Aucune modification de la
    logique ni des seuils** ; seuls changements de code : 3 paramètres de plumbing (table source,
    valeurs par défaut inchangées) dans `filter_cargo`/`geo_prep`/`build_escales`.
  - **Décision de conception : traitement PAR MOIS puis union** (pas un flux annuel continu). Imposé
    par l'exigence de cohérence : ainsi la tranche `sep` de la table annuelle est identique ligne
    pour ligne au mois pilote (vérifié, cf. ci-dessous). Conséquence assumée : une escale à cheval
    sur une frontière de mois est tronquée des deux côtés et écartée (conservateur, sans fuite) —
    coût réel faible car le dataset a déjà des trous de plusieurs jours à chaque fin de mois.
  - `src/ingest_year.py` : ingère les 8 mois (même schéma, même epoch→UTC) + contrôle de continuité
    quotidien. Tous présents. Jours avec données / vides / creux (<10k lignes) par mois : may 14/9/1
    (mois très tronqué, mort 15-29/05), jun 24/2/0, jul 23/5/1 (coupé 27/07), aug 27/0/1, sep 29/0/1
    (13/09=959, pilote), oct 18/5/1, nov 26/5/3, dec 28/4/3. Trous seulement signalés, absorbés en
    aval par `SUSPECT_GAP_H` (aucun traitement spécial).
  - `src/build_escales_2017.py` : chaîne par mois (`ais_dynamic_<m>2017_cargo` créées au passage) →
    union → `escales_cargo_2017` (DuckDB + `data/processed/escales_cargo_2017.parquet`). Mêmes
    colonnes que septembre + une colonne `month` de provenance.
  - **Comptages annuels** (segments bruts 5 901) : bruit durée <30 min (1 776) ; mouillage qualifiés
    (459) dont douteux écartés (47) ; quai qualifiés (892) ; hors zone (2 774, comptés) ; tronquées
    bord gauche (18) ; incomplètes (202, dont 12 bord droit) ; entrées quai ambiguës (404).
    **Gardées : 94 escales avec attente observée** (wait_anchorage_h min 0,6 h, médiane 3,5 h, q90
    34,9 h, max 60,7 h ; aucune aberration >14 j) **+ 1 241 directes au quai = 1 335 escales**.
    Gain : **94 escales avec attente contre 12 en septembre seul (~8×)**.
  - Escales avec attente par mois : may 5, jun 13, jul 8, aug 8, sep 12, oct 16, nov 16, dec 16.
  - **Cohérence vérifiée** (`src/check_september_consistency.py`) : tranche `sep` de la table
    annuelle == mois pilote `escales_cargo_sep2017`, identique ligne pour ligne (195 lignes, 12+183).
    Aucune régression.
  - Distribution : `src/dist_escales_2017.py` → `notebooks/escales_2017_wait_distribution.png`.
- **Checkpoint 4 — Montée en échelle 2018-2019, table consolidée** : validé, en attente de
  confirmation utilisateur avant modélisation. Objectif : dépasser les 94 escales avec attente de 2017
  en ajoutant 2018-2019 (couverture jan-déc complète). **Aucune modification de logique ni de seuils** ;
  zones mouillage/quai réutilisées telles que figées au CP1/CP2.
  - `src/ingest_2018_2019.py` : ingère les 24 mois (même schéma, même conversion epoch→UTC). En-tête CSV
    `timestamp` (2018) vs `t` (2017/2019) sans impact : `read_csv` impose un schéma par position, pas nom.
  - **Continuité nettement moins bonne qu'en 2017** : les 12 mois de 2018 ont chacun un trou complet de
    7 à 12 jours en milieu de mois (contre un seul jour creux sur toute l'année 2017) ; juin 2019 quasi
    mort (2 jours de données). Signalé, non traité spécialement : absorbé par `SUSPECT_GAP_H` comme prévu.
  - `src/build_escales_all.py` : rejoue la chaîne par mois (même raison qu'au CP3) sur 2017+2018+2019 ;
    2017 recalculé à l'identique plutôt que copié, preuve directe de non-régression.
  - **Bug détecté et corrigé** : 2 `vessel_id` du référentiel statique ont chacun 2 lignes avec un
    `shiptype` différent (un navire porte 70 et 188) ; la jointure `escales.join(static, how="left")`
    dupliquait ses escales (constaté : 2 escales → 4 lignes, navire à Panama, oct. 2019). Corrigé par
    dédoublonnage du référentiel par `vessel_id` avant jointure (garde la ligne cargo 70-79 si elle
    existe) — correction de jointure, pas de seuil/logique. N'affectait pas `escales_cargo_2017`.
  - **Comptages 2017+2018+2019** (segments bruts 25 745) : bruit durée <30 min (7 127) ; mouillage
    qualifiés (1 780) dont douteux écartés (173) ; quai qualifiés (4 323) ; hors zone (12 515, comptés) ;
    tronquées bord gauche (106) ; incomplètes (766, dont 72 bord droit) ; entrées quai ambiguës (1 833).
    **Gardées : 397 escales avec attente observée** (wait_anchorage_h min 0,5 h, médiane 5,4 h, q90
    36,0 h, max 89,8 h) **+ 5 867 directes au quai = 6 264 escales**. Par année : **2017 : 94** (1 335
    total) · **2018 : 142** (2 481 total) · **2019 : 161** (2 448 total).
  - Table livrée : `escales_cargo_all` (DuckDB + `data/processed/escales_cargo_all.parquet`), mêmes
    colonnes que `escales_cargo_2017` + `year`. **Cohérence vérifiée** : tranche `year=2017` identique
    ligne pour ligne à `escales_cargo_2017` (1 335 lignes), aucune régression.

## Décisions de cadrage prises

- `ts` stocké en **UTC explicite** (`SET TimeZone = 'UTC'` avant conversion). Le epoch AIS est en UTC ;
  sans ce réglage, DuckDB affiche dans le fuseau système détecté par `pytz`, qui ne correspond pas
  forcément à Athènes/Pirée (constaté : Europe/Berlin par défaut, soit un décalage d'1h avec l'heure
  d'été grecque EEST). Une colonne heure locale Athènes pourra être dérivée plus tard si besoin pour
  la lisibilité, mais la table de base reste non ambiguë en UTC.

## Points ouverts

- **Comparaison de continuité des mois pilotes 2017** (comptage quotidien direct sur les CSV, avant de
  retenir le mois pilote) : septembre retenu (29/30 jours avec données, un seul jour creux le 13/09 à
  959 lignes) contre juillet (coupure brutale le 27/07, trous complets mi-mois) et août (5 jours
  manquants en fin de mois, un jour quasi mort le 18/08). Aucun mois testé n'est couvert à 100 % du 1er
  au dernier jour — trait structurel du dataset, confirmé à plus grande échelle aux checkpoints 3 et 4
  (2018 en particulier, cf. checkpoint 4).
