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
  - Mois pilote choisi : **juillet 2017** (fichier complet, ~1 Go, trafic estival actif).
  - Script `src/ingest.py` : lit le CSV en flux via DuckDB (`read_csv`, out-of-core, jamais chargé
    intégralement en mémoire), écrit la table `ais_dynamic_jul2017` dans `data/processed/piraeus.duckdb`.
  - Contrôle de santé juillet 2017 :
    - Lignes : 8 340 504
    - Plage temporelle (UTC) : 2017-06-30 21:00 → 2017-07-27 12:57
    - Emprise longitude : [23.0316, 24.0169] / latitude : [37.5465, 38.0361] — cohérent avec le golfe Saronique
    - Navires distincts : 1 135
- **Checkpoint 1 — Polygones, filtre cargo, zone de mouillage** : à faire.
- **Checkpoint 2 — Détection des arrêts, table des escales** : à faire.

## Décisions de cadrage prises

- `ts` stocké en **UTC explicite** (`SET TimeZone = 'UTC'` avant conversion). Le epoch AIS est en UTC ;
  sans ce réglage, DuckDB affiche dans le fuseau système détecté par `pytz`, qui ne correspond pas
  forcément à Athènes/Pirée (constaté : Europe/Berlin par défaut, soit un décalage d'1h avec l'heure
  d'été grecque EEST). Une colonne heure locale Athènes pourra être dérivée plus tard si besoin pour
  la lisibilité, mais la table de base reste non ambiguë en UTC.

## Points ouverts

- Polygone de mouillage à définir empiriquement au checkpoint 1 (aucun fourni dans `geodata/`).
- **Trou de données constaté en juillet 2017** : volume quotidien normal (~250k-780k lignes/jour) sauf
  le 15/07 (44k, partiel), **absence totale les 16, 17, 18/07**, reprise le 19/07, puis quasi-absence les
  25 et 26/07, et arrêt brutal le 27/07 à 12:57 UTC (63 lignes ce jour-là, puis plus rien jusqu'à fin
  juillet). Le mois n'est donc pas couvert en continu jusqu'au 31/07. Cause non investiguée (panne
  récepteur ? maintenance ?) — à garder en tête pour le choix du mois de travail et pour la détection
  d'arrêts au checkpoint 2 (un trou de signal ne doit pas être confondu avec un arrêt réel).
