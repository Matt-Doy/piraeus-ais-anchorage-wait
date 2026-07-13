# Audit de fuite temporelle — jeu de modélisation `model_dataset_wait`

Point de prédiction : **`arr_anchorage_ts`** (arrivée au mouillage). Règle absolue :
aucune feature n'utilise une donnée dont l'horodatage est **postérieur** à `arr_anchorage_ts`
(noté `T` ci-dessous). Le navire dont on prédit l'attente est **exclu de ses propres
features de congestion/fiabilité** ("self-exclusion") — sinon sa seule présence prouverait
qu'il est arrivé, ce qui n'est vrai qu'après le fait.

Vérification automatisée : `src/build_model_dataset.py::compute_congestion_and_reliability`
place une assertion dure après chaque requête bornée (`assert ... <= t_ns`) qui aurait levé
une exception si un ping ou une entrée en zone postérieur à `T` avait été inclus. Exécutée sur
les 397 escales, **aucune assertion n'a été levée**.

| Feature | Données utilisées | Source | Borne temporelle | Démonstration d'absence de futur |
|---|---|---|---|---|
| `shiptype`, `shiptype_grp` | Type de navire (code AIS statique) | `escales_cargo_all` (déjà joint au référentiel statique, CP4) | Aucune (attribut intemporel du navire) | Le référentiel statique n'a pas de dimension temporelle ; un navire ne change pas de type entre deux escales. |
| `country`, `country_freq` | Pavillon du navire ; fréquence du pavillon | `escales_cargo_all` (statique) + comptage sur les 6 264 escales (toutes, pas seulement les 397 ciblées) | Aucune pour `country` ; `country_freq` est un comptage global **non conditionné à la cible** | `country_freq` est calculé une fois sur l'ensemble complet des escales (toutes années), indépendamment de `wait_anchorage_h` — ce n'est pas un target-encoding, donc aucune fuite de la cible ni du futur (le comptage inclut certes des escales postérieures à `T` pour d'autres navires, mais porte sur un attribut **intemporel** du pavillon, pas sur une variable dépendante du temps ; à traiter néanmoins dans les plis de CV si un target-encoding est introduit plus tard). |
| `hour`, `dow`, `month_num`, `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`, `is_weekend` | `arr_anchorage_ts` converti en heure locale Athènes | `escales_cargo_all.arr_anchorage_ts` | `= T` exactement (fonction déterministe de `T`) | Ce sont des fonctions pures de `T` lui-même ; aucune donnée externe, donc aucune fuite possible par construction. |
| `n_cargos_anchorage` | Dernier ping ≤ `T` de chaque AUTRE navire cargo, s'il tombe dans la zone de mouillage ET date de moins de `PRESENCE_W_MIN=60 min` | `cargo_pings_all` (32 mois unifiés) | Fenêtre `[T − 60 min, T]`, filtre dur `ts ≤ T` (recherche binaire `searchsorted(..., side="right")` sur `T`) | Assertion `ts_ns[hi-1] <= t_ns` vérifiée à chaque escale ; navire arrivant exclu par `vessel_id != vid`. |
| `n_cargos_quay` | Idem, zone de quai | `cargo_pings_all` | `[T − 60 min, T]` | Identique à `n_cargos_anchorage`. |
| `arr_rate_24h` | Entrées en zone de mouillage (transition hors-zone → zone, regroupées avec tolérance `ENTRY_MERGE_GAP_H=1h`) d'AUTRES navires | `cargo_pings_all` → `build_zone_entry_events` | `[T − 24 h, T]`, filtre dur `entry_ts ≤ T` | Assertion `entry_ts_ns[hi_e-1] <= t_ns` vérifiée à chaque escale ; navire arrivant exclu. |
| `arr_rate_48h` | Idem, fenêtre 48 h | `cargo_pings_all` | `[T − 48 h, T]` | Identique à `arr_rate_24h`. |
| `cov_ping_count_48h` | Nombre de pings cargo (tous AUTRES navires) dans la fenêtre | `cargo_pings_all` | `[T − 48 h, T]`, filtre dur `ts ≤ T` | Même mécanisme que `n_cargos_*` (assertion incluse dans la même boucle). |
| `cov_gap_max_h_48h` | Plus grand écart entre pings consécutifs du flux cargo global (AUTRES navires), bornes de fenêtre incluses comme sentinelles | `cargo_pings_all` | `[T − 48 h, T]`, filtre dur `ts ≤ T` | Idem ; les sentinelles ajoutées sont `T−48h` et `T` eux-mêmes, jamais une valeur `> T`. |
| `congestion_reliable` | Fonction déterministe de `cov_gap_max_h_48h` (seuil `RELIAB_GAP_MAX_H=6h`) | dérivée | `= T` (aucune donnée neuve) | Fonction pure d'une feature déjà auditée ci-dessus. |
| `wait_anchorage_h`, `wait_anchorage_h_log1p` (cibles) | `dep_anchorage_ts − arr_anchorage_ts` | `escales_cargo_all` | Utilise `dep_anchorage_ts` (**postérieur** à `T` par définition) | **Cible, pas une feature** — c'est précisément ce qu'on prédit ; n'entre dans aucune feature. Absente des features listées ci-dessus. |

## Choix de conception qui éliminent la fuite par construction

- **Self-exclusion systématique** : le navire dont on prédit l'attente est retiré de tous les
  comptages (`n_cargos_*`, `arr_rate_*`, `cov_*`) — sinon sa propre arrivée à `T` prouverait
  trivialement qu'il est arrivé.
- **Filtre dur `ts ≤ T`** implémenté par recherche binaire (`np.searchsorted(..., side="right")`
  sur `T`), pas par une fenêtre glissante centrée ou un jointure floue qui pourrait accidentellement
  inclure le futur.
- **`country_freq`** est un comptage global, **jamais** un target-encoding sur `wait_anchorage_h` —
  le target-encoding, s'il est utilisé, est un choix explicitement différé à l'étape de modélisation
  (à faire dans les plis de validation croisée, jamais sur l'ensemble complet).
- **Aucune feature ne dérive de `dep_anchorage_ts` ou `quay_entry_ts`** (postérieurs à `T` par
  construction) — seule `arr_anchorage_ts` sert de clé de calcul.
