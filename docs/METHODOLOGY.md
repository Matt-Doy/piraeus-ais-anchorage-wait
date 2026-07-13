# Methodology

This document explains, step by step, how raw AIS position data was turned into a
leakage-free modelling dataset and an honestly evaluated model of cargo anchorage
waiting time at the Port of Piraeus. Each section states the decision that was taken,
the alternatives that were rejected, and the reasoning behind the choice. The guiding
principle throughout was **no black boxes**: every threshold is an explicit, justified,
adjustable constant, and every limitation of the data is reported rather than hidden.

The work was carried out as a sequence of validated checkpoints (0 through 6). The
same structure is used below.

---

## 0. Data source, licence, and reproducibility constraints

**Source.** The Piraeus AIS Dataset (University of Piraeus), published on Zenodo under
DOI [10.5281/zenodo.5562629](https://doi.org/10.5281/zenodo.5562629). It provides
kinematic AIS positions for the Saronic Gulf around Piraeus, static vessel metadata,
and a set of official geographic polygons.

**Licence, verified rather than assumed.** The dataset is announced in some places as
CC BY 4.0, but the files actually ship under **CC BY-NC-SA 4.0** (non-commercial,
share-alike). This discrepancy was confirmed by inspecting the distributed material
rather than trusting the headline licence. The consequence is concrete and is honoured
throughout the project: the raw data is **non-commercial** and must not be redistributed,
so it is never committed to this repository (see the repository-hygiene section below).

**Schema realities that the official README gets wrong.** Two documented facts turned
out to be inaccurate and were corrected against the real files:

- `t` (timestamp) is an epoch in **milliseconds**, not seconds.
- `vessel_id` is documented as an integer, but is in fact a **stable hexadecimal hash**
  string. It is stable over time, which is what matters for tracking a vessel across
  months.

There is **no navigational-status field**, which is the single most consequential
schema fact for this project: a stop cannot be read off a status flag and must instead
be inferred from speed and position alone (see Section 2).

**Timezone decision.** Timestamps are stored in **explicit UTC** (`SET TimeZone = 'UTC'`
before any conversion). The AIS epoch is UTC; without this setting, DuckDB renders
timestamps in the system-detected timezone (observed: Europe/Berlin), which is one hour
off Greek summer time (EEST). The base tables therefore stay unambiguous in UTC, and
Athens local time is derived only at the feature-engineering stage, where hour-of-day
actually needs to be local.

---

## 1. Geographic zones: the official port polygon does not cover cargo

The dataset ships an official port polygon, `piraeus_port.shp`. The natural first
approach is to use it directly to decide whether a vessel is "in port". This was tried
and **rejected on evidence**: the official polygon covers only the passenger/ferry
harbour and contains **0%** of cargo positions — even cargo vessels that are clearly
stopped fall outside it. The real cargo traffic (the container terminal at Ikonio) lies
entirely outside its footprint.

This is visible at a glance in the project geography figure: the red official polygon
sits to the east and captures none of the cargo activity, while the actual cargo
positions concentrate in two other areas.

![Project geography](figures/project_geography.png)

Because no anchorage or quay polygon is provided, both had to be **derived empirically
from the data**, using the same density-based method for each.

**Cargo filter.** Vessels are restricted to AIS ship-type codes **70–79** (cargo). This
yields 269 vessels and 465,472 positions in the September 2017 pilot month; 94 vessels
with a null ship type are excluded rather than guessed at.

**Anchorage zone (south of Piraeus).** The derivation, with every threshold explicit:

1. Take cargo positions that are stopped (`speed < SPEED_STOP_KN = 0.5` kn) and outside
   the official port polygon.
2. Remove a `NEIGHBOR_EXCL_M = 1500` m radius around each of the 21 neighbouring
   harbours/marinas in `harbours.shp`. The Piraeus reference point itself is included in
   this exclusion, because it falls inside the quay cluster of the container terminal,
   not in the offshore waiting area.
3. Run **DBSCAN** (in metric projection EPSG:2100) with `eps = 300` m and
   `min_samples = 50`.
4. Keep only clusters whose centroid is **south** of the Piraeus point (the approach
   area), then take the largest. The retained cluster has 37,568 points, versus 5,449
   for the next candidate — a decisive margin.
5. Wrap it in a **concave hull** (`ratio = 0.3`) with a `150` m smoothing buffer.

**Quay zone (north of Piraeus).** The same DBSCAN method locates the quay cluster at the
Ikonio terminal, north of the Piraeus point. Two adjacent clusters 685 m apart were
merged (`QUAY_MERGE_DIST_M = 1500`) as they clearly belong to the same terminal. The
safeguard here is **non-intersection with the official port polygon**, so the derived
quay does not accidentally swallow the passenger harbour.

**A rejected shortcut worth recording.** A simple latitude cut was tested as a way to
separate quay from anchorage and was **rejected**: it amputated 59% of the true terminal.
The non-intersection safeguard was kept instead because it is geometrically correct
rather than a coordinate guess.

**A judgement call, made explicit.** A central basin containing 166 vessels was *not*
classified as quay. On inspection, 88% of its activity came from just 5 near-stationary
vessels immobile for 18–27 days — structural, not port-call, behaviour. Those 352
segments were labelled "out of zone" and counted explicitly rather than silently dropped.

Interactive versions of these zones are available as HTML maps in `notebooks/`
(`checkpoint1_map.html`, `checkpoint2_quay_map.html`), which show the same polygons over
a slippy map with all thresholds annotated.

---

## 2. Detecting stops and building the port-call table

With no navigational-status field, a **port call** (escale) is reconstructed purely from
speed and position. The logic, again fully thresholded:

- A **stop** is a run of positions at `speed < 0.5` kn lasting at least
  `MIN_STOP_MIN = 30` min.
- Positions in the same raw stop separated by short gaps are merged with
  `MERGE_GAP_H = 1.0` h (the 99th percentile of intra-stop gaps is 12 min, so 1 h is
  comfortably conservative).
- If a vessel disappears and reappears after more than `SUSPECT_GAP_H = 6.0` h, the
  reappearance is treated as **too ambiguous to link** and is dropped. This is the rule
  that absorbs data outages (Section 5) without inventing continuity.
- An anchorage stop is matched to a subsequent quay entry only if the quay entry occurs
  within `MAX_MATCH_GAP_H = 6.0` h. This threshold sits in a natural gap in the data:
  genuine anchorage→quay transitions cluster around 3.7 h, while the next candidates jump
  to 9.2 h and beyond.

Quay entry is detected by **grouping positions into segments** (using `MERGE_GAP_H`),
not by a naive "first position inside the quay polygon" transition. The naive approach
produced 382 spurious transitions from GPS jitter at the polygon boundary; the
segment-grouping approach reduces this to 261 real events.

**The prediction target** is `wait_anchorage_h` — the difference between anchorage
departure and anchorage arrival. A secondary `wait_total_h` (including transit to quay)
is also stored but not modelled.

The resulting table (`escales_cargo_*`) has one row per port call with vessel metadata,
the three timestamps, the two waiting-time targets, a `direct_to_quay` flag, and
data-quality columns (`n_pings`, `gap_max_h`).

---

## 3–4. Scaling up without changing the rules

The pilot month (September 2017) produced only 12 port calls with an observed anchorage
wait — far too few to model. The pipeline was therefore replayed across more data, with
one strict rule: **the logic and thresholds were frozen; nothing was retuned to get more
port calls.**

- **2017 (Checkpoint 3).** May–December 2017 processed **month by month, then unioned**
  — not as one continuous stream. This keeps the September slice **identical, row for
  row**, to the pilot output (verified by `check_september_consistency.py`), which is the
  proof that scaling introduced no regression. A port call straddling a month boundary is
  truncated on both sides and discarded — conservative, and leakage-free.
- **2018–2019 (Checkpoint 4).** The same replay over 24 more months. The consolidated
  table `escales_cargo_all` recomputes 2017 identically again, as a standing
  non-regression check.

**A real bug, found and fixed.** Two `vessel_id`s in the static reference had two rows
with different ship types, which duplicated their port calls on join. This was fixed by
de-duplicating on `vessel_id` (keeping the cargo 70–79 row when present). It did not
affect the 2017 table, and the fix is documented rather than quietly patched.

**Result.** 397 port calls with an observed anchorage wait (median 5.4 h, 90th percentile
36.0 h, max 89.8 h), plus 5,867 direct-to-quay calls, over 6,264 total. By year:
2017 → 94, 2018 → 142, 2019 → 161.

A structural data trait surfaced here and matters later: **coverage is never 100%**.
2017 has a single thin day; every 2018 month has a full 7–12 day outage; June 2019 is
nearly dead. These gaps are signalled, absorbed by `SUSPECT_GAP_H`, and — crucially —
they are what drives the congestion-reliability flag in Section 5.

---

## 5. Preventing temporal leakage

This is the part that makes the model defensible, and it was designed in from the start
rather than bolted on.

**The prediction point** is `T = arr_anchorage_ts` (the moment the vessel arrives at
anchorage). The absolute rule: **no feature may use any data timestamped after `T`.**

**Self-exclusion.** The arriving vessel is removed from all of its own congestion counts.
Otherwise its mere presence at `T` would trivially prove it had arrived — information
that only exists after the fact.

**Hard `ts <= T` filter.** Congestion is computed with binary search
(`np.searchsorted(..., side="right")` on `T`), never a centred window or a fuzzy join
that could accidentally reach into the future. A hard assertion (`ts <= T`) runs after
every bounded query. Executed across all 397 port calls, **no assertion ever fired.**

**Feature families, all `ts <= T` by construction:**

- **Vessel** (timeless attributes): ship type and grouped ship type, flag country.
- **Temporal**: hour, day-of-week, and month in Athens local time, cyclically encoded
  (sin/cos), plus a weekend flag. These are pure functions of `T` itself.
- **Congestion at `T`**: number of other cargo vessels currently in the anchorage and at
  the quay (snapshot of each vessel's last ping within `PRESENCE_W_MIN = 60` min), and
  the recent arrival rate into the anchorage over the prior 24 h and 48 h (reconstructed
  zone entries, `ENTRY_MERGE_GAP_H = 1.0` h).

A per-feature leakage audit — one row per feature, with the exact time bound and the
demonstration that no future value can enter — is in
[`leakage_audit.md`](leakage_audit.md), backed by the automated assertions above.

**Congestion reliability, because a data gap looks like an empty port.** A congestion
count computed next to an AIS outage is *falsely* low: the port is not empty, we simply
cannot see it. To handle this honestly rather than pretend, a reliability flag was
introduced: `cov_gap_max_h_48h` is the largest gap in the **global** cargo ping stream
over the 48 h before `T` (excluding the arriving vessel, so that one continuously-pinging
vessel cannot mask an outage in everyone else's visibility). A port call is
`congestion_reliable` when that gap is `<= RELIAB_GAP_MAX_H = 6.0` h.

The `6 h` threshold is not arbitrary. The distribution of `cov_gap_max_h_48h` is
**bimodal**: 61% of calls have a gap under 1 h (continuous flow), while 15% have a gap
between 24 h and 48 h (a genuine multi-day outage with no other cargo ping at all). The
threshold sits in the empty valley between these two modes, not in the middle of a peak.
This flags **133 of 397 calls (33.5%) as unreliable**, concentrated in the 2018–2019
outage periods. They are counted, never masked. Two dataset files are produced: the full
397 (flagged) and the reliable-only 264. This split is later used as a built-in
robustness test (Section 6).

The target's right skew (below) is what motivates training on `log1p(wait)` and reporting
in real hours via `expm1`.

![Target distribution](figures/target_distribution.png)

The congestion features themselves are reasonably spread rather than degenerate:

![Congestion distributions](figures/congestion_distributions.png)

---

## 6. Modelling: strictly temporal validation and an honest read

**Why not random cross-validation.** The data spans 2017–2019 and a real deployment would
predict the *future* from the *past*. A random split would let a 2019 port call inform the
prediction of a 2018 one — a subtle leak that flatters the score. It was therefore
forbidden. Validation is **strictly temporal, expanding-window, two folds**:

| Fold | Train | n train | Test | n test |
|---|---|---|---|---|
| 1 | 2017 | 74 | 2018 | 104 |
| 2 | 2017 + 2018 | 178 | 2019 | 86 |

Every test period is strictly after its training period (asserted:
`max(train.ts) < min(test.ts)`). The main dataset is the **264 reliable** port calls; the
full 397 are held back for an after-the-fact control (below).

**No hyperparameter search — a deliberate, stated choice.** With 264 rows there is not
enough data to run an internal validation loop without overfitting the validation itself.
Hyperparameters were fixed a priori (conservative, regularised) and are printed in
`src/train_model.py`. This is assumed and documented, not hidden.

**Feature handling, leakage-aware inside the folds.** The flag country has a long tail
(18 flags with ≤5 calls), so it is grouped: a flag is kept as its own category only if it
has ≥10 calls **in that fold's training set**, everything else becomes `other`. The
grouping is learned on **train only** and applied to test — a test-only flag maps to
`other`. The checkpoint-5 `country_freq` feature was **dropped** here, because it was
computed over all 6,264 port calls and therefore implicitly uses future counts; keeping
it would be a mild but real leak.

**Models, in order:**

1. **Baseline** — predict the training median. The reference to beat.
2. **Ridge** — regularised linear regression, numeric features standardised on train only.
3. **LightGBM** — heavily regularised for a small set (`num_leaves=7`, `max_depth=3`,
   `min_child_samples=15`, `lambda_l2=1.0`, 200 shallow trees). No deep learning.

**Metric.** Mean absolute error in **real hours** (interpretable) is primary; RMSE in
hours and MAE on the log scale are reported alongside. Every model is compared to the
baseline, per fold and as a weighted mean.

**Result — modest, and reported without spin.** Weighted MAE over the two folds:
LightGBM **9.93 h**, baseline **10.29 h**, Ridge **10.56 h**. LightGBM wins on average by
**3.5%**, but the win is **not clean**: it actually *loses* to the baseline on fold 1
(7.81 h vs 7.65 h), and its entire advantage comes from fold 2. Overfitting is real and
flagged: on fold 2 LightGBM scores 5.18 h MAE on train against 12.49 h on test (ratio
2.41×), whereas the baseline cannot overfit by construction.

![Predicted vs actual](figures/pred_vs_actual.png)

The scatter tells the story better than the average: the baseline is a flat line at the
median, and LightGBM adds only weak, noisy discrimination — systematically
under-predicting the long waits (points below the diagonal at high actual values).

**Target drift makes 2019 structurally harder.** The median wait rises from 3.5 h (2017)
to 6.1 h (2019), and the 90th percentile from 29.5 h to 47.0 h. Fold 2 (test = 2019) is
therefore the hardest fold for *every* model, baseline included — the port itself changed,
which inflates all MAEs on that fold rather than any one model failing.

**The central hypothesis: does congestion predict waiting?** Partially. Congestion
accounts for **30.5%** of LightGBM's total gain, with `arr_rate_48h` the strongest single
congestion feature. But the single most important feature overall is `hour_sin`
(time-of-day, 20%): the daily rhythm of the port weighs more, on its own, than any
individual congestion feature.

![Feature importance](figures/feature_importance.png)

One caveat is stated explicitly: `arr_rate_24h` and `arr_rate_48h` are correlated at 0.76,
so their individual importances are split between them and each is likely *understated* —
the congestion family's combined 30.5% is the honest figure, not either bar alone.

**Built-in robustness control (diagnostic, not the headline).** The same pipeline was
replayed on the full 397 (reliable + unreliable) to ask whether re-including the 133
unreliable calls changes the conclusions. It does: Ridge becomes the best model
(11.62 h vs 11.82 h baseline, a 1.7% gain) and LightGBM no longer beats the baseline
(11.79 h vs 11.82 h). Read together with the main result, this **strengthens** the
honest reading — the small LightGBM edge on the 264 is most consistent with sampling
noise, not a robust, generalisable congestion signal. Notably, congestion's *importance
share* stays stable (27.9% on the 397): what is in question is the reliability of the
model's gain, not the role of congestion as a feature. The fact that the edge evaporates
exactly when noisier data is added is itself evidence that the reliability flag was
measuring something real.

---

## What this project demonstrates

- A defensible spatial method built **from evidence** (the official polygon was tested and
  rejected), not from assumption.
- Stop detection and port-call reconstruction from **speed and position only**, with every
  threshold justified against the data.
- Scaling that **freezes the rules** and proves non-regression by reproducing the pilot
  month byte-for-byte.
- A modelling dataset that is **leakage-free by construction**, with an automated audit.
- **Strictly temporal** validation and a result reported **without overselling** — including
  a robustness control that argues *against* the model's own headline number.

The limitations are equally explicit: a small sample (264 core port calls), no
hyperparameter tuning, and a target that drifts across years. Natural extensions are more
data (more years or ports), and a first-stage classifier for wait vs no-wait before
regressing the wait length.
