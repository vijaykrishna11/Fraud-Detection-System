![The Night Watch — a detective cat watches a river of transactions in a noir city, one red fish leaping out (illustration)](docs/assets/hero-illustration.png)

# Real-Time Fraud Detection and Anomaly Detection System

### A river of transactions flows past. A few fish do not belong. This system spots them — and explains itself.

[▶ Take the interactive night-watch tour](docs/walkthrough.html)

![Animated noir scene — detective cat, transaction river, and a suspicious red fish jumping and being flagged](docs/assets/scene.svg)

## Tonight, in plain words

Every card payment is a fish in a fast river. Almost all of them are ordinary. A tiny fraction are stolen cards, account takeovers, or test charges probing whether a card still works. A human analyst can only look at a small queue each day — so the real questions are: **which transactions deserve that queue, what does a false alarm cost, which attacks are still being missed, and will the model still work next month?**

This repository is built around those questions. The score is the easy part; the decision system around it is the work.

## The scoreboard (both halves)

On a held-out, time-based test fold of synthetic data — 1,216,948 transactions over 90 days, 8,000 cards, 1,500 merchants, 1.71% fraud:

| | |
|---|---|
| Model | XGBoost, 32 causal features |
| **Test PR-AUC** | **0.758** (95% CI 0.746–0.770) |
| Test ROC-AUC | 0.905 |
| Lift, top decile | 8.3× base rate |

At a **1% review rate** (about 130 alerts a day): precision **0.980**, recall **0.582**, 1.02 alerts per catch.

And the half that keeps it honest: **the data above is synthetic**, and one feature (`is_new_device_for_card`, mean |SHAP| 1.21, over five times the next) does a lot of the work — an attacker who reuses a known device degrades this model sharply. Recall by attack pattern ranges from 0.923 (card testing) to 0.000 for deliberately unpatterned fraud, which is a designed floor, not a defect to optimise against.

## Real data: IEEE-CIS

The same pipeline on Vesta's real IEEE-CIS transactions — 590,540 over six months, 3.50% fraud, 503 features — scores **test PR-AUC 0.546** (95% CI 0.528–0.564) against a 0.035 base rate, ROC-AUC 0.908. At a 1% review queue: precision 0.883, recall 0.253. With review capacity unconstrained, the cost-minimising threshold cuts expected fraud and review cost by **49.7%** against having no model, under the stated cost assumptions. The train → test gap is large (0.967 → 0.546), mostly memorisation — named, not hidden. Details: [Real data](#real-data-ieee-cis) in the full documentation below.

## How the watch is kept

`transactions → 32 causal behavioural features (velocity, novelty, entity z-scores) → XGBoost + Isolation Forest + K-Means segmentation → isotonic calibration → cost-based threshold → SHAP explanations → drift monitoring → FastAPI real-time scoring + batch queue`

The rule that matters most: **no leakage**. Every feature uses only the past (`closed='left'` everywhere), enforced by a truncation-invariance test — deleting the future must not change a feature. The Spark feature path is parity-tested against pandas column by column (61 tests in total).

## Try it

```bash
pip install -r requirements.txt
python pipelines/run_training.py            # full run, writes reports/metrics.json
pytest tests/ -v                            # leakage and correctness tests
uvicorn src.serving.api:app --reload        # real-time scoring service
```

Smaller/faster, or the real dataset (manual Kaggle download, not committed):

```bash
python pipelines/run_training.py --cards 1500 --days 60
python pipelines/run_training.py --source ieee --data-dir data
```

## Limitations, stated plainly

- Synthetic data inflates the headline metrics; the IEEE-CIS numbers are the realistic ones.
- Anomaly detection underperforms here (Isolation Forest PR-AUC 0.190 vs the classifier's 0.758 on synthetic; 0.055 vs a 0.035 base rate on IEEE-CIS) — it stays as a check for attack types missing from the labels, not as a detector.
- The bootstrap CI resamples rows independently and is optimistic when fraud arrives in correlated episodes.
- The online feature store is in-process, a stand-in for Redis or a real feature store, with its divergences documented.
- No hyperparameter search; the decision threshold is what was optimised.

---
*Hero image is an illustration created for this project, not a screenshot. Every number above is from this repo's documented results (`reports/metrics.json`, `reports/ieee/metrics.json`).*

## Headline results

Measured on a held-out **time-based** test fold. One run, no cherry-picking: every number
here is reproducible with the command below and is written to `reports/metrics.json`.
Results on the real IEEE-CIS data follow in [Real data](#real-data-ieee-cis).

| | |
|---|---|
| Transactions | 1,216,948 over 90 days, 8,000 cards, 1,500 merchants |
| Fraud rate | 1.71% (20,862 cases) |
| Features | 32, all causal |
| Model | XGBoost, 32 features |
| **Test PR-AUC** | **0.758** (95% CI 0.746–0.770) |
| Test ROC-AUC | 0.905 |
| Lift, top decile | 8.3× base rate |
| Train → test PR-AUC gap | 0.050 |
| Pipeline runtime | ~60s on 4 CPU cores |

At a **1% review rate** — one analyst queue of ~130 alerts/day:

| Review rate | Precision | Recall | Alerts per catch |
|---|---|---|---|
| 0.5% | 1.000 | 0.297 | 1.00 |
| **1.0%** | **0.980** | **0.582** | **1.02** |
| 2.0% | 0.618 | 0.733 | 1.62 |
| 5.0% | 0.275 | 0.817 | 3.63 |

Value-weighted recall at 1% is **0.603** against a count recall of 0.582 — the model skews
slightly toward catching larger fraud, which is what a loss report cares about.

### Honest caveats, stated up front

- **The data is synthetic.** A generator produces it, with four fraud mechanisms and a
  deliberate noise floor. On the real IEEE-CIS data the same pipeline scores lower, as real
  fraud is messier than any generator: see [Real data](#real-data-ieee-cis).
- **One feature does a lot of the work.** SHAP puts `is_new_device_for_card` at a mean
  |SHAP| of 1.21, more than five times the next feature (0.23).
  (The scikit-learn backend, which falls back to permutation importance, agrees: a 0.59
  PR-AUC drop, far ahead of everything else.) That is a
  concentration risk: in production, an attacker who reuses a known device degrades this
  model sharply. It is a property of the generator, and the kind of dependency worth finding
  before deployment rather than after.
- **The train → test gap is real.** XGBoost reaches 0.808 PR-AUC on the training fold and
  0.758 on test. scikit-learn's histogram GBDT (`--backend sklearn`) has a smaller gap
  (0.036) at almost the same test score (0.755). `reports/metrics.json` records which backend
  produced every number.

## Quick start

```bash
pip install -r requirements.txt
python pipelines/run_training.py            # full run, writes reports/metrics.json
pytest tests/ -v                            # leakage and correctness tests
uvicorn src.serving.api:app --reload        # real-time scoring service
```

The training run writes `artifacts/model.pkl` (model, calibrator and the chosen threshold),
and the API loads it at startup, so `/score` makes the same decision the report describes.
Point `FRAUD_MODEL_PATH` at another bundle to serve a different model.

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "transaction_id": "t1", "card_id": "C1", "merchant_id": "M1",
  "merchant_category": "travel", "amount": 950, "country": "MX",
  "channel": "online", "device_id": "D-new", "timestamp": "2025-03-20T03:10:00Z"}'
```

The Spark parity tests need Java and PySpark; they are skipped when either is missing.

```bash
# Smaller/faster run, or a real dataset
python pipelines/run_training.py --cards 1500 --days 60
python pipelines/run_training.py --source ieee --data-dir data
```

**Real datasets** (manual download — neither is committed):
- IEEE-CIS: Kaggle competition `ieee-fraud-detection` → `data/train_transaction.csv`, `data/train_identity.csv`
- ULB: Kaggle dataset `creditcardfraud` → `data/creditcard.csv` (PCA-anonymised, so entity features are skipped)

### IEEE-CIS: what the real-data path adds

Mapping IEEE-CIS onto the canonical schema alone keeps nine of its ~430 columns, and a run on
those scores a test PR-AUC of about 0.14 with either XGBoost or the sklearn GBDT: the model
was never the bottleneck. `src/features/ieee.py` adds the rest back, 471 columns in all:

- **Raw columns from an explicit allow-list**: card and address attributes, distances,
  C1–C14 counts, M1–M9 match flags, V1–V339 and the identity fields. `TransactionDT` is
  left out on purpose: it is a clock, and a split on it does not carry into a later period.
- **Category codes and frequency encodings, fitted on the training fold only** and applied
  unchanged to validation and test, so a value first seen in test gets code −1 and frequency
  0. (Kaggle solutions usually count frequencies over train and test together; that uses the
  test period's distribution, and this pipeline does not.)
- **`D{n}_norm = day − D{n}`**: the D columns are "days since an event" and grow with time;
  subtracting gives the day the event happened, which is stable per account.
- **A better customer key**: `card_id = card1 + addr1 + D1_norm` instead of `card1` alone,
  so velocity and novelty features aggregate over something closer to one account.
- **Missing stays missing**: all three GBDT backends route NaN natively.

The 32 behavioural features are built exactly as before, so the synthetic results above do not
change. A model trained this way writes `artifacts/model_ieee.pkl`, never `model.pkl`: the
real-time API computes only the behavioural features, and refuses a bundle trained on others.

On a full-size file (590,540 rows) the full feature set peaks at about 5.5 GB of memory. On a
machine with 8 GB, `--ieee-features no-v` drops V1–V339 and peaks at about 2.5 GB. `--ieee-features behavioural` reproduces the nine-column
baseline.

---

## The part that matters most: no leakage

Fraud features are almost all entity aggregates — "how much has this card spent today". The
natural pandas idioms for them (`groupby().transform('mean')`, `rolling()` with its default
`closed='right'`) **all include the current row**. On a fraud dataset that leak is
catastrophic and silent: a burst of 15 card-testing transactions makes every member of the
burst look anomalous *because the other 14 are in its own window*. Offline PR-AUC jumps,
production performance does not move.

Every window aggregate here uses `closed='left'`; every cumulative statistic is built from
`cumsum() - current_value`; every "first seen" flag updates its state *after* emitting the
row.

This is enforced by test, not by convention. The central one:

```python
def test_features_are_truncation_invariant(ledger):
    """If a feature uses only the past, deleting the future must not change it."""
```

If any feature depends on data after row *i*, truncating the ledger at *i* changes its value
and the test fails, naming the column and row. Eight more tests cover window arithmetic
against a brute-force recount, novelty flags firing exactly once, and split disjointness.
Beyond leakage, 33 parity tests check the Spark path against pandas column by column, and 8
serving tests replay a ledger through the online feature state and exercise the HTTP API.
Eleven more cover the IEEE-CIS path: the column allow-list, a card key that is never missing,
encodings fitted on the training fold only, an API that refuses an IEEE-trained model, and that
nothing there needs PySpark (61 tests in total).

**Two real bugs this process caught**, both of which would have produced impressive and
worthless numbers:

1. Merchant-compromise fraud is injected 1–14 days *after* the transaction that exposed the
   card. Fraud scheduled from the final fortnight landed beyond the generated window, so the
   tail of the ledger was nothing but fraud — the test fold came out as 58 rows, 100% fraud,
   scoring a meaningless PR-AUC of 1.0. Fixed by generating a wider window and trimming
   both ends (`GeneratorConfig.warmup_days`).
2. Legitimate traffic was given only two devices per card, ever. That made
   `is_new_device_for_card` almost a label — real cardholders replace phones, clear cookies
   and borrow laptops. Adding 9% device churn dropped test PR-AUC from 0.88 to 0.72 on the
   small configuration. The second number is the honest one.

**Five more found by running every path, not just the default one.** The reference run had
been produced without XGBoost, SHAP, PySpark or FastAPI installed, so the Spark features and
the API had never executed. Installing them and writing parity tests turned up:

3. **The API rejected every request.** The request schema was defined inside `create_app`
   under `from __future__ import annotations`, so FastAPI could not resolve it and read the
   JSON body as a query parameter: every valid `POST /score` returned 422. The service had
   no model loader either, so it could only ever answer 503. Fixed both; the pipeline now
   writes a model bundle the service loads.
4. **Spark's weekday was off by one.** Spark's `dayofweek` counts Sunday as 1; pandas counts
   Monday as 0. The Spark path subtracted 1, so `is_weekend` fired on Friday and Saturday.
   The Spark/pandas parity test caught it on every row.
5. **Training/serving skew on the top feature.** The ledger stores a missing device as NaN,
   and the batch path checked `is None`, so the first device-less transaction (an ATM or
   card-present swipe) on every card counted as a "new device". The online path did not do
   this. Replaying a ledger through the online feature state showed the mismatch.
6. **A z-score of −56 million.** Per-card standard deviation was computed from running sums.
   When every prior amount on a card is identical, float cancellation leaves a residue of
   about 1e-7 instead of zero, which slipped past a fixed 1e-9 cut-off. All three paths now
   use the same relative tolerance.
7. **The online merchant history was capped.** `merchant_txn_count_prior` was read off a
   4,096-event deque, so busy merchants would have had their lifetime count truncated online
   but not in batch. Found in review; the count is now a running total.

None of these moved the headline much (test PR-AUC changed by under 0.001). They are the
kind of bug that does not show up in offline metrics and does show up in production.

---

## Architecture

```
src/
├── data/
│   ├── synthetic.py          Transaction generator: 4 fraud mechanisms + noise floor
│   └── loaders.py            Pluggable sources (synthetic | ieee | ulb) → one schema
├── features/
│   ├── behavioral.py         32 causal features: velocity, novelty, entity z-scores
│   ├── ieee.py               IEEE-CIS raw columns, train-fold encodings, D normalisation
│   └── spark_features.py     The same definitions as PySpark window functions
├── models/
│   ├── supervised.py         GBDT + temporal split + imbalance reweighting
│   ├── anomaly.py            Isolation Forest + robust-z (MAD) statistical detection
│   └── segmentation.py       K-Means behavioural segmentation of cardholders
├── evaluation/
│   ├── metrics.py            PR-AUC, lift, operating points, value-weighted recall
│   ├── thresholds.py         Isotonic calibration + cost-based threshold selection
│   ├── statistical_tests.py  Mann-Whitney, two-proportion, chi-square, BH correction
│   └── error_analysis.py     FP/FN root-cause grouping by attack pattern
├── explainability/explain.py SHAP, with permutation-importance fallback
├── monitoring/drift.py       PSI, KS, score drift, performance decay over time
└── serving/
    ├── api.py                FastAPI real-time scoring + online feature state
    └── batch.py              Batch scoring + capacity-capped review queue
```

---

## Findings the pipeline produces

### 1. Recall by attack pattern — where aggregate metrics hide the truth

An overall recall of 0.58 is four very different stories:

| Pattern | Test cases | Recall @1% | Verdict |
|---|---|---|---|
| Card testing | 749 | 0.923 | Working — velocity features express it well |
| Account takeover | 887 | 0.717 | Partial |
| Merchant compromise | 893 | 0.534 | Partial — needs merchant-side signal |
| Unpatterned | 572 | 0.000 | **Irreducible** |

The last row is the useful one. That fraud is injected with no learnable signature — a
stolen card used once, carefully, at an ordinary merchant for an ordinary amount. Its recall
is the designed floor, not a defect, and the correct engineering decision is to stop
optimising against it. Mistaking an irreducible floor for a feature gap is the standard way
modelling effort gets wasted.

### 2. Segment fraud rates justify per-segment thresholds

K-Means on cardholder behaviour, with fraud rates tested against the pooled remainder and
Benjamini-Hochberg-corrected:

| Segment | Cards | Median txns | Test fraud rate | Rate ratio | Significant |
|---|---|---|---|---|---|
| 3 — dormant | 673 | 18 | 5.04% | 3.09× | yes |
| 0 — light | 1,631 | 45 | 3.07% | 1.98× | yes |
| 2 — moderate | 2,161 | 89 | 1.90% | 1.18× | yes |
| 4 — frequent | 2,058 | 112 | 1.62% | 0.94× | no |
| 1 — heavy | 1,477 | 205 | 1.13% | 0.56× | yes |

Low-activity cards carry ~4.5× the fraud rate of heavy users. A single global threshold
under-serves them, which is the argument for segment-specific thresholds.

**On choosing k:** silhouette peaks at k=2, the usual outcome on heavy-tailed behavioural
data, and splits cards into little more than "active" and "inactive". k=5 was chosen as the
largest k where every segment stays big enough to set a threshold on and the segments
describe recognisable populations. That is a judgement call and is labelled as one in the
code rather than presented as an optimum.

### 3. The threshold is an economic choice, not an F1 maximum

Maximising F1 silently asserts that a false positive and a false negative cost the same.
In payments they differ by an order of magnitude and the false-negative cost is
*per-transaction*, so the optimum cannot be read off a PR curve.

`CostModel` states the assumptions — 85% fraud loss rate, $4.50 review cost, $22
false-decline cost, 60% decline rate on alert — and `expected_cost_curve` evaluates realised
cost row by row against held-out labels.

Because the classifier is trained with a reweighted loss, its scores rank well but are
**not probabilities**. Expected-cost arithmetic multiplies a probability by an amount, so
isotonic calibration is fitted on the validation fold first. Isotonic over Platt because the
distortion from reweighting is monotone but not sigmoid-shaped.

Sensitivity to the softest input — the $22 false-decline cost, which is an estimate with
wide error bars:

| False-decline cost | Alert rate | Precision | Recall |
|---|---|---|---|
| $11 (0.5×) | 1.79% | 0.691 | 0.714 |
| $22 (1×) | 1.33% | 0.860 | 0.658 |
| $44 (2×) | 1.27% | 0.884 | 0.647 |
| $88 (4×) | 1.18% | 0.922 | 0.625 |

An 8× swing in the assumption moves the alert rate by about a third and recall by 9 points. Stable
enough that the choice is defensible; not so stable that the number can be ignored.

### 4. Interpretable flags, including one that does not work

Statistical flags are reported next to the learned score, because an analyst needs a reason
in words:

| Flag | Fires on | Fraud rate when fired |
|---|---|---|
| Velocity burst (≥5 txns/hour) | 0.24% | **99.5%** |
| Geography jump (<6h) | 0.07% | 52.6% |
| Amount outlier (robust z > 3.5) | 4.90% | 3.4% |
| Merchant spike | 0.50% | 0.2% |

The merchant-spike flag is reported because it was built and measured, and it is close to
useless as specified — its threshold sits at the 99.5th percentile of a feature whose
high values are mostly just popular merchants. Keeping a negative result visible is cheaper
than letting someone rebuild it.

Robust z-score uses median and MAD rather than mean and standard deviation: a card whose
history already contains fraud has an inflated standard deviation, which masks exactly the
transactions you want to find. MAD has a 50% breakdown point; standard deviation has none.

### 5. Monitoring that does not wait for labels

Chargebacks take 30–90 days, so measured performance decay arrives after the losses are
booked. The monitoring is ordered by how early it fires: score-distribution drift (no labels
needed) → feature drift, to localise the cause → performance decay, which is what you care
about and see last.

A feature is only flagged when **both** PSI ≥ 0.10 and KS p < 0.01: at 180k rows KS alone
detects commercially irrelevant shifts.

Train → test score drift on this run is PSI 0.121 ("moderate") with KS p ≈ 0, up from
PSI 0.038 with scikit-learn's GBDT. Most of that is not drift: XGBoost is more confident on
the rows it was trained on (mean score 0.157 on train against 0.134 on test), so scores on
the training fold make a biased reference. In production the reference distribution should
be scores on a held-out window, which is what the validation fold is for here.

---

## Design decisions worth defending

Each of these is a place where the obvious choice is wrong, and the reasoning is written in
the module docstring rather than left implicit.

| Decision | Why not the default |
|---|---|
| Temporal split | A random split puts the same attack episode on both sides of the boundary. Fraud arrives in correlated bursts, so random CV scores partly-memorised episodes. |
| Reweighting, not SMOTE | At 1.7% positives with correlated entity-aggregate features, synthetic minority points land *between* real fraud rows and make the boundary look cleaner than it is. |
| PR-AUC over ROC-AUC | At a 1.7% base rate, ROC-AUC is dominated by true negatives and stays comfortable while usable precision is poor. |
| Isotonic calibration | Reweighting leaves scores non-probabilistic. Any expected-loss arithmetic on uncalibrated scores is nonsense. |
| Metrics always at a review volume | A fraud team reviews a fixed number of alerts. "Precision 0.98" means nothing without the alert rate. |
| BH correction | Screening 32 features at α=0.05 yields ~1.6 false positives by construction. FDR is the right target for screening; Bonferroni is too conservative when several effects are real. |
| Effect size next to every p-value | At n=850k almost everything is significant. Rank-biserial correlation separates "not zero" from "worth acting on". |
| Capacity-constrained threshold | Review capacity is usually the binding constraint, and a cost-optimal threshold that floods an unstaffable queue is not an answer. |
| `closed='left'` everywhere | The pandas default includes the current row. See the leakage section. |
| Unsupervised layer fitted on train only | Fitting "normal" on all data lets the future define the baseline — a quiet leak. |

---

## Known limitations

- **Synthetic data inflates the metrics.** Stated above and worth repeating.
- **Anomaly detection underperforms badly here** — Isolation Forest reaches PR-AUC 0.190
  against the classifier's 0.758. That is expected and not a defect: it is label-free, so its
  value is covering attacks absent from the training labels, which a dataset whose patterns
  are all represented in training cannot demonstrate. Showing it as a win would require a
  held-out novel attack type.
- **The bootstrap CI is optimistic.** It resamples rows independently, which understates
  uncertainty when fraud arrives in correlated episodes. A block bootstrap over time would be
  stricter.
- **The online feature store is in-process.** `FeatureState` in `serving/api.py` is a
  stand-in for Redis or a real feature store, and documents its two known divergences from
  the batch path (a 512-event cap per card, and append-not-insert on out-of-order arrivals)
  rather than hiding them. `tests/test_serving.py` replays a ledger through it and asserts it
  reproduces the batch features exactly; the right long-term fix is one shared feature
  library called by both paths.
- **The Spark path is tested, not run by the pipeline.** `spark_features.py` expresses the
  same definitions as window functions, with the `rangeBetween(-86400, -1)` boundary that
  corresponds to `closed='left'`. The pipeline trains on the pandas features;
  `tests/test_spark_parity.py` proves the Spark output matches them column by column on a
  sample ledger, in local mode rather than on a cluster.
- **No hyperparameter search.** Defaults are sensible starting points, not tuned values. The
  decision threshold is what was optimised, because it moves the business outcome far more
  than tree depth does.

---

## Reproducibility

`reports/metrics.json` carries the full reference run: every metric above, the exact
arguments, Python version, and the installed version of every relevant package — including
which gradient-boosting backend produced the numbers. All randomness is seeded.
