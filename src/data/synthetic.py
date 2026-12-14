"""
Synthetic payment-transaction generator.

Why synthetic data is the default here
--------------------------------------
The IEEE-CIS and ULB credit-card datasets are the usual benchmarks, but both
require a download that is not always available (Kaggle auth, ~600MB). This
generator produces a dataset with the properties that actually matter for
building and defending a fraud system:

  * severe class imbalance (~1.5% positives)
  * a *temporal* structure, so time-based validation is meaningful and
    leakage is a real risk you have to engineer around
  * several distinct fraud mechanisms, so error analysis has something to find
  * an irreducible noise floor of unpatterned fraud, so metrics do not
    saturate at an unrealistic 0.99

Swap in a real dataset with `src.data.loaders.load_transactions(source=...)`.
The downstream pipeline does not care which source produced the frame.

Fraud mechanisms modelled
-------------------------
1. ``card_testing``       -- bursts of tiny authorisations used to check
                             whether a stolen card number is live. Detectable
                             from velocity features.
2. ``account_takeover``   -- a few high-value transactions from a new device
                             and a new geography. Detectable from amount
                             z-score and geography-change features.
3. ``merchant_compromise``-- a merchant is breached; cards that transacted
                             there are hit later, with ordinary amounts and
                             ordinary geography. Deliberately *hard* to catch
                             from card-level features alone -- this is what
                             drives the false-negative analysis.
4. ``unpatterned``        -- fraud with no learnable signature. Sets a
                             ceiling on achievable recall, which is honest.

The ``fraud_pattern`` column is a label for analysis only. It is dropped
before feature engineering and must never be used as a predictor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "fuel", "pharmacy", "electronics",
    "apparel", "travel", "entertainment", "digital_goods", "home_improvement",
    "rideshare", "subscription",
]

# Categories that are over-represented in card-testing attacks, because they
# accept small online authorisations with little friction.
TESTING_FRIENDLY = ["digital_goods", "subscription", "entertainment"]

US_STATES = [
    "CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI",
    "WA", "AZ", "MA", "TN", "IN", "MO", "MD", "WI", "CO", "MN",
]

FOREIGN_COUNTRIES = ["GB", "DE", "BR", "NG", "RU", "CN", "MX", "RO", "IN", "VN"]


@dataclass
class GeneratorConfig:
    """Knobs for the generator. Defaults produce ~250k rows over 90 days."""

    n_cards: int = 8_000
    n_merchants: int = 1_500
    n_days: int = 90
    start_date: str = "2025-01-01"
    target_fraud_rate: float = 0.015
    seed: int = 42

    # Burn-in period, trimmed off before the ledger is returned.
    #
    # Two edge effects make the raw window unusable at its boundaries:
    #
    #  * merchant-compromise fraud is injected 1-14 days *after* the exposing
    #    transaction, so fraud scheduled from the final fortnight lands beyond
    #    the window. Left in, the tail of the ledger is nothing but fraud and
    #    any time-based test fold scores a meaningless PR-AUC of 1.0.
    #  * the same mechanism means the opening fortnight has artificially
    #    little compromise fraud, since there is no earlier activity to be
    #    exposed by.
    #
    # Generating a wider window and trimming both ends leaves a stationary
    # interior where the fraud rate does not drift for reasons that have
    # nothing to do with fraud.
    warmup_days: int = 20

    # Relative frequency of each fraud mechanism.
    pattern_mix: dict = field(
        default_factory=lambda: {
            "card_testing": 0.25,
            "account_takeover": 0.22,
            "merchant_compromise": 0.33,
            # A fifth of fraud carries no learnable signature. Real ledgers
            # behave this way -- a stolen card used once, carefully, at an
            # ordinary merchant for an ordinary amount is indistinguishable
            # from a genuine purchase. Keeping this share high stops the
            # dataset from being solvable to a PR-AUC that no production
            # fraud system has ever achieved.
            "unpatterned": 0.20,
        }
    )


class TransactionGenerator:
    """Generates a transaction ledger with injected fraud."""

    def __init__(self, config: GeneratorConfig | None = None):
        self.cfg = config or GeneratorConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        # Activity is generated over a wider span than the window that is
        # returned; see GeneratorConfig.warmup_days.
        self._gen_days = self.cfg.n_days + 2 * self.cfg.warmup_days

    # ------------------------------------------------------------------
    # Entity profiles
    # ------------------------------------------------------------------
    def _build_cards(self) -> pd.DataFrame:
        """Each card gets a stable spending profile.

        The profile is what makes per-card z-scores meaningful: a $400
        transaction is unremarkable for one card and a strong signal for
        another. A model trained on raw amounts alone cannot express that.
        """
        n = self.cfg.n_cards
        rng = self.rng

        # Log-normal spend: most cards cluster low, a long tail spends heavily.
        amount_mu = rng.normal(3.4, 0.55, n)      # exp(3.4) ~ $30 median
        amount_sigma = rng.uniform(0.45, 1.05, n)

        # Transactions per day varies by an order of magnitude across cards.
        daily_rate = rng.gamma(shape=2.2, scale=0.75, size=n).clip(0.08, 12.0)

        # Card tenure in days at the start of the window.
        tenure = rng.integers(30, 2600, n)

        home_state = rng.choice(US_STATES, n)

        # Each card habitually uses a small subset of categories.
        n_pref = rng.integers(2, 6, n)
        preferred = [
            rng.choice(MERCHANT_CATEGORIES, size=k, replace=False) for k in n_pref
        ]

        # Share of a card's spend that happens online.
        online_share = rng.beta(2.0, 3.0, n)

        return pd.DataFrame(
            {
                "card_id": [f"C{i:06d}" for i in range(n)],
                "amount_mu": amount_mu,
                "amount_sigma": amount_sigma,
                "daily_rate": daily_rate,
                "tenure_days": tenure,
                "home_state": home_state,
                "preferred_categories": preferred,
                "online_share": online_share,
            }
        )

    def _build_merchants(self) -> pd.DataFrame:
        n = self.cfg.n_merchants
        rng = self.rng
        category = rng.choice(MERCHANT_CATEGORIES, n)
        # Merchant popularity is heavy-tailed: a few merchants see most volume.
        popularity = rng.pareto(1.4, n) + 1.0
        popularity = popularity / popularity.sum()
        return pd.DataFrame(
            {
                "merchant_id": [f"M{i:05d}" for i in range(n)],
                "merchant_category": category,
                "popularity": popularity,
                "state": rng.choice(US_STATES, n),
            }
        )

    # ------------------------------------------------------------------
    # Legitimate activity
    # ------------------------------------------------------------------
    def _generate_legitimate(
        self, cards: pd.DataFrame, merchants: pd.DataFrame
    ) -> pd.DataFrame:
        """Sample each card's ordinary transactions over the window."""
        rng = self.rng
        n_days = self._gen_days

        # Expected transaction count per card over the whole window.
        counts = rng.poisson(cards["daily_rate"].to_numpy() * n_days)
        counts = np.clip(counts, 1, None)
        total = int(counts.sum())

        card_idx = np.repeat(np.arange(len(cards)), counts)

        # Timestamps: uniform across the window, then shaped by hour-of-day so
        # overnight activity is genuinely rarer (which makes `is_night` a real
        # signal rather than noise).
        day = rng.uniform(0, n_days, total)
        hour_weights = np.array(
            [0.4, 0.25, 0.18, 0.15, 0.18, 0.35, 0.7, 1.1, 1.3, 1.4, 1.5, 1.6,
             1.7, 1.6, 1.5, 1.5, 1.6, 1.7, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6]
        )
        hour_weights = hour_weights / hour_weights.sum()
        hour = rng.choice(24, size=total, p=hour_weights)
        minute = rng.integers(0, 60, total)
        second = rng.integers(0, 60, total)
        offset_seconds = (
            np.floor(day).astype(np.int64) * 86_400
            + hour.astype(np.int64) * 3_600
            + minute.astype(np.int64) * 60
            + second.astype(np.int64)
        )

        # Amounts from each card's own log-normal profile.
        mu = cards["amount_mu"].to_numpy()[card_idx]
        sigma = cards["amount_sigma"].to_numpy()[card_idx]
        amount = np.exp(rng.normal(mu, sigma)).round(2).clip(0.5, 25_000)

        # Merchant choice: weighted by popularity, then biased toward the
        # card's preferred categories.
        merchant_idx = rng.choice(
            len(merchants), size=total, p=merchants["popularity"].to_numpy()
        )
        merchant_cat = merchants["merchant_category"].to_numpy()[merchant_idx]

        pref_sets = cards["preferred_categories"].tolist()
        in_pref = np.array(
            [merchant_cat[i] in pref_sets[card_idx[i]] for i in range(total)]
        )
        # Resample ~60% of off-profile transactions toward a preferred category.
        resample = (~in_pref) & (rng.random(total) < 0.6)
        if resample.any():
            cat_to_merchants = {
                c: np.flatnonzero(merchants["merchant_category"].to_numpy() == c)
                for c in MERCHANT_CATEGORIES
            }
            for i in np.flatnonzero(resample):
                chosen_cat = pref_sets[card_idx[i]][
                    rng.integers(len(pref_sets[card_idx[i]]))
                ]
                pool = cat_to_merchants[chosen_cat]
                merchant_idx[i] = pool[rng.integers(len(pool))]

        online_share = cards["online_share"].to_numpy()[card_idx]
        is_online = rng.random(total) < online_share
        channel = np.where(is_online, "online", "pos")
        # A small slice of in-person activity is ATM withdrawals.
        atm = (~is_online) & (rng.random(total) < 0.04)
        channel = np.where(atm, "atm", channel)

        # Geography: mostly the card's home state; occasional real travel.
        home = cards["home_state"].to_numpy()[card_idx]
        travelling = rng.random(total) < 0.05
        state = np.where(travelling, rng.choice(US_STATES, total), home)
        country = np.full(total, "US", dtype=object)

        # Device identifiers exist only for online transactions. Each card has
        # a couple of habitual devices -- plus genuine churn.
        #
        # The churn rate is the single most important realism knob in this
        # generator. Without it, a legitimate transaction essentially never
        # comes from an unrecognised device, so `is_new_device_for_card`
        # separates fraud from non-fraud almost perfectly and the whole
        # problem collapses into one feature. Real cardholders replace phones,
        # clear cookies, travel with a laptop and buy from a partner's tablet,
        # so "new device" is a weak signal in production and has to be a weak
        # signal here too.
        dev_slot = rng.integers(0, 2, total)
        fresh_device = rng.random(total) < 0.09
        habitual = np.array(
            [f"D{card_idx[i]:06d}_{dev_slot[i]}" for i in range(total)], dtype=object
        )
        unfamiliar = np.array(
            [f"DN{v:07d}" for v in rng.integers(0, 10**7, total)], dtype=object
        )
        device = np.where(is_online, np.where(fresh_device, unfamiliar, habitual), None)

        return pd.DataFrame(
            {
                "offset_seconds": offset_seconds,
                "card_id": cards["card_id"].to_numpy()[card_idx],
                "merchant_id": merchants["merchant_id"].to_numpy()[merchant_idx],
                "merchant_category": merchants["merchant_category"].to_numpy()[
                    merchant_idx
                ],
                "amount": amount,
                "country": country,
                "state": state,
                "channel": channel,
                "device_id": device,
                "is_fraud": 0,
                "fraud_pattern": "none",
            }
        )

    # ------------------------------------------------------------------
    # Fraud injection
    # ------------------------------------------------------------------
    def _inject_fraud(
        self, legit: pd.DataFrame, cards: pd.DataFrame, merchants: pd.DataFrame
    ) -> pd.DataFrame:
        """Create fraudulent transactions and append them to the ledger."""
        rng = self.rng
        cfg = self.cfg
        target_n = int(len(legit) * cfg.target_fraud_rate / (1 - cfg.target_fraud_rate))
        mix = cfg.pattern_mix

        card_lookup = cards.set_index("card_id")
        merchant_arr = merchants["merchant_id"].to_numpy()
        merchant_cat_arr = merchants["merchant_category"].to_numpy()
        testing_pool = np.flatnonzero(np.isin(merchant_cat_arr, TESTING_FRIENDLY))

        frames = []

        # -- 1. Card testing -------------------------------------------------
        n_target = int(target_n * mix["card_testing"])
        n_episodes = max(1, n_target // 10)
        victims = rng.choice(cards["card_id"].to_numpy(), n_episodes, replace=False)
        rows = []
        for card in victims:
            burst = int(rng.integers(4, 21))
            t0 = int(rng.uniform(0, self._gen_days) * 86_400)
            # Tight inter-arrival times are the defining signature.
            gaps = np.cumsum(rng.integers(20, 300, burst))
            picks = rng.choice(testing_pool, burst)
            for j in range(burst):
                rows.append(
                    {
                        "offset_seconds": t0 + int(gaps[j]),
                        "card_id": card,
                        "merchant_id": merchant_arr[picks[j]],
                        "merchant_category": merchant_cat_arr[picks[j]],
                        "amount": round(float(rng.uniform(0.5, 14.99)), 2),
                        "country": "US",
                        "state": str(rng.choice(US_STATES)),
                        "channel": "online",
                        "device_id": f"DX{rng.integers(10**6):06d}",
                        "is_fraud": 1,
                        "fraud_pattern": "card_testing",
                    }
                )
        frames.append(pd.DataFrame(rows))

        # -- 2. Account takeover ---------------------------------------------
        n_target = int(target_n * mix["account_takeover"])
        n_episodes = max(1, n_target // 3)
        victims = rng.choice(cards["card_id"].to_numpy(), n_episodes, replace=False)
        rows = []
        for card in victims:
            prof = card_lookup.loc[card]
            burst = int(rng.integers(2, 7))
            t0 = int(rng.uniform(0, self._gen_days) * 86_400)
            gaps = np.cumsum(rng.integers(300, 7_200, burst))
            # 3x-12x the card's own median spend.
            base = float(np.exp(prof["amount_mu"]))
            foreign = rng.random() < 0.55
            ctry = str(rng.choice(FOREIGN_COUNTRIES)) if foreign else "US"
            st = "--" if foreign else str(rng.choice(US_STATES))
            dev = f"DX{rng.integers(10**6):06d}"
            picks = rng.integers(0, len(merchant_arr), burst)
            for j in range(burst):
                rows.append(
                    {
                        "offset_seconds": t0 + int(gaps[j]),
                        "card_id": card,
                        "merchant_id": merchant_arr[picks[j]],
                        "merchant_category": merchant_cat_arr[picks[j]],
                        "amount": round(base * float(rng.uniform(2.0, 6.0)), 2),
                        "country": ctry,
                        "state": st,
                        "channel": "online",
                        "device_id": dev,
                        "is_fraud": 1,
                        "fraud_pattern": "account_takeover",
                    }
                )
        frames.append(pd.DataFrame(rows))

        # -- 3. Merchant compromise ------------------------------------------
        # Cards that used a breached merchant get hit 1-14 days later, with
        # ordinary amounts and ordinary geography. Card-level features give
        # little warning; catching these needs merchant-level signal.
        n_target = int(target_n * mix["merchant_compromise"])
        rows = []
        breached = rng.choice(merchant_arr, size=max(1, cfg.n_merchants // 25),
                              replace=False)
        legit_by_merchant = legit.groupby("merchant_id", observed=True)
        produced = 0
        for m in breached:
            if produced >= n_target:
                break
            try:
                exposed = legit_by_merchant.get_group(m)
            except KeyError:
                continue
            if len(exposed) < 5:
                continue
            # A breach exposes a share of the merchant's card base, so the
            # number of victims scales with the merchant's volume. A flat cap
            # here starves the pattern at scale: with a fixed 3-40 victims per
            # breach the mechanism produced ~2% of fraud against a 33% target,
            # leaving too few cases in the test fold to estimate recall from.
            share = float(rng.uniform(0.05, 0.35))
            take = int(np.clip(len(exposed) * share, 3, 2_000))
            take = min(len(exposed), take)
            sample = exposed.sample(take, random_state=int(rng.integers(10**6)))
            for _, src in sample.iterrows():
                prof = card_lookup.loc[src["card_id"]]
                delay = int(rng.uniform(1, 14) * 86_400)
                pick = int(rng.integers(0, len(merchant_arr)))
                rows.append(
                    {
                        "offset_seconds": int(src["offset_seconds"]) + delay,
                        "card_id": src["card_id"],
                        "merchant_id": merchant_arr[pick],
                        "merchant_category": merchant_cat_arr[pick],
                        # Only mildly elevated -- deliberately subtle.
                        "amount": round(
                            float(np.exp(prof["amount_mu"])) * float(rng.uniform(0.8, 2.5)), 2
                        ),
                        "country": "US",
                        "state": prof["home_state"],
                        "channel": str(rng.choice(["online", "pos"])),
                        "device_id": f"D{rng.integers(10**6):06d}_0",
                        "is_fraud": 1,
                        "fraud_pattern": "merchant_compromise",
                    }
                )
                produced += 1
        frames.append(pd.DataFrame(rows))

        # -- 4. Unpatterned ---------------------------------------------------
        # Flip a random sample of otherwise ordinary transactions. Nothing in
        # the features distinguishes these, which caps recall realistically.
        n_target = int(target_n * mix["unpatterned"])
        flip_idx = rng.choice(len(legit), size=min(n_target, len(legit)), replace=False)
        legit.loc[legit.index[flip_idx], "is_fraud"] = 1
        legit.loc[legit.index[flip_idx], "fraud_pattern"] = "unpatterned"

        frames.insert(0, legit)
        return pd.concat([f for f in frames if len(f)], ignore_index=True)

    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        cards = self._build_cards()
        merchants = self._build_merchants()
        legit = self._generate_legitimate(cards, merchants)
        ledger = self._inject_fraud(legit, cards, merchants)

        # Materialise timestamps and sort chronologically. Every downstream
        # step assumes this ordering.
        start = pd.Timestamp(self.cfg.start_date)
        ledger["timestamp"] = start + pd.to_timedelta(
            ledger["offset_seconds"].astype("int64"), unit="s"
        )
        ledger = ledger.drop(columns=["offset_seconds"])
        ledger = ledger.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

        # Trim the burn-in periods off both ends, then re-base timestamps so
        # the returned ledger starts on the configured start_date.
        warm = pd.Timedelta(days=self.cfg.warmup_days)
        window_start = start + warm
        window_end = window_start + pd.Timedelta(days=self.cfg.n_days)
        keep = (ledger["timestamp"] >= window_start) & (ledger["timestamp"] < window_end)
        ledger = ledger.loc[keep].reset_index(drop=True)
        ledger["timestamp"] = ledger["timestamp"] - warm

        ledger.insert(0, "transaction_id", [f"T{i:08d}" for i in range(len(ledger))])

        # Attach card tenure, which a real issuer would know at authorisation.
        ledger = ledger.merge(
            cards[["card_id", "tenure_days", "home_state"]], on="card_id", how="left"
        )
        return ledger


def generate_transactions(config: GeneratorConfig | None = None) -> pd.DataFrame:
    return TransactionGenerator(config).generate()
