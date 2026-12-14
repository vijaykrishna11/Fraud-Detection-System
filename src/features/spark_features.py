"""
PySpark implementation of the behavioural aggregates.

Why this exists
---------------
The pandas path in ``behavioral.py`` holds the whole ledger in memory. That is
correct for a few hundred thousand rows and wrong for a few hundred million,
which is the order of magnitude a card issuer actually processes. This module
expresses the same window features as Spark SQL window functions so the
feature definitions survive the move to a cluster.

The translation is not mechanical, and the interesting part is the boundary
condition. In pandas, ``rolling(window, closed='left')`` excludes the current
row. The Spark equivalent is a ``rangeBetween`` frame that ends at ``-1``
seconds rather than ``currentRow``:

    .rangeBetween(-86400, -1)

Getting this wrong is the single most likely way the two paths diverge, and it
diverges *silently* -- both pipelines run, both produce plausible features, and
only the offline metrics move.

A further Spark-specific subtlety: ``rangeBetween`` operates on the ordering
column's numeric value, so the timestamp must be cast to a Unix epoch first.
Ordering by a timestamp type and then writing a range in seconds compiles
without complaint and silently frames by row count on some versions.

Ties: two transactions with identical timestamps are ordered arbitrarily
within a partition. With ``-1`` as the frame end, neither sees the other,
which is the conservative behaviour and matches ``closed='left'``.

Time zone: ``hour`` and ``day_of_week`` are read in the Spark session time
zone, and the pandas path treats timestamps as UTC. Set
``spark.sql.session.timeZone`` to ``UTC`` or the temporal features shift by
the cluster's offset.

Day of week: Spark's ``dayofweek`` counts Sunday as 1, pandas counts Monday as
0. Subtracting 1 is not enough -- it makes Sunday 0, so ``is_weekend``
(``day_of_week >= 5``) fires on Friday and Saturday instead of Saturday and
Sunday. The parity test caught exactly that; the fix is ``(dayofweek + 5) % 7``.

This module is not exercised by the default pipeline, which runs in pandas.
``tests/test_spark_parity.py`` builds the same ledger both ways and asserts
every feature column agrees; it is skipped when PySpark or Java is missing.
"""

from __future__ import annotations

from .behavioral import ZSCORE_REL_TOL


def build_spark_features(df, spark=None):
    """Attach behavioural features to a Spark DataFrame.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        Canonical ledger schema, as produced by ``src.data.loaders``.

    Returns
    -------
    pyspark.sql.DataFrame
        The ledger with feature columns attached.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # rangeBetween frames on the ordering column's numeric value, so the
    # timestamp has to become an epoch second first.
    out = df.withColumn("ts", F.col("timestamp").cast("long"))

    def card_window(seconds: int) -> Window:
        # End the frame one second before the current row: this is the
        # `closed='left'` equivalent and the reason no feature sees its own row.
        return (
            Window.partitionBy("card_id")
            .orderBy("ts")
            .rangeBetween(-seconds, -1)
        )

    for name, seconds in [("1h", 3_600), ("24h", 86_400), ("7d", 7 * 86_400)]:
        w = card_window(seconds)
        out = (
            out.withColumn(f"card_txn_count_{name}", F.coalesce(F.count("amount").over(w), F.lit(0)))
            .withColumn(f"card_amount_sum_{name}", F.coalesce(F.sum("amount").over(w), F.lit(0.0)))
        )

    # Unbounded prior history, for per-card standardisation.
    prior = (
        Window.partitionBy("card_id")
        .orderBy("ts")
        .rowsBetween(Window.unboundedPreceding, -1)
    )
    out = (
        out.withColumn("card_txn_count_prior", F.coalesce(F.count("amount").over(prior), F.lit(0)))
        .withColumn("_mean_prior", F.avg("amount").over(prior))
        .withColumn("_std_prior", F.stddev_samp("amount").over(prior))
    )
    out = out.withColumn(
        "amount_zscore_card",
        F.when(F.col("_std_prior") > ZSCORE_REL_TOL * F.greatest(F.abs(F.col("_mean_prior")), F.lit(1.0)),
               (F.col("amount") - F.col("_mean_prior")) / F.col("_std_prior")).otherwise(F.lit(0.0)),
    ).withColumn(
        "amount_ratio_card_median",
        F.when(F.col("_mean_prior") > 1e-9, F.col("amount") / F.col("_mean_prior")).otherwise(F.lit(1.0)),
    )

    # Recency.
    lag_w = Window.partitionBy("card_id").orderBy("ts")
    out = out.withColumn(
        "seconds_since_last_card_txn",
        F.coalesce(F.col("ts") - F.lag("ts").over(lag_w), F.lit(-1).cast("long")).cast("double"),
    )

    # Novelty: compare the current row's timestamp with the first time this
    # card saw this merchant / device / country. A min over an unbounded
    # *preceding* frame is null on first sight, which is exactly the flag.
    for col, flag in [
        ("merchant_id", "is_new_merchant_for_card"),
        ("merchant_category", "is_new_category_for_card"),
        ("device_id", "is_new_device_for_card"),
        ("country", "is_new_country_for_card"),
    ]:
        w = Window.partitionBy("card_id", col).orderBy("ts").rowsBetween(
            Window.unboundedPreceding, -1
        )
        # A missing value (no device on a card-present swipe) is never "new",
        # matching the pandas and online paths.
        out = out.withColumn(
            flag,
            F.when(F.col(col).isNull(), F.lit(0))
            .when(F.count(col).over(w) > 0, F.lit(0))
            .otherwise(F.lit(1)),
        )

    # Geography change.
    out = (
        out.withColumn("_prev_country", F.lag("country").over(lag_w))
        .withColumn("_prev_state", F.lag("state").over(lag_w))
        .withColumn(
            "country_changed_from_last",
            F.when(F.col("_prev_country").isNull(), F.lit(0))
            .when(F.col("_prev_country") != F.col("country"), F.lit(1))
            .otherwise(F.lit(0)),
        )
        .withColumn(
            "state_changed_from_last",
            F.when(F.col("_prev_state").isNull(), F.lit(0))
            .when(F.col("_prev_state") != F.col("state"), F.lit(1))
            .otherwise(F.lit(0)),
        )
    )

    # Windowed distinct counts. approx_count_distinct is not available as a
    # window function, so this uses collect_set over the frame -- acceptable
    # at a 24h window, and the first thing to replace if it becomes a
    # bottleneck (a HyperLogLog sketch in a stateful streaming job is the
    # production answer).
    w24 = card_window(86_400)
    out = (
        out.withColumn("distinct_merchants_card_24h",
                       F.coalesce(F.size(F.collect_set("merchant_id").over(w24)), F.lit(0)))
        .withColumn("distinct_categories_card_24h",
                    F.coalesce(F.size(F.collect_set("merchant_category").over(w24)), F.lit(0)))
    )

    # Merchant-side aggregates.
    mw = Window.partitionBy("merchant_id").orderBy("ts").rangeBetween(-86_400, -1)
    mprior = Window.partitionBy("merchant_id").orderBy("ts").rowsBetween(
        Window.unboundedPreceding, -1
    )
    out = (
        out.withColumn("merchant_txn_count_24h", F.coalesce(F.count("amount").over(mw), F.lit(0)))
        .withColumn("merchant_distinct_cards_24h",
                    F.coalesce(F.size(F.collect_set("card_id").over(mw)), F.lit(0)))
        .withColumn("merchant_txn_count_prior", F.coalesce(F.count("amount").over(mprior), F.lit(0)))
        .withColumn("_m_mean_prior", F.avg("amount").over(mprior))
    )
    out = out.withColumn(
        "amount_ratio_merchant_median",
        F.when(F.col("_m_mean_prior") > 1e-9, F.col("amount") / F.col("_m_mean_prior")).otherwise(F.lit(1.0)),
    )

    # Temporal and categorical encodings.
    out = (
        out.withColumn("amount_log", F.log1p("amount"))
        .withColumn("hour", F.hour("timestamp"))
        # Spark: Sunday=1..Saturday=7. pandas: Monday=0..Sunday=6.
        .withColumn("day_of_week", (F.dayofweek("timestamp") + F.lit(5)) % F.lit(7))
        .withColumn("is_night", ((F.col("hour") < 6) | (F.col("hour") >= 23)).cast("int"))
        .withColumn("is_weekend", (F.col("day_of_week") >= 5).cast("int"))
        .withColumn("is_online", (F.col("channel") == "online").cast("int"))
        .withColumn("is_atm", (F.col("channel") == "atm").cast("int"))
        .withColumn("is_foreign", (F.col("country") != "US").cast("int"))
        .withColumn("tenure_days", F.coalesce(F.col("tenure_days").cast("double"), F.lit(0.0)))
    )

    drop = ["ts", "_mean_prior", "_std_prior", "_prev_country", "_prev_state", "_m_mean_prior"]
    return out.drop(*drop)
