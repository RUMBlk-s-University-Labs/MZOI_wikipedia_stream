"""Kappa: єдиний потоковий конвеєр замість двох шарів.

Оскільки немає окремого пакетного коду, і нові події, і перерахунок історії обробляються
тим самим потоковим застосунком. Для зміни логіки та перерахунку історії достатньо
запустити нову версію (--version 2) з початку журналу Kafka (--earliest) у нову таблицю,
а як тільки він його наздожене, перемкнути на нього читрів
(kappa_switch.py).

Версії логіки:
  v1 — хвилинні агрегати, водяний знак 2 хв; усунення дублікатів стоїть ДО
       водяного знака, тому стан дедуплікації росте без меж (недолік v1);
  v2 – Водяний знак 10хв (толерантний до пізніх подій), дедуплікація після водяного
       знаку(обмежений стан), нові метрики: анонімні правки, правки статей(0 простір
       імен), малі правки;
  v3 — та сама логіка, що v2, але з виправленим визначенням анонімної правки
       в common.to_silver (тимчасові акаунти «~2026-…»); v2 рахувала їх як 0.

Запуск:  .venv/bin/python kappa_job.py --version 2 --earliest
"""
import argparse
import os

from pyspark.sql import DataFrame, functions as F

from common import CHECKPOINTS, KAFKA, LAKE, TOPIC, minute_aggregates, parse_kafka, spark, to_silver


def logic_v1(events: DataFrame) -> DataFrame:
    return minute_aggregates(
        to_silver(events).dropDuplicates(["event_id", "event_time"])
        .withWatermark("event_time", "2 minutes"))


def logic_v2(events: DataFrame) -> DataFrame:
    silver = (to_silver(events)
              .withWatermark("event_time", "10 minutes")
              .dropDuplicates(["event_id", "event_time"]))
    return (silver.groupBy(F.window("event_time", "1 minute").alias("w"), "wiki")
            .agg(F.count("*").alias("edits"),
                 F.sum(F.col("bot").cast("int")).alias("bot_edits"),
                 F.avg("abs_delta").alias("avg_abs_delta"),
                 F.sum("is_new_page").alias("new_pages"),
                 F.sum("is_anon").alias("anon_edits"),
                 F.sum((F.col("namespace") == 0).cast("int")).alias("article_edits"),
                 F.sum(F.col("minor").cast("int")).alias("minor_edits"))
            .select(F.col("w.start").alias("minute"), "wiki", "edits", "bot_edits", "avg_abs_delta",
                    "new_pages", "anon_edits", "article_edits", "minor_edits"))


LOGIC = {1: logic_v1, 2: logic_v2, 3: logic_v2}  # v3: logic_v2 + виправлений to_silver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1, choices=sorted(LOGIC))
    ap.add_argument("--earliest", action="store_true", help="перерахунок: читати журнал з початку")
    ap.add_argument("--seconds", type=int, default=0)
    args = ap.parse_args()

    s = spark(f"kappa-v{args.version}")
    s.sparkContext.setLogLevel("WARN")

    raw = (s.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA)
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest" if args.earliest else "latest")
           .option("maxOffsetsPerTrigger", 20000)
           .load())

    q = (LOGIC[args.version](parse_kafka(raw)).writeStream.format("parquet")
         .option("path", os.path.join(LAKE, "gold", f"kappa_v{args.version}_minute_agg"))
         .option("checkpointLocation", os.path.join(CHECKPOINTS, f"kappa_v{args.version}"))
         .trigger(processingTime="20 seconds")
         .outputMode("append")
         .start())

    q.awaitTermination(args.seconds or None)
    if args.seconds:
        q.stop()


if __name__ == "__main__":
    main()
