"""Lambda: обслуговувальний шар (serving layer).

Об'єднує пакетне подання (точне, але із запізненням) і швидке (свіже, наближене):
хвилини до межі пакетного перерахунку беруться з batch, після неї — зі speed.

Запуск:  .venv/bin/python serving_layer.py
"""
import json
import os

from pyspark.sql import functions as F

from common import LAKE, spark


def main():
    s = spark("lambda-serving-layer")
    s.sparkContext.setLogLevel("WARN")

    with open(os.path.join(LAKE, "gold", "batch_cutoff.json")) as f:
        cutoff = json.load(f)["cutoff"]

    batch = (s.read.parquet(os.path.join(LAKE, "gold", "batch_minute_agg"))
             .filter(F.col("minute") < F.lit(cutoff).cast("timestamp"))
             .withColumn("source", F.lit("batch")))
    speed = (s.read.parquet(os.path.join(LAKE, "speed", "minute_agg"))
             .filter(F.col("minute") >= F.lit(cutoff).cast("timestamp"))
             .withColumn("source", F.lit("speed")))
    view = batch.unionByName(speed)

    print("Межа batch/speed:", cutoff)
    print("Найактивніші вікі за весь час:")
    (view.groupBy("wiki").agg(F.sum("edits").alias("edits"), F.sum("bot_edits").alias("bot_edits"))
     .withColumn("bot_share", F.round(F.col("bot_edits") / F.col("edits"), 3))
     .orderBy(F.desc("edits")).show(10, truncate=False))

    print("Звідки взято хвилини:")
    view.groupBy("source").agg(F.count("*").alias("rows"), F.min("minute"), F.max("minute")).show(truncate=False)

    view.orderBy("minute", "wiki").toPandas().to_csv(os.path.join(LAKE, "gold", "serving_view.csv"), index=False)


if __name__ == "__main__":
    main()
