"""Lambda: batch layer – шар пакетної обробки.

Періодично перебираємо увесь набір даних Bronze та виконуємо наступне:
Bronze -> Silver(очищення, видалення дублікатів, ознаки) -> Gold(хвилинні суми). Повна
заміна результату також призводить до того, що помилки “швидкого шару” з часом
виправляються.

Запуск:  .venv/bin/python batch_layer.py
"""
import json
import os

from pyspark.sql import functions as F

from common import LAKE, minute_aggregates, spark, to_silver


def main():
    s = spark("lambda-batch-layer")
    s.sparkContext.setLogLevel("WARN")

    bronze = s.read.parquet(os.path.join(LAKE, "bronze", "events"))
    print("Bronze, подій:", bronze.count())

    silver = to_silver(bronze.dropDuplicates(["event_id"]))
    silver.write.mode("overwrite").partitionBy("date").parquet(os.path.join(LAKE, "silver", "events"))
    print("Silver, подій після усунення дублікатів:", silver.count())

    gold = minute_aggregates(silver)
    gold.write.mode("overwrite").parquet(os.path.join(LAKE, "gold", "batch_minute_agg"))

    # Межа пакетного подання: хвилини до неї беруться з batch, після — зі speed
    # Рядок формує сам Spark у часовому поясі сесії (UTC), щоб не змішати його з локальним часом Python
    # Остання (неповна) хвилина в пакетне подання не входить — її покриває швидкий шар
    cutoff = silver.agg(F.date_format(F.date_trunc("minute", F.max("event_time")),
                                      "yyyy-MM-dd HH:mm:ss")).first()[0]
    with open(os.path.join(LAKE, "gold", "batch_cutoff.json"), "w") as f:
        json.dump({"cutoff": cutoff}, f)
    print("Пакетне подання оновлено, межа:", cutoff)


if __name__ == "__main__":
    main()
