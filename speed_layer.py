"""Lambda: потокове завантаження й швидкий шар (speed layer).

Один потоковий застосунок Spark Structured Streaming робить дві речі:
1) пише сирі події з Kafka в Bronze (незмінний головний набір даних для пакетного шару);
2) рахує хвилинні агрегати з водяним знаком (watermark) — це швидкий шар.

Запуск:  .venv/bin/python speed_layer.py [--earliest] [--seconds 600]
"""
import argparse
import os

from common import CHECKPOINTS, KAFKA, LAKE, TOPIC, minute_aggregates, parse_kafka, spark, to_silver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--earliest", action="store_true", help="читати Kafka з початку журналу")
    ap.add_argument("--seconds", type=int, default=0, help="скільки секунд працювати (0 — без кінця)")
    args = ap.parse_args()

    s = spark("lambda-speed-layer")
    s.sparkContext.setLogLevel("WARN")

    raw = (s.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA)
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest" if args.earliest else "latest")
           .load())
    events = parse_kafka(raw)

    bronze = (events.writeStream.format("parquet")
              .option("path", os.path.join(LAKE, "bronze", "events"))
              .option("checkpointLocation", os.path.join(CHECKPOINTS, "bronze"))
              .partitionBy("wiki")
              .trigger(processingTime="30 seconds")
              .outputMode("append")
              .start())

    speed = (minute_aggregates(to_silver(events).withWatermark("event_time", "2 minutes"))
             .writeStream.format("parquet")
             .option("path", os.path.join(LAKE, "speed", "minute_agg"))
             .option("checkpointLocation", os.path.join(CHECKPOINTS, "speed"))
             .trigger(processingTime="30 seconds")
             .outputMode("append")
             .start())

    if args.seconds:
        s.streams.awaitAnyTermination(args.seconds)
        bronze.stop()
        speed.stop()
    else:
        s.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
