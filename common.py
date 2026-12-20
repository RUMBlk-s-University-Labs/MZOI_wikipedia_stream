"""Спільні налаштування й перетворення для всіх Spark-задач."""
import os

from pyspark.sql import SparkSession, DataFrame, functions as F, types as T

BASE = os.path.dirname(os.path.abspath(__file__))
LAKE = os.path.join(BASE, "lake")          # озеро даних: bronze / silver / gold
CHECKPOINTS = os.path.join(BASE, "checkpoints")
KAFKA = os.environ.get("KAFKA", "localhost:9092")
TOPIC = "wiki.recentchange"

# Схема JSON-повідомлення, яке записується producer.py
EVENT_SCHEMA = T.StructType([
    T.StructField("id", T.LongType()),
    T.StructField("event_id", T.StringType()),
    T.StructField("ts", T.LongType()),
    T.StructField("wiki", T.StringType()),
    T.StructField("type", T.StringType()),
    T.StructField("namespace", T.IntegerType()),
    T.StructField("title", T.StringType()),
    T.StructField("user", T.StringType()),
    T.StructField("bot", T.BooleanType()),
    T.StructField("minor", T.BooleanType()),
    T.StructField("patrolled", T.BooleanType()),
    T.StructField("len_old", T.IntegerType()),
    T.StructField("len_new", T.IntegerType()),
    T.StructField("comment", T.StringType()),
])


def spark(app: str) -> SparkSession:
    return (SparkSession.builder.appName(app)
            .master("local[*]")
            .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.6")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate())


def parse_kafka(raw: DataFrame) -> DataFrame:
    """Kafka value (JSON) -> колонки події + час події як timestamp."""
    return (raw.select(F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"),
                       F.col("partition"), F.col("offset"))
            .select("e.*", "partition", "offset")
            .withColumn("event_time", F.to_timestamp(F.from_unixtime("ts"))))


def to_silver(df: DataFrame) -> DataFrame:
    """Прибираємо та розглядаємо ознаки. Та сама логіка як для шару Lambda так і для
    шару Kappa."""
    return (df
            .filter(F.col("event_id").isNotNull() & F.col("ts").isNotNull())
            .withColumn("len_old", F.coalesce("len_old", F.lit(0)))
            .withColumn("len_new", F.coalesce("len_new", F.lit(0)))
            .withColumn("delta", F.col("len_new") - F.col("len_old"))
            .withColumn("abs_delta", F.abs("delta"))
            .withColumn("is_new_page", (F.col("type") == "new").cast("int"))
            # Анонім: тимчасовий акаунт Вікіпедії (~2026-12345-67, з 2025 року замість IP) або IP-адреса.
            # До 17.12.2026 тут була лише перевірка IP, тому v1/v2 рахували 0 анонімних правок.
            .withColumn("is_anon", F.col("user").rlike(r"^~\d{4}-\d+-\d+$|^(\d{1,3}\.){3}\d{1,3}$|:").cast("int"))
            .withColumn("comment_len", F.length("comment"))
            .withColumn("is_auto_comment", F.col("comment").startswith("/*").cast("int"))
            .withColumn("hour", F.hour("event_time"))
            .withColumn("date", F.to_date("event_time")))


def minute_aggregates(df: DataFrame) -> DataFrame:
    """Gold-вітрина: кількість правок за хвилину для кожної вікі."""
    return (df.groupBy(F.window("event_time", "1 minute").alias("w"), "wiki")
            .agg(F.count("*").alias("edits"),
                 F.sum(F.col("bot").cast("int")).alias("bot_edits"),
                 F.avg("abs_delta").alias("avg_abs_delta"),
                 F.sum("is_new_page").alias("new_pages"))
            .select(F.col("w.start").alias("minute"), "wiki", "edits", "bot_edits",
                    "avg_abs_delta", "new_pages"))
