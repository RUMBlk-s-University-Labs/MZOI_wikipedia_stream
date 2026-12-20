"""Перевірка якості даних озера(в дусі Great Expectations, без окремої бібліотеки).

Кожна перевірка – очікування від шару даних: що перевіряється, фактичне значення, поріг,
результат. Групування: повнота, унікальність, допустимі значення, узгодженість між
полями та шарами, обсяг і свіжість.
Результат: таблиця в консолі, lake/gold/dq_report.csv і запуск у MLflow-експерименті data-quality
(метрики dq_* + CSV як артефакт), щоб якість даних відстежувалась поруч із якістю моделей.

Запуск:  .venv/bin/python dq_checks.py
"""
import json
import os
import time

import mlflow
import numpy as np
import pandas as pd

from common import LAKE

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 70)

RESULTS = []


def expect(name, layer, rule, observed, ok, threshold=""):
    RESULTS.append({"check": name, "layer": layer, "rule": rule, "observed": observed,
                    "threshold": threshold, "passed": bool(ok)})


def main():
    bronze = pd.read_parquet(os.path.join(LAKE, "bronze", "events"))
    silver = pd.read_parquet(os.path.join(LAKE, "silver", "events"))
    gold = pd.read_parquet(os.path.join(LAKE, "gold", "batch_minute_agg"))
    kappa = pd.read_parquet(os.path.join(LAKE, "gold", "kappa_v3_minute_agg"))
    with open(os.path.join(LAKE, "gold", "batch_cutoff.json")) as f:
        cutoff = pd.Timestamp(json.load(f)["cutoff"])

    # ---------- Bronze: повнота й унікальність ----------
    for col in ("event_id", "ts", "wiki", "type", "user"):
        rate = bronze[col].isna().mean()
        expect(f"bronze_{col}_not_null", "Bronze", f"{col} заповнено", round(1 - rate, 6),
               rate <= (0.001 if col == "user" else 0), "≥ 99,9 %" if col == "user" else "100 %")
    dup = int(bronze.event_id.duplicated().sum())
    expect("bronze_event_id_unique", "Bronze", "event_id унікальний", dup, dup == 0, "0 дублікатів")

    # Kafka -> Bronze: зсуви кожної партиції без пропусків (жодне повідомлення журналу не втрачено)
    gaps = 0
    for p, g in bronze.groupby("partition"):
        gaps += int(g.offset.max() - g.offset.min() + 1 - g.offset.nunique())
    expect("kafka_to_bronze_offsets_contiguous", "Bronze", "зсуви Kafka в Bronze без пропусків", gaps,
           gaps == 0, "0 пропущених зсувів")

    # ---------- Bronze: допустимі значення ----------
    bad_type = int((~bronze.type.isin(["edit", "new"])).sum())
    expect("bronze_type_valid", "Bronze", "type ∈ {edit, new}", bad_type, bad_type == 0, "0")
    bad_wiki = int((~bronze.wiki.str.fullmatch(r"[a-z0-9_]+")).sum())
    expect("bronze_wiki_format", "Bronze", "код вікі: [a-z0-9_]+", bad_wiki, bad_wiki == 0, "0")
    neg = int(((bronze.len_new < 0) | (bronze.len_old < 0)).sum())
    expect("bronze_lengths_non_negative", "Bronze", "len_old, len_new ≥ 0", neg, neg == 0, "0")
    future = int((bronze.ts > time.time() + 60).sum())
    expect("bronze_ts_not_future", "Bronze", "час події не в майбутньому", future, future == 0, "0")

    # ---------- Bronze: узгодженість полів ----------
    mismatch = int((bronze.len_old.isna() != (bronze.type == "new")).sum())
    expect("bronze_len_old_null_iff_new", "Bronze", "len_old порожнє ⇔ type = new", mismatch, mismatch == 0, "0")

    # ---------- Silver ----------
    expect("silver_event_id_unique", "Silver", "event_id унікальний", int(silver.event_id.duplicated().sum()),
           not silver.event_id.duplicated().any(), "0")
    # Повнота Bronze -> Silver за зсувами Kafka: усе, що було в Bronze на момент пакетного перерахунку
    # (зсув не більший за останній зсув партиції в Silver), має бути в Silver. Події з більшими зсувами
    # дійшли вже після знімка — їх покриває швидкий шар до наступного перерахунку.
    snap = silver.groupby("partition").offset.max()
    in_snap = bronze.offset <= bronze.partition.map(snap)
    missing = len(set(bronze.loc[in_snap, "event_id"]) - set(silver.event_id))
    expect("bronze_to_silver_complete", "Silver", "кожна подія Bronze зі знімка перерахунку є в Silver", missing,
           missing == 0, "0 втрачених")
    late = bronze[~in_snap & (bronze.event_time < cutoff + pd.Timedelta(minutes=1))]
    expect("late_after_batch_snapshot", "Silver", "події, що дійшли після знімка, лише в незакритій хвилині",
           len(late), bool((late.event_time >= cutoff).all()), "усі ≥ cutoff")
    lo = silver.len_old.fillna(0)
    bad_delta = int((silver.delta != silver.len_new - lo).sum())
    expect("silver_delta_consistent", "Silver", "delta = len_new − len_old", bad_delta, bad_delta == 0, "0")
    anon = round(float(silver.is_anon.mean()), 4)
    # регресія: до виправлення правила тимчасових акаунтів тут було 0
    expect("silver_anon_share_positive", "Silver", "частка анонімних правок > 0", anon, anon > 0, "> 0")
    bot = round(float(silver.bot.mean()), 4)
    expect("silver_bot_share_range", "Silver", "частка бот-правок у звичному діапазоні", bot, 0.2 <= bot <= 0.7,
           "0,2–0,7")

    # ---------- Gold: звірка агрегатів ----------
    diff = int(gold.edits.sum() - len(silver))
    expect("gold_edits_reconcile_silver", "Gold", "Σ edits у Gold = кількість подій Silver", diff, diff == 0, "0")
    # Також Kappa v3 проти пакетного шару на закритих хвилинах, що знаходяться в обох
    # таблицях
    common = gold[gold.minute < cutoff].merge(kappa, on=["minute", "wiki"], suffixes=("_b", "_k"))
    same = (common.edits_b == common.edits_k) & (common.bot_edits_b == common.bot_edits_k) & \
           (common.new_pages_b == common.new_pages_k)
    share = round(float(same.mean()), 6) if len(common) else float("nan")
    expect("kappa_v3_equals_batch", "Gold", f"Kappa v3 = batch на {len(common)} спільних хвилинах вікі", share,
           share == 1.0, "100 %")

    # ---------- Обсяг і свіжість ----------
    per_min = bronze.groupby(bronze.event_time.dt.floor("min")).size()
    per_min = per_min.iloc[1:-1]                          # крайні хвилини неповні за визначенням
    base = per_min.rolling(15, center=True, min_periods=5).median()
    low = per_min[per_min < 0.25 * base]
    expect("ingestion_no_gaps", "Bronze", "немає хвилин з обсягом < 25 % ковзної медіани",
           ", ".join(f"{t:%H:%M} ({n})" for t, n in low.items()) or "0", low.empty, "0 хвилин")
    lag = round(time.time() - bronze.ts.max(), 1)
    expect("bronze_freshness", "Bronze", "остання подія в Bronze не старша 2 хв", lag, lag <= 120, "≤ 120 с")

    report = pd.DataFrame(RESULTS)
    out = os.path.join(LAKE, "gold", "dq_report.csv")
    report.to_csv(out, index=False)
    print(f"Bronze: {len(bronze)} подій, Silver: {len(silver)}, Gold: {len(gold)} хвилин вікі, межа {cutoff}")
    print(report[["layer", "check", "observed", "threshold", "passed"]].to_string(index=False))
    print(f"\nПройдено {int(report.passed.sum())} з {len(report)} перевірок")

    mlflow.set_experiment("data-quality")
    with mlflow.start_run(run_name=f"dq {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}Z"):
        mlflow.log_params({"bronze_rows": len(bronze), "silver_rows": len(silver), "batch_cutoff": str(cutoff)})
        mlflow.log_metrics({"checks_passed": int(report.passed.sum()), "checks_failed": int((~report.passed).sum())})
        mlflow.log_metrics({f"dq_{r.check}": float(r.observed) for r in report.itertuples()
                            if isinstance(r.observed, (int, float, np.integer, np.floating))})
        mlflow.log_artifact(out)


if __name__ == "__main__":
    main()
