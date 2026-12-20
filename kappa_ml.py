"""Kappa + ML: застосування зареєстрованих моделей до живого потоку (foreachBatch).

Той самий журнал Kafka, що й у kappa_job.py, обробляють два потокові запити:

1) events  — кожна правка: Silver-ознаки (common.to_silver) + поведінкові ознаки
   користувача, пораховані онлайн зі стану (features.UserState), -> модель
   wiki-bot-classifier@champion -> імовірність, що правку зробив бот.
   Стан користувачів зберігається поруч із чекпойнтом Spark після кожного
   мікропакета; повторно виконаний пакет (після збою) пропускається, тож стан
   не рахується двічі.
2) minutes — хвилинні агрегати логіки Kappa v3 (kappa_job.logic_v2, водяний знак 10 хв):
   кожна закрита хвилина вікі -> z-бали відносно базової лінії вікі з навчання ->
   wiki-rate-anomaly@champion -> позначка аномалії.

Отримання моделей з реєстру MLflow за псевдонімом @champion. Перед кожним мікропакетом
перевіряємо, чи не змінилася версія під псевдонімом: нову модель підхоплюємо без зупинки
потоку. Довідники ознак(кількість вікі-сторінок, базова лінія) читаємо з того ж
MLflow-запуску, що й модель.

Результати: lake/gold/stream_bot_scores/, lake/gold/stream_minute_scores/ (Parquet,
один файл на мікропакет — повторний запис того самого пакета його перезаписує).
Моніторинг: MLflow-експеримент wiki-stream-inference, метрики за кроками = номерами пакетів.

Запуск:  .venv/bin/python kappa_ml.py --earliest [--seconds 900]
"""
import argparse
import os
import pickle
import threading
import time
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import f1_score, precision_score, recall_score

from common import CHECKPOINTS, KAFKA, LAKE, TOPIC, parse_kafka, spark, to_silver
from features import FEATURES, MINUTE_FEATURES, apply_minute_baseline, prepare_edits, user_features_online
from kappa_job import logic_v2

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))

BOT_MODEL, ANOMALY_MODEL = "wiki-bot-classifier", "wiki-rate-anomaly"
THRESHOLD = 0.5        # поріг класу «бот», як під час крос-валідації
SUSPECT = 0.9          # правка без мітки bot але з цією ймовірністю – кандидат у непомічені боти
OUT_EVENTS = os.path.join(LAKE, "gold", "stream_bot_scores")
OUT_MINUTES = os.path.join(LAKE, "gold", "stream_minute_scores")
CP_EVENTS = os.path.join(CHECKPOINTS, "kappa_ml_events")
CP_MINUTES = os.path.join(CHECKPOINTS, "kappa_ml_minutes")
STATE_FILE = os.path.join(CP_EVENTS, "user_state.pkl")

EVENT_COLS = ["event_id", "ts", "event_time", "wiki", "user", "title", "type", "bot", "minor", "namespace",
              "delta", "abs_delta", "is_new_page", "is_anon", "comment_len", "is_auto_comment", "hour"]


class Champion:
    """Модель з реєстру за псевдонімом @champion та довідник ознак з його запуску.
    Оновлюється “на льоту”."""

    def __init__(self, name: str, artifact: str):
        self.name, self.artifact = name, artifact
        self.client = MlflowClient()
        self.version = None
        self.lock = threading.Lock()
        self.refresh()

    def refresh(self) -> bool:
        mv = self.client.get_model_version_by_alias(self.name, "champion")
        if mv.version == self.version:
            return False
        with self.lock:
            self.model = mlflow.sklearn.load_model(f"models:/{self.name}/{mv.version}")
            self.meta = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/features/{self.artifact}")
            old, self.version = self.version, mv.version
        print(f"[{self.name}] версія {old} -> {mv.version}", flush=True)
        return True


def save_atomic(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def write_part(pdf: pd.DataFrame, folder: str, batch_id: int):
    os.makedirs(folder, exist_ok=True)
    pdf.to_parquet(os.path.join(folder, f"part-{batch_id:06d}.parquet"), index=False)


def quality(y, pred) -> dict:
    if len(y) == 0 or y.nunique() < 2:
        return {}
    return {"f1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred)}


class EventScorer:
    """foreachBatch для правок: онлайнові ознаки зі стану -> класифікатор ботів."""

    def __init__(self, client: MlflowClient, run_id: str):
        self.client, self.run_id = client, run_id
        self.champ = Champion(BOT_MODEL, "wiki_freq.json")
        os.makedirs(CP_EVENTS, exist_ok=True)
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "rb") as f:
                self.state = pickle.load(f)
            print(f"Стан відновлено: пакет {self.state['batch_id']}, користувачів {len(self.state['users'])}")
        else:
            # oot – накопичена матриця помилок тільки на подіях, які новіші за навчальні
            # дані
            self.state = {"batch_id": -1, "users": {}, "oot": {"tp": 0, "fp": 0, "fn": 0, "tn": 0}}

    def __call__(self, df, batch_id: int):
        if batch_id <= self.state["batch_id"]:
            print(f"[events] пакет {batch_id} уже оброблено, пропуск", flush=True)
            return
        t0 = time.time()
        self.champ.refresh()
        pdf = df.select(*EVENT_COLS).toPandas()
        if pdf.empty:
            self.state["batch_id"] = batch_id
            save_atomic(self.state, STATE_FILE)
            return

        with self.champ.lock:
            model, meta, version = self.champ.model, self.champ.meta, self.champ.version
        pdf = user_features_online(prepare_edits(pdf, meta["wiki_freq"]), self.state["users"])
        pdf["p_bot"] = model.predict_proba(pdf[FEATURES].astype(float))[:, 1]
        pdf["pred_bot"] = (pdf["p_bot"] >= THRESHOLD).astype(int)
        pdf["model_version"] = int(version)
        pdf["after_training"] = pdf["ts"] > meta["train_max_ts"]
        pdf["batch_id"] = batch_id
        write_part(pdf, OUT_EVENTS, batch_id)

        # метрики якості: мітка bot прикріплена до подій тому якість можна бачити в
        # самому потоці.
        oot = pdf[pdf["after_training"]]
        cm = self.state["oot"]
        cm["tp"] += int(((oot.pred_bot == 1) & (oot.bot == 1)).sum())
        cm["fp"] += int(((oot.pred_bot == 1) & (oot.bot == 0)).sum())
        cm["fn"] += int(((oot.pred_bot == 0) & (oot.bot == 1)).sum())
        cm["tn"] += int(((oot.pred_bot == 0) & (oot.bot == 0)).sum())
        p = cm["tp"] / max(cm["tp"] + cm["fp"], 1)
        r = cm["tp"] / max(cm["tp"] + cm["fn"], 1)
        metrics = {"events": len(pdf), "bot_share_true": pdf.bot.mean(), "bot_share_pred": pdf.pred_bot.mean(),
                   "p_bot_mean": pdf.p_bot.mean(), "events_after_training": len(oot),
                   "suspects_unflagged": int(((pdf.bot == 0) & (pdf.p_bot >= SUSPECT)).sum()),
                   "users_in_state": len(self.state["users"]), "model_version": int(version),
                   "oot_cum_precision": p, "oot_cum_recall": r,
                   "oot_cum_f1": 2 * p * r / (p + r) if p + r else 0.0}
        metrics |= {f"batch_{k}": v for k, v in quality(pdf.bot, pdf.pred_bot).items()}
        metrics |= {f"oot_batch_{k}": v for k, v in quality(oot.bot, oot.pred_bot).items()}

        # фіксуємо стан тільки якщо було успішно записано результат пакета.
        self.state["batch_id"] = batch_id
        save_atomic(self.state, STATE_FILE)

        now = time.time()
        metrics |= {"processing_s": now - t0, "event_lag_s": now - pdf.ts.max()}
        self.client.log_batch(self.run_id, metrics=[
            mlflow.entities.Metric(k, float(v), int(now * 1000), batch_id) for k, v in metrics.items()])
        print(f"[events] пакет {batch_id}: {len(pdf)} правок, з них після навчання {len(oot)}, "
              f"F1(після навчання, накоп.) = {metrics['oot_cum_f1']:.3f}, "
              f"підозрілих без мітки {metrics['suspects_unflagged']}, {metrics['processing_s']:.1f} с", flush=True)


class MinuteScorer:
    """foreachBatch для закритих хвилин: z-бали відносно базової лінії вікі -> IsolationForest."""

    def __init__(self, client: MlflowClient, run_id: str):
        self.client, self.run_id = client, run_id
        self.champ = Champion(ANOMALY_MODEL, "wiki_baseline.json")

    def __call__(self, df, batch_id: int):
        t0 = time.time()
        self.champ.refresh()
        pdf = df.toPandas()
        if pdf.empty:
            return
        with self.champ.lock:
            model, baseline, version = self.champ.model, self.champ.meta, self.champ.version
        scored = apply_minute_baseline(pdf, baseline)   # вікі без базової лінії не рахуються.
        if scored.empty:
            return
        X = scored[MINUTE_FEATURES].astype(float)
        scored["score"] = model.score_samples(X)
        scored["anomaly"] = model.predict(X) == -1
        scored["model_version"] = int(version)
        scored["batch_id"] = batch_id
        write_part(scored, OUT_MINUTES, batch_id)

        now = time.time()
        metrics = {"minutes_closed": len(pdf), "minutes_scored": len(scored),
                   "anomalies": int(scored.anomaly.sum()), "anomaly_model_version": int(version),
                   "minute_processing_s": now - t0,
                   # свіжість: Скільки часу з початку останньої закритої хвилини?
                   "minute_lag_s": now - pd.Timestamp(pdf.minute.max()).tz_localize("UTC").timestamp()}
        self.client.log_batch(self.run_id, metrics=[
            mlflow.entities.Metric(k, float(v), int(now * 1000), batch_id) for k, v in metrics.items()])
        for _, a in scored[scored.anomaly].iterrows():
            print(f"[minutes] АНОМАЛІЯ {a.minute:%H:%M} {a.wiki}: {a.edits} правок, нових сторінок {a.new_pages}, "
                  f"z = ({a.z_log_edits:.1f}, {a.z_bot_share:.1f}, {a.z_log_delta:.1f}, {a.z_new_share:.1f})",
                  flush=True)
        print(f"[minutes] пакет {batch_id}: закрито {len(pdf)} хвилин вікі, оцінено {len(scored)}, "
              f"аномалій {metrics['anomalies']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--earliest", action="store_true", help="почати з початку журналу Kafka (перерахунок)")
    ap.add_argument("--seconds", type=int, default=0, help="скільки секунд працювати (0 — без кінця)")
    ap.add_argument("--trigger", type=int, default=20, help="інтервал мікропакетів, с")
    args = ap.parse_args()

    s = spark("kappa-ml-inference")
    s.sparkContext.setLogLevel("WARN")

    mlflow.set_experiment("wiki-stream-inference")
    client = MlflowClient()
    run = mlflow.start_run(run_name=f"kappa-ml {datetime.now(timezone.utc):%Y-%m-%d %H:%M}Z")
    mlflow.end_run()  # далі пишемо в запуск явно run_id: всі колбеки будуть виконуватися в іншому потоці.
    run_id = run.info.run_id
    events_scorer, minute_scorer = EventScorer(client, run_id), MinuteScorer(client, run_id)
    params = {"bot_model": f"{BOT_MODEL}@champion (v{events_scorer.champ.version} на старті)",
                               "anomaly_model": f"{ANOMALY_MODEL}@champion (v{minute_scorer.champ.version} на старті)",
                               "threshold": THRESHOLD, "suspect_threshold": SUSPECT,
                               "starting_offsets": "earliest" if args.earliest else "latest",
                               "trigger_s": args.trigger, "watermark": "10 minutes"}
    client.log_batch(run_id, params=[mlflow.entities.Param(k, str(v)) for k, v in params.items()])

    def source():
        return (s.readStream.format("kafka")
                .option("kafka.bootstrap.servers", KAFKA)
                .option("subscribe", TOPIC)
                .option("startingOffsets", "earliest" if args.earliest else "latest")
                .option("maxOffsetsPerTrigger", 20000)
                .load())

    # 1) правки: та сама очистка, що й у Kappa v3, дедуплікація з водяним знаком (обмежений стан)
    events = (to_silver(parse_kafka(source()))
              .withWatermark("event_time", "10 minutes")
              .dropDuplicates(["event_id", "event_time"]))
    q_events = (events.writeStream.foreachBatch(events_scorer)
                .option("checkpointLocation", CP_EVENTS)
                .trigger(processingTime=f"{args.trigger} seconds")
                .queryName("ml_events").start())

    # 2) Хвилини: логіка Kappa v3 без змін; в режимі append приходять тільки закриті
    # хвилини.
    q_minutes = (logic_v2(parse_kafka(source())).writeStream.foreachBatch(minute_scorer)
                 .option("checkpointLocation", CP_MINUTES)
                 .outputMode("append")
                 .trigger(processingTime=f"{args.trigger} seconds")
                 .queryName("ml_minutes").start())

    try:
        s.streams.awaitAnyTermination(args.seconds or None)
    finally:
        for q in (q_events, q_minutes):
            q.stop()
        client.set_terminated(run_id)


if __name__ == "__main__":
    main()
