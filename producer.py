"""Джерело даних: Потік правок Wikimedia EventStreams -> Топік Kafka.

Wikimedia віддає події recentchange через Server-Sent Events (SSE).
Скрипт читає потік, залишає лише потрібні поля й пише кожну подію в Kafka.
Ключ повідомлення — назва вікі (наприклад, ukwiki), тож правки однієї вікі
потрапляють в одну партицію й зберігають порядок.

Запуск:  .venv/bin/python producer.py --limit 20000
"""
import argparse
import json
import time

import requests
from confluent_kafka import Producer

STREAM_URL = "https://stream.wikimedia.org/v2/stream/recentchange"
TOPIC = "wiki.recentchange"
HEADERS = {"User-Agent": "lambda-kappa-coursework/1.0 (student project)"}


def slim(e: dict) -> dict:
    """Залишаємо поля для аналітики та ML."""
    length = e.get("length") or {}
    return {
        "id": e.get("id"),
        "event_id": e.get("meta", {}).get("id"),
        "ts": e.get("timestamp"),            # unix-секунди, час події
        "wiki": e.get("wiki"),
        "type": e.get("type"),               # edit, new, log, categorize
        "namespace": e.get("namespace"),
        "title": e.get("title"),
        "user": e.get("user"),
        "bot": bool(e.get("bot")),           # мітка для класифікації
        "minor": bool(e.get("minor")),
        "patrolled": e.get("patrolled"),
        "len_old": length.get("old"),
        "len_new": length.get("new"),
        "comment": e.get("comment") or "",
    }


def sse_events(url: str):
    """Генератор JSON-подій з SSE-потоку з перепідключенням без втрат.

    Кожна подія SSE має рядок «id:» — позицію в джерелі (топік/партиція/зсув або час).
    Після обриву з'єднання цей id передається в заголовку Last-Event-ID, і EventStreams
    продовжує саме з наступної події. До 17.12.2026 цього не було: перепідключення
    починало з поточного моменту, і події за час обриву втрачались (о 18:15 UTC потік
    за хвилину впав до 57 подій замість ~1450).
    """
    last_id = None
    while True:
        headers = dict(HEADERS)
        if last_id:
            headers["Last-Event-ID"] = last_id
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                r.raise_for_status()
                pending_id = None
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if line.startswith("id: "):
                        pending_id = line[4:]
                    elif line.startswith("data: "):
                        try:
                            event = json.loads(line[6:])
                        except json.JSONDecodeError:
                            continue
                        yield event
                        # запам’ятовуємо тільки після віддачі події далі
                        if pending_id:
                            last_id = pending_id
        except requests.RequestException as err:
            print("Потік обірвався, перепідключення з Last-Event-ID:", err, flush=True)
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--limit", type=int, default=0, help="0 — без обмеження")
    args = ap.parse_args()

    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 50})
    sent, started = 0, time.time()
    for event in sse_events(STREAM_URL):
        if event.get("type") not in ("edit", "new"):
            continue
        rec = slim(event)
        producer.produce(TOPIC, key=rec["wiki"], value=json.dumps(rec, ensure_ascii=False))
        producer.poll(0)
        sent += 1
        if sent % 1000 == 0:
            rate = sent / (time.time() - started)
            print(f"надіслано {sent} подій, {rate:.1f} подій/с")
        if args.limit and sent >= args.limit:
            break
    producer.flush()
    print("Готово, всього:", sent)


if __name__ == "__main__":
    main()
