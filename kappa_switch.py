"""Kappa: перемикання читачів зі старої версії конвеєра на нову.

Нова версія вважається такою, що наздогнала потік, коли зсуви (offsets), уже
оброблені нею за чекпойнтом Spark, відстають від кінця топіка Kafka не більше
ніж на --lag повідомлень. Остання записана хвилина для цього не годиться:
вона відстає на величину водяного знака навіть тоді, коли весь журнал прочитано.
Тоді покажчик lake/gold/kappa_current.json переводиться на нову таблицю;
старе завдання після цього можна зупинити.

Запуск:  .venv/bin/python kappa_switch.py --old 1 --new 2
"""
import argparse
import json
import os
from datetime import datetime, timezone

from confluent_kafka import Consumer, TopicPartition

from common import CHECKPOINTS, KAFKA, LAKE, TOPIC

POINTER = os.path.join(LAKE, "gold", "kappa_current.json")


def processed_offsets(version: int) -> dict:
    """Останні зсуви, які поточне завдання вже обробило (з чекпоінту)."""
    d = os.path.join(CHECKPOINTS, f"kappa_v{version}", "offsets")
    if not os.path.isdir(d):
        return {}
    last = max((f for f in os.listdir(d) if f.isdigit()), key=int, default=None)
    if last is None:
        return {}
    with open(os.path.join(d, last)) as f:
        lines = f.read().splitlines()
    return {int(p): o for p, o in json.loads(lines[-1])[TOPIC].items()}


def end_offsets() -> dict:
    c = Consumer({"bootstrap.servers": KAFKA, "group.id": "kappa-switch-check"})
    meta = c.list_topics(TOPIC, timeout=10).topics[TOPIC].partitions
    ends = {p: c.get_watermark_offsets(TopicPartition(TOPIC, p), timeout=10)[1] for p in meta}
    c.close()
    return ends


def lag(version: int, ends: dict) -> int:
    done = processed_offsets(version)
    return sum(ends[p] - done.get(p, 0) for p in ends)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=int, default=1)
    ap.add_argument("--new", type=int, default=2)
    ap.add_argument("--lag", type=int, default=2000, help="допустиме відставання, повідомлень")
    args = ap.parse_args()

    ends = end_offsets()
    print("Кінець журналу Kafka:", ends, "усього", sum(ends.values()))
    lag_old, lag_new = lag(args.old, ends), lag(args.new, ends)
    print(f"v{args.old}: не прочитано {lag_old} повідомлень")
    print(f"v{args.new}: не прочитано {lag_new} повідомлень")
    if lag_new > args.lag:
        print(f"v{args.new} ще не наздогнала потік, читачі лишаються на v{args.old}")
        return
    with open(POINTER, "w") as f:
        json.dump({"version": args.new, "table": f"kappa_v{args.new}_minute_agg",
                   "switched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, f)
    print(f"Перемкнуто: читачі тепер на kappa_v{args.new}_minute_agg; v{args.old} можна зупиняти")


if __name__ == "__main__":
    main()
