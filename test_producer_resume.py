"""Перевірка producer.py – відновлення SSE-потоку з Last-Event-ID без втрат і
повторів.

Читає 300 подій, «обриває» з'єднання, через 5 с продовжує з Last-Event-ID і порівнює:
повтори, час останньої події до обриву й першої після, а також перше підключення без заголовка.
До Kafka нічого не пише
"""
import sys, json, requests, producer

sys.path.insert(0, __import__("os").path.dirname(__file__))
url = producer.STREAM_URL

ids, last_id, pend = [], None, None
r = requests.get(url, headers=producer.HEADERS, stream=True, timeout=60)
for line in r.iter_lines(decode_unicode=True):
    if line.startswith("id: "): pend = line[4:]
    elif line.startswith("data: "):
        e = json.loads(line[6:]); ids.append(e["meta"]["id"]); last_id = pend; last_dt = e["meta"]["dt"]
        if len(ids) == 300: break
r.close()

print("до обриву:", len(ids), "подій")

import time; time.sleep(5)  # за 5 секунд у потоці виникає приблизно 120 нових подій.

h = dict(producer.HEADERS); h["Last-Event-ID"] = last_id
r = requests.get(url, headers=h, stream=True, timeout=60)
after = []
for line in r.iter_lines(decode_unicode=True):
    if line.startswith("data: "):
        e = json.loads(line[6:]); after.append((e["meta"]["id"], e["meta"]["dt"]))
        if len(after) == 300: break
r.close()

print("повтори вже прочитаних:", sum(1 for i, _ in after if i in set(ids)))
print("остання до обриву:", last_dt, "| перша після відновлення:", after[0][1])

r = requests.get(url, headers=producer.HEADERS, stream=True, timeout=60)
for line in r.iter_lines(decode_unicode=True):
    if line.startswith("data: "):
        print("без Last-Event-ID перша подія:", json.loads(line[6:])["meta"]["dt"]); break
r.close()
