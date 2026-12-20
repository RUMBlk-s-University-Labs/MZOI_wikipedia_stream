"""Перевірити потоковий інференс (kappa_ml.py) на результатах у lake/gold/stream_*.

1) Узгодженість ознак (training-serving skew): для подій, що були в навчальному Silver,
   онлайнові ознаки зі стану потоку порівнюються з офлайновими (features.add_user_features).
2) Якість на подіях, новіших за навчальні дані (out-of-time), окремо для користувачів,
   яких модель бачила під час навчання, і для нових.
3) Кандидати в непомічені боти: акаунти без мітки bot та високою ймовірністю.
4) Аномалії: чи відтворює потік аномалії з навчання і що він знайшов після нього.

Запуск:  .venv/bin/python ml_stream_check.py   (результат також у lake/gold/ml_stream_check.txt)
"""
import io
import os
from contextlib import redirect_stdout

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from common import LAKE
from features import FEATURES, MINUTE_FEATURES, USER_FEATURES, apply_minute_baseline, add_user_features, prepare_edits

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
pd.set_option("display.width", 200)


def section(title):
    print(f"\n=== {title} ===")


def metrics(d: pd.DataFrame) -> dict:
    return {"правок": len(d), "частка ботів": d.bot.mean(), "F1": f1_score(d.bot, d.pred_bot),
            "precision": precision_score(d.bot, d.pred_bot), "recall": recall_score(d.bot, d.pred_bot),
            "ROC-AUC": roc_auc_score(d.bot, d.p_bot), "PR-AUC": average_precision_score(d.bot, d.p_bot)}


def main():
    stream = pd.read_parquet(os.path.join(LAKE, "gold", "stream_bot_scores"))
    silver = pd.read_parquet(os.path.join(LAKE, "silver", "events"))
    mv = MlflowClient().get_model_version_by_alias("wiki-bot-classifier", "champion")
    meta = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/features/wiki_freq.json")
    print(f"Модель wiki-bot-classifier v{mv.version}; навчальні дані до "
          f"{pd.to_datetime(meta['train_max_ts'], unit='s')} UTC")
    print(f"Потік оцінив {len(stream)} правок ({stream.event_id.nunique()} унікальних), "
          f"з {stream.event_time.min()} до {stream.event_time.max()} UTC")

    section("1. Узгодженість ознак: потік (онлайн) проти навчання (офлайн)")
    offline = add_user_features(prepare_edits(silver, meta["wiki_freq"]))
    j = stream.merge(offline[["event_id"] + USER_FEATURES], on="event_id", suffixes=("", "_off"))
    print(f"Спільних подій: {len(j)} з {len(silver)} у Silver")
    for c in USER_FEATURES:
        same = np.isclose(j[c], j[f"{c}_off"], rtol=1e-6, atol=1e-6)
        print(f"  {c:13s} збіг {same.mean():7.2%}  (розбіжних {(~same).sum()})")
    all_same = np.all([np.isclose(j[c], j[f"{c}_off"], rtol=1e-6, atol=1e-6) for c in USER_FEATURES], axis=0)
    print(f"  усі 5 ознак збігаються в {all_same.mean():.2%} подій")
    diff = j[~all_same]
    if len(diff):
        late = (diff.u_gap == 0) & (diff.u_gap_off > 0)
        print(f"  розбіжні події: {len(diff)} ({diff.user.nunique()} користувачів); з них {late.sum()} — правка "
              f"прийшла в потоці пізніше за новішу правку того самого користувача з іншої партиції Kafka")
    # головне — чи змінюється рішення моделі; кожну подію порівнюємо з тією версією, що оцінила її в потоці
    j_off = j.copy()
    j_off[USER_FEATURES] = j[[f"{c}_off" for c in USER_FEATURES]].values
    p_off = pd.Series(np.nan, index=j.index)
    for v, idx in j.groupby("model_version").groups.items():
        m = mlflow.sklearn.load_model(f"models:/wiki-bot-classifier/{v}")
        p_off[idx] = m.predict_proba(j_off.loc[idx, FEATURES].astype(float))[:, 1]
    agree = ((p_off >= 0.5) == (j.p_bot >= 0.5)).mean()
    print(f"  рішення моделі (бот / не бот) однакові в {agree:.3%} подій; "
          f"макс. різниця імовірностей {np.abs(p_off - j.p_bot).max():.3f}")

    section("2. Якість на подіях після навчання (out-of-time), окремо для кожної версії моделі")
    client = MlflowClient()
    rows = {}
    for v in sorted(stream.model_version.unique()):
        run_id = client.get_model_version("wiki-bot-classifier", str(v)).run_id
        cut = mlflow.artifacts.load_dict(f"runs:/{run_id}/features/wiki_freq.json")["train_max_ts"]
        part = stream[(stream.model_version == v) & (stream.ts > cut)]
        if part.bot.nunique() < 2:
            continue
        # «відомі» — користувачі, що мали правки в навчальних даних цієї версії
        known = part.user.isin(set(stream.loc[stream.ts <= cut, "user"]))
        print(f"v{v}: навчальні дані до {pd.to_datetime(cut, unit='s')} UTC, оцінено в потоці "
              f"{part.event_time.min():%H:%M}–{part.event_time.max():%H:%M}")
        rows[(f"v{v}", "усі")] = metrics(part)
        rows[(f"v{v}", "відомі користувачі")] = metrics(part[known])
        if (~known).sum() and part[~known].bot.nunique() == 2:
            rows[(f"v{v}", "нові користувачі")] = metrics(part[~known])
        print(f"   нових користувачів: {part[~known].user.nunique()}, з них з міткою bot: "
              f"{part[~known & (part.bot == 1)].user.nunique()}")
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("Для порівняння, крос-валідація за користувачем при навчанні: v4 F1 0,712 ± 0,132; v5 F1 0,704 ± 0,348")

    section("3. Кандидати в непозначені боти (без мітки bot, ≥ 20 правок, найвища середня p_bot)")
    human = stream[stream.bot == 0]
    g = (human.groupby(["user"]).agg(edits=("p_bot", "size"), p_bot=("p_bot", "mean"),
                                     wikis=("wiki", lambda s: ",".join(s.value_counts().index[:2])),
                                     gap_median=("u_gap", "median"), auto_share=("is_auto_comment", "mean"),
                                     new_pages=("is_new_page", "sum"))
         .query("edits >= 20").sort_values("p_bot", ascending=False))
    top = g[g.p_bot >= 0.8]
    print(f"Акаунтів без мітки bot із середньою p_bot ≥ 0,8: {len(top)}, їхніх правок: {top.edits.sum()} "
          f"({top.edits.sum() / len(human):.1%} правок без мітки bot)")
    print(g.head(12).round(2).to_string())

    section("4. Аномалії хвилин у потоці")
    mins = pd.read_parquet(os.path.join(LAKE, "gold", "stream_minute_scores"))
    print(f"Хвилин вікі оцінено: {len(mins)}, аномалій: {int(mins.anomaly.sum())} ({mins.anomaly.mean():.1%})")
    # Відтвореність: ті ж самі закриті хвилини потоку, виставлені поточною моделлю проти
    # результату навчання
    mv_a = client.get_model_version_by_alias("wiki-rate-anomaly", "champion")
    model_a = mlflow.sklearn.load_model(f"models:/wiki-rate-anomaly/{mv_a.version}")
    base = mlflow.artifacts.load_dict(f"runs:/{mv_a.run_id}/features/wiki_baseline.json")
    trained = pd.read_csv(os.path.join(LAKE, "gold", "anomalies.csv"), parse_dates=["minute"])
    raw = mins.drop_duplicates(["minute", "wiki"])[["minute", "wiki", "edits", "bot_edits", "avg_abs_delta", "new_pages"]]
    re = apply_minute_baseline(raw[raw.minute <= trained.minute.max()], base)
    re["anomaly"] = model_a.predict(re[MINUTE_FEATURES].astype(float)) == -1
    key = lambda d: set(zip(d.minute.astype("datetime64[s]"), d.wiki))
    print(f"Відтворюваність v{mv_a.version}: при навчанні {len(trained)} аномалій, ті самі хвилини з потоку — "
          f"{int(re.anomaly.sum())}, спільних {len(key(trained) & key(re[re.anomaly]))}")
    for m_, w_ in key(trained) ^ key(re[re.anomaly]):
        t_ = trained[(trained.minute == m_) & (trained.wiki == w_)]
        r_ = re[(re.minute == m_) & (re.wiki == w_)]
        if r_.empty:
            print(f"  {w_} {pd.Timestamp(m_):%H:%M}: потік цієї хвилини не зберіг — версія детектора, що тоді "
                  f"працювала, не мала базової лінії для {w_}")
        else:
            print(f"  розбіжність: {w_} {pd.Timestamp(m_):%H:%M} — правок при навчанні "
                  f"{t_.edits.tolist()}, у потоці {r_.edits.tolist()}")
    cols = ["minute", "wiki", "edits", "bot_edits", "new_pages", "avg_abs_delta",
            "z_log_edits", "z_bot_share", "z_log_delta", "z_new_share", "score"]
    for v in sorted(mins.model_version.unique()):
        part = mins[(mins.model_version == v) & mins.anomaly]
        print(f"\nАномалії, знайдені в потоці версією v{v} ({len(part)}):")
        print(part.sort_values("minute")[cols].round(dict.fromkeys(cols[2:], 2)).to_string(index=False))

    # Чи не збій збору: якщо падіння в одній вікі збігається з падінням усього потоку -
    # це не аномалія вікі
    total = stream.groupby(stream.event_time.dt.floor("min")).size()
    print(f"\nУсього правок за хвилину в потоці: медіана {total.median():.0f}, "
          f"мінімум {total.min()} ({total.idxmin():%H:%M})")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(LAKE, "gold", "ml_stream_check.txt"), "w") as f:
        f.write(text)
