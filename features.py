"""Ознаки для ML: єдиний модуль для навчання(ml_train.py) та потокового
інференсу(kappa_ml.py).

Якщо навчання й обслуговування рахують ознаки різним кодом, ознаки непомітно
розходяться (training-serving skew) і модель у потоці бачить не те, на чому вчилася.
Тому тут дві реалізації тих самих визначень:
  - офлайнова (векторна, pandas) — для навчання на Silver;
  - онлайн (інкрементний, з пам’яттю) - потік, подія за подією. Його рівність
перевіряється ml_stream_check.py на тих самих подіях.
"""
from collections import deque

import numpy as np
import pandas as pd

EDIT_FEATURES = ["delta", "abs_delta", "is_new_page", "is_anon", "comment_len",
                 "is_auto_comment", "minor", "namespace", "hour", "wiki_freq"]
USER_FEATURES = ["u_gap", "u_gap_std", "u_rate_5m", "u_n_prev", "u_auto_share"]
FEATURES = EDIT_FEATURES + USER_FEATURES

GAP_CAP = 3600        # с: інтервал довший за годину вважаємо «давно»
STD_WINDOW = 10       # скільки останніх інтервалів беремо для розкиду?
RATE_WINDOW = 300     # с: вікно «правок за 5 хв»


# ---------- ознаки окремої правки ----------

def prepare_edits(df: pd.DataFrame, wiki_freq: dict) -> pd.DataFrame:
    """Типи й пропуски Silver-колонок + частотне кодування вікі за довідником з навчання."""
    df = df.copy()
    df["minor"] = df["minor"].fillna(False).astype(int)
    df["namespace"] = df["namespace"].fillna(-1).astype(int)
    df["is_anon"] = df["is_anon"].fillna(0).astype(int)   # поодинокі події без імені користувача
    df["user"] = df["user"].fillna("?")
    df["bot"] = df["bot"].astype(int)
    df["wiki_freq"] = df["wiki"].map(wiki_freq).fillna(0.0)  # вікі, що не зустрічалася в процесі навчання – 0
    return df


def wiki_freq_map(df: pd.DataFrame) -> dict:
    """Навчальні дані – Частка правок кожної вікі."""
    return df["wiki"].value_counts(normalize=True).to_dict()


# ---------- поведінка користувача: офлайн ----------

def add_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """Що робив користувач до цієї правки? (не дивитися в майбутнє)

    Порядок правок однієї секунди визначає event_id — так само, як в онлайновій версії;
    інакше порядок «нічиїх» випадковий і ознаки офлайн та онлайн розходяться.
    """
    df = df.sort_values(["user", "ts", "event_id"], kind="stable").reset_index(drop=True)
    g = df.groupby("user")
    df["u_gap"] = g["ts"].diff().fillna(GAP_CAP).clip(upper=GAP_CAP)          # с від попередньої правки
    df["u_gap_std"] = g["u_gap"].transform(
        lambda s: s.rolling(STD_WINDOW, min_periods=2).std()).fillna(GAP_CAP)
    t = pd.to_datetime(df["ts"], unit="s")
    df["u_rate_5m"] = (df.assign(t=t).set_index("t").groupby("user")["ts"]
                       .rolling(f"{RATE_WINDOW}s").count().reset_index(drop=True).values)
    df["u_n_prev"] = g.cumcount()
    df["u_auto_share"] = g["is_auto_comment"].transform(lambda s: s.expanding().mean())
    return df


# ---------- поведінка користувача: онлайн ----------

class UserState:
    """Стан одного користувача, з якого онлайн рахуються ті самі 5 ознак, що й офлайн."""
    __slots__ = ("last_ts", "gaps", "recent", "n", "auto")

    def __init__(self):
        self.last_ts = None
        self.gaps = deque(maxlen=STD_WINDOW)   # останні інтервали(разом з поточним)
        self.recent = deque()                  # моменти правок за останні RATE_WINDOW с
        self.n = 0                             # кількість попередніх правок
        self.auto = 0                          # з них з автокомментарієм.

    def update(self, ts: int, is_auto: int) -> tuple:
        """Бере до уваги нові правки та повертає (u_gap, u_gap_std, u_rate_5m, u_n_prev,
        u_auto_share)."""
        # запізніла подія (ts менший за попередній) дає інтервал 0, а не від'ємний
        gap = GAP_CAP if self.last_ts is None else min(max(ts - self.last_ts, 0), GAP_CAP)
        self.gaps.append(gap)
        gap_std = float(np.std(self.gaps, ddof=1)) if len(self.gaps) >= 2 else float(GAP_CAP)
        self.recent.append(ts)
        while self.recent and self.recent[0] <= ts - RATE_WINDOW:
            self.recent.popleft()
        n_prev = self.n
        self.n += 1
        self.auto += is_auto
        self.last_ts = max(ts, self.last_ts or ts)
        return gap, gap_std, len(self.recent), n_prev, self.auto / self.n


def user_features_online(df: pd.DataFrame, states: dict) -> pd.DataFrame:
    """Онлайнова версія add_user_features: події мікропакета по черзі, стан переходить між пакетами."""
    df = df.sort_values(["ts", "event_id"], kind="stable").reset_index(drop=True)
    rows = []
    for user, ts, auto in zip(df["user"], df["ts"], df["is_auto_comment"]):
        st = states.get(user)
        if st is None:
            st = states[user] = UserState()
        rows.append(st.update(int(ts), int(auto)))
    df[USER_FEATURES] = pd.DataFrame(rows, columns=USER_FEATURES, index=df.index)
    return df


# хвилини активності вікі – для детектора аномалій

# Мінімальний розкид: інакше в «спокійних» вікі MAD = 0 і будь-яка дрібниця дає величезний z
MINUTE_FLOORS = {"log_edits": 0.15, "bot_share": 0.05, "log_delta": 0.25, "new_share": 0.05}
MINUTE_FEATURES = [f"z_{c}" for c in MINUTE_FLOORS]
MIN_MINUTES, MIN_MEDIAN_EDITS = 15, 5   # яка вікі має достатньо історії для базової лінії


def minute_base(agg: pd.DataFrame) -> pd.DataFrame:
    agg = agg.copy()
    agg["bot_share"] = agg["bot_edits"] / agg["edits"]
    agg["log_edits"] = np.log1p(agg["edits"])
    agg["log_delta"] = np.log1p(agg["avg_abs_delta"].fillna(0))
    agg["new_share"] = agg["new_pages"] / agg["edits"]
    return agg


def fit_minute_baseline(agg: pd.DataFrame) -> dict:
    """Відображення звичайної поведінки кожної вікі: медіана та MAD кожної ознаки(лише
    для тих вікі які мають достатню історію)."""
    stats = agg.groupby("wiki")["edits"].agg(["count", "median"])
    keep = stats[(stats["count"] >= MIN_MINUTES) & (stats["median"] >= MIN_MEDIAN_EDITS)].index
    base = minute_base(agg[agg["wiki"].isin(keep)])
    out = {}
    for wiki, g in base.groupby("wiki"):
        out[wiki] = {c: [float(g[c].median()), float((g[c] - g[c].median()).abs().median())]
                     for c in MINUTE_FLOORS}
    return {"floors": MINUTE_FLOORS, "wikis": out}


def apply_minute_baseline(agg: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    """Робастний z-бал хвилини відносно звичайної поведінки її вікі. Вікі без базової лінії відкидаються."""
    wikis = baseline["wikis"]
    agg = minute_base(agg[agg["wiki"].isin(wikis)])
    for c, floor in baseline["floors"].items():
        med = agg["wiki"].map(lambda w: wikis[w][c][0])
        mad = agg["wiki"].map(lambda w: wikis[w][c][1])
        agg[f"z_{c}"] = ((agg[c] - med) / np.maximum(1.4826 * mad, floor)).clip(-20, 20)
    return agg
