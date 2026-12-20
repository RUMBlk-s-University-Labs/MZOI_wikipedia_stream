"""ML-підсистема: навчаємо моделі на Silver/Gold даним та реєструємо з використанням
MLflow.

1) Класифікація: чи зроблено правку ботом (мітка bot з потоку Wikimedia).
   - Ім'я користувача в ознаки не входить (у іменах ботів часто є «bot» — витік мітки).
   - Оцінка лише з поділом за користувачем (StratifiedGroupKFold): при випадковому
     поділі правки того самого бота потрапляють і в навчання, і в тест, і модель
     «впізнає» конкретних ботів (F1 0,99 замість чесних ~0,4–0,7).
   - Крім ознак самої правки, використовуються поведінкові ознаки користувача,
     обчислені лише з його МИНУЛИХ правок (їх знає і потокова система на момент події).
2) Аномалії – незвичайні хвилини активності вікі (IsolationForest) за ознаками,
   нормалізованими відносно власної звичайної поведінки (інакше просто позначимо
   найактивнішу вікі);

Ознаки рахує спільний модуль features.py (той самий код використовує потоковий інференс),
а довідники ознак (частоти вікі, базова лінія вікі) зберігаються в MLflow разом із моделлю.
Найкраща модель реєструється й отримує псевдонім @champion, за яким її бере kappa_ml.py.

Запуск:  .venv/bin/python ml_train.py
"""
import json
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LAKE
from features import (EDIT_FEATURES, FEATURES, MINUTE_FEATURES, add_user_features, apply_minute_baseline,
                      fit_minute_baseline, prepare_edits, wiki_freq_map)

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))

# MLflow 3 зберігає моделі через skops та вимагає явно довіряти вузлам дерев sklearn.
# Навчивши моделі самі, ми довіряємо їм. Тому цей тип безпечний.
TRUSTED = ["sklearn.tree._tree.Tree"]



def load_silver():
    df = pd.read_parquet(os.path.join(LAKE, "silver", "events"))
    freq = wiki_freq_map(df)
    return add_user_features(prepare_edits(df, freq)), freq


def candidates():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=14, n_jobs=-1,
                                                class_weight="balanced", random_state=42),
    }


def group_cv(model_name, X, y, groups, k=5):
    """Метрики на 5 фолдах, у кожному тестові користувачі не бачені під час навчання."""
    rows = []
    for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42).split(X, y, groups):
        m = candidates()[model_name].fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        rows.append({"f1": f1_score(y.iloc[te], pred), "precision": precision_score(y.iloc[te], pred, zero_division=0),
                     "recall": recall_score(y.iloc[te], pred), "roc_auc": roc_auc_score(y.iloc[te], p),
                     "pr_auc": average_precision_score(y.iloc[te], p)})
    return pd.DataFrame(rows)


def train_bot_classifier(df: pd.DataFrame, wiki_freq: dict):
    mlflow.set_experiment("wiki-bot-classification")
    y, groups = df["bot"], df["user"]
    best = None
    for feat_set, feats in (("edit", EDIT_FEATURES), ("edit+user", FEATURES)):
        X = df[feats].astype(float)
        for name in candidates():
            with mlflow.start_run(run_name=f"{name}[{feat_set}]") as run:
                cv = group_cv(name, X, y, groups)
                metrics = {f"cv_{c}_mean": cv[c].mean() for c in cv} | {f"cv_{c}_std": cv[c].std() for c in cv}
                metrics |= {"bot_share": float(y.mean()), "n_rows": len(df), "n_users": groups.nunique(),
                            "n_bot_users": df.loc[df.bot == 1, "user"].nunique()}
                mlflow.log_params({"model": name, "feature_set": feat_set, "features": ",".join(feats),
                                   "validation": "StratifiedGroupKFold(5) by user"})
                mlflow.log_metrics(metrics)
                # фінальна модель — на всіх даних; якість оцінена крос-валідацією вище
                final = candidates()[name].fit(X, y)
                mlflow.sklearn.log_model(final, name="model", signature=infer_signature(X, final.predict(X)),
                                         input_example=X.head(3), skops_trusted_types=TRUSTED)
                # довідник для потокового інференсу: ознаку wiki_freq треба рахувати тими самими частотами
                mlflow.log_dict({"wiki_freq": wiki_freq, "train_max_ts": int(df["ts"].max()), "features": feats},
                                "features/wiki_freq.json")
                print(f"{name:14s} [{feat_set:9s}] F1 = {cv.f1.mean():.3f} ± {cv.f1.std():.3f}, "
                      f"ROC-AUC = {cv.roc_auc.mean():.3f} ± {cv.roc_auc.std():.3f}")
                if best is None or cv.f1.mean() > best[1]:
                    best = (run.info.run_id, cv.f1.mean(), f"{name}[{feat_set}]")

    run_id, f1, name = best
    promote(run_id, "wiki-bot-classifier")
    print(f"Зареєстровано wiki-bot-classifier: {name}, CV F1 = {f1:.3f}")


def promote(run_id: str, name: str):
    """Записуємо нашу модель та даємо їй псевдонім champion – потоковий інференс візьме
    нашу модель під цим ім’ям."""
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    MlflowClient().set_registered_model_alias(name, "champion", mv.version)
    print(f"{name}: версія {mv.version} -> @champion")


def train_anomaly_detector():
    mlflow.set_experiment("wiki-rate-anomalies")
    agg = pd.read_parquet(os.path.join(LAKE, "gold", "batch_minute_agg"))
    # Лише закриті хвилини: остання хвилина пакетного перерахунку неповна (її покриває швидкий шар).
    # До 17.12.2026 її не відкидали, і неповна хвилина trwiktionary 17:52 (10 правок з 23) стала «аномалією».
    with open(os.path.join(LAKE, "gold", "batch_cutoff.json")) as f:
        cutoff = pd.Timestamp(json.load(f)["cutoff"])
    agg = agg[agg["minute"] < cutoff]
    # лише вікі з достатньою історією й активністю, щоб «звичайна» поведінка була визначена:
    # щонайменше 15 хвилин і медіана від 5 правок за хвилину
    baseline = fit_minute_baseline(agg)
    agg, cols = apply_minute_baseline(agg, baseline), MINUTE_FEATURES
    X = agg[cols].astype(float)

    with mlflow.start_run(run_name="isolation_forest[per-wiki z]") as run:
        model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42).fit(X)
        agg["anomaly"] = model.predict(X) == -1
        agg["score"] = model.score_samples(X)
        mlflow.log_params({"contamination": 0.01, "features": ",".join(cols),
                           "normalization": "robust z-score per wiki (median/MAD with floor)",
                           "min_minutes_per_wiki": 15, "min_median_edits_per_minute": 5,
                           "minutes_before": str(cutoff)})
        mlflow.log_metrics({"rows": len(agg), "wikis": agg["wiki"].nunique(),
                            "anomalies": int(agg["anomaly"].sum())})
        mlflow.sklearn.log_model(model, name="model", signature=infer_signature(X, model.predict(X)),
                                 skops_trusted_types=TRUSTED)
        # базова лінія кожної вікі потрібна і в потоці, інакше z-бали рахуватимуться інакше, ніж при навчанні
        mlflow.log_dict(baseline, "features/wiki_baseline.json")
        out = os.path.join(LAKE, "gold", "anomalies.csv")
        show = ["minute", "wiki", "edits", "bot_edits", "new_pages", "avg_abs_delta"] + cols + ["score"]
        agg[agg["anomaly"]].sort_values("score")[show].to_csv(out, index=False)
        mlflow.log_artifact(out)
        print(f"Аномальних хвилин: {int(agg['anomaly'].sum())} з {len(agg)} ({agg['wiki'].nunique()} вікі)")
        print("Аномалії за вікі:", agg[agg["anomaly"]]["wiki"].value_counts().to_dict())
        print(agg[agg["anomaly"]].sort_values("score")[show].head(8).round(2).to_string(index=False))
    promote(run.info.run_id, "wiki-rate-anomaly")


if __name__ == "__main__":
    train_bot_classifier(*load_silver())
    train_anomaly_detector()
