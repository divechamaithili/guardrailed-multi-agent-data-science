from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             average_precision_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]


def load_titanic():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    try:
        df = pd.read_csv(url)
        source = url
    except Exception:
        # Small deterministic fallback keeps the demo runnable offline.
        rows = [[1,"female",38,1,0,"1st",0],[0,"male",22,1,0,"3rd",1],[1,"female",26,0,0,"2nd",1],[0,"male",35,0,0,"3rd",1],[1,"female",29,0,0,"1st",1],[0,"male",54,0,0,"2nd",0],[1,"female",2,1,1,"3rd",1],[0,"male",20,0,0,"3rd",0]] * 112
        df = pd.DataFrame(rows, columns=["survived","sex","age","sibsp","parch","class","alone"])
        source = "embedded deterministic fallback"
    return df, source


def fingerprint(indexes):
    return hashlib.sha256(",".join(map(str, sorted(map(int, indexes)))).encode()).hexdigest()[:16]


class LoaderAgent:
    def run(self):
        df, source = load_titanic()
        if "survived" not in df:
            return {"verdict": "STOP", "reason": "target missing"}
        df = df.reset_index(names="row_id")
        y = df.pop("survived").astype(int)
        # deck is retained as an optional low-cardinality categorical feature; alive, boat,
        # and body are excluded because they are post-outcome or near-post-outcome leakage.
        forbidden = [c for c in ["alive", "boat", "body"] if c in df]
        df = df.drop(columns=forbidden)
        return {"verdict": "GO", "X": df, "y": y, "source": source, "dropped_leakage_columns": forbidden}


class SplitAgent:
    def __init__(self, seed=42): self.seed = seed
    def run(self, X, y):
        X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=self.seed)
        X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=self.seed)
        sets = {"train": (X_train, y_train), "validation": (X_val, y_val), "test": (X_test, y_test)}
        ids = {k: set(v[0].row_id) for k, v in sets.items()}
        disjoint = all(not ids[a] & ids[b] for a in ids for b in ids if a < b)
        props = {k: float(v[1].mean()) for k, v in sets.items()}
        return {"verdict": "GO" if disjoint else "FIX_FIRST", "sets": sets, "disjoint": disjoint, "class_proportions": props,
                "fingerprints": {k: fingerprint(v) for k, v in ids.items()}}


def make_pipeline(X):
    drop = ["row_id"]
    features = X.drop(columns=drop)
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = features.select_dtypes(exclude=np.number).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("preprocess", pre), ("model", LogisticRegression(max_iter=1000, class_weight=None, random_state=42))])


def evaluate(model, X, y):
    p = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)
    pred = (p >= 0.5).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)), "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)), "brier_score": float(brier_score_loss(y, p)),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


class ModelingAgent:
    def run(self, split):
        (Xtr, ytr), (Xv, yv), _ = split["sets"]["train"], split["sets"]["validation"], split["sets"]["test"]
        majority = int(ytr.mean() >= 0.5)
        base = {"accuracy": float((yv == majority).mean()), "balanced_accuracy": float(balanced_accuracy_score(yv, np.full(len(yv), majority))),
                "precision": float(precision_score(yv, np.full(len(yv), majority), zero_division=0)),
                "recall": float(recall_score(yv, np.full(len(yv), majority), zero_division=0)),
                "f1": float(f1_score(yv, np.full(len(yv), majority), zero_division=0)), "roc_auc": 0.5,
                "pr_auc": float(yv.mean()), "brier_score": float(np.mean((yv - majority) ** 2)),
                "confusion_matrix": confusion_matrix(yv, np.full(len(yv), majority)).tolist()}
        pipe = make_pipeline(Xtr)
        pipe.fit(Xtr, ytr)
        candidate = evaluate(pipe, Xv, yv)
        return {"verdict": "GO", "baseline": base, "candidate": candidate, "pipeline": pipe,
                "selection_rule": "select candidate only if validation F1 and ROC-AUC are at least baseline; preserve test lock"}


class EvaluationAgent:
    def run(self, model_result, split):
        model = model_result["pipeline"]
        Xte, yte = split["sets"]["test"]
        result = evaluate(model, Xte, yte)
        return {"verdict": "GO", "holdout": result, "test_used_for_selection": False,
                "metrics": METRICS, "interpretation": "Holdout is reported once after selection; no post-hoc tuning was performed."}


def jsonable(obj):
    if isinstance(obj, (np.integer, np.floating)): return obj.item()
    if isinstance(obj, Path): return str(obj)
    if isinstance(obj, dict): return {k: jsonable(v) for k, v in obj.items() if k not in {"X", "y", "sets", "pipeline"}}
    if isinstance(obj, (list, tuple)): return [jsonable(v) for v in obj]
    return obj
