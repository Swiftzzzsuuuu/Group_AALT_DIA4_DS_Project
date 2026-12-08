import json
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import cross_val_predict
from lightgbm import LGBMClassifier
from features import SEED, preprocessor
from evaluation import OUTER, DROPOUT


def baseline(scenario):
    return Pipeline([("prep", preprocessor(scenario)), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])


def final_model(scenario, params_path="../results/best_params.json"):
    bp = json.load(open(params_path))
    members = [("lr", LogisticRegression(max_iter=3000, class_weight="balanced")),
               ("rf", RandomForestClassifier(**bp["Random forest"], random_state=SEED, n_jobs=1)),
               ("lgbm", LGBMClassifier(**bp["LightGBM"], random_state=SEED, n_jobs=1, verbose=-1))]
    return Pipeline([("prep", preprocessor(scenario)), ("clf", VotingClassifier(members, voting="soft"))])


def choose_threshold(model, X, y, target=0.80):
    oof = cross_val_predict(model, X, y, cv=OUTER, method="predict_proba", n_jobs=-1)
    ts = np.linspace(0.05, 0.95, 91)
    ok = [t for t in ts if ((oof[:, DROPOUT] >= t) & (y == DROPOUT)).sum() / (y == DROPOUT).sum() >= target]
    return float(max(ok))
