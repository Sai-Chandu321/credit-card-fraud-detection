"""Credit card fraud detection. Run: python fraud_detection.py (needs creditcard.csv here)."""
import json
import os
os.makedirs("results", exist_ok=True)
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

SEED = 42
REVIEW_COST = 5.0  # assumed cost (EUR) of checking one flagged transaction

# 1. Load, remove exact duplicates, order by time
raw = pd.read_csv("creditcard.csv")
df = raw.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)

# 2. Time-based split: 60% train, 20% validation, 20% test
n = len(df)
parts = {"train": df.iloc[:int(.6 * n)], "val": df.iloc[int(.6 * n):int(.8 * n)],
         "test": df.iloc[int(.8 * n):]}
features = [c for c in df.columns if c not in ("Class", "Time")]
X = {k: v[features] for k, v in parts.items()}
y = {k: v["Class"].to_numpy() for k, v in parts.items()}


def logreg(sampler=None, **kw):
    steps = [("scale", StandardScaler())]
    if sampler:
        steps.append(("sample", sampler))  # applied during fit only
    steps.append(("model", LogisticRegression(max_iter=2000, **kw)))
    return Pipeline(steps)


def booster(**kw):
    return xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             random_state=SEED, **kw)


ratio = (y["train"] == 0).sum() / (y["train"] == 1).sum()
models = {
    "Logistic Regression": logreg(),
    "LogReg + class weights": logreg(class_weight="balanced"),
    "LogReg + undersampling": logreg(RandomUnderSampler(random_state=SEED)),
    "LogReg + SMOTE": logreg(SMOTE(random_state=SEED)),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                            random_state=SEED, n_jobs=-1),
    "XGBoost": booster(),
    "XGBoost + class weight": booster(scale_pos_weight=ratio),
    "Isolation Forest": IsolationForest(n_estimators=200, random_state=SEED),
}


def score(name, model, data):
    if name == "Isolation Forest":
        return -model.score_samples(data)  # higher = more unusual
    return model.predict_proba(data)[:, 1]


def best_threshold(truth, s):
    p, r, t = precision_recall_curve(truth, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[f.argmax()])


# 3. Train; pick each threshold on validation; report on test
rows, fitted, test_scores, thresholds = [], {}, {}, {}
amount = parts["test"]["Amount"].to_numpy()
for name, model in models.items():
    model.fit(X["train"], y["train"])
    sv, st = score(name, model, X["val"]), score(name, model, X["test"])
    t = best_threshold(y["val"], sv)
    pred = (st >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y["test"], pred).ravel()
    rows.append({"model": name, "val_pr_auc": average_precision_score(y["val"], sv),
                 "test_pr_auc": average_precision_score(y["test"], st),
                 "test_roc_auc": roc_auc_score(y["test"], st),
                 "precision": precision_score(y["test"], pred, zero_division=0),
                 "recall": recall_score(y["test"], pred),
                 "f1": f1_score(y["test"], pred), "tp": int(tp), "fp": int(fp),
                 "fn": int(fn), "tn": int(tn),
                 "cost_eur": float(amount[(pred == 0) & (y["test"] == 1)].sum()
                                   + REVIEW_COST * pred.sum())})
    fitted[name], test_scores[name], thresholds[name] = model, st, t
    print(name, "done", flush=True)

res = pd.DataFrame(rows)
res.to_csv("results/metrics.csv", index=False)
# The final model is chosen on validation data, never on test data
best = res.loc[res[res.model != "Isolation Forest"].val_pr_auc.idxmax(), "model"]
joblib.dump({"name": best, "model": fitted[best], "threshold": thresholds[best],
             "features": features}, "model.joblib")

summary = {"raw_rows": len(raw), "raw_frauds": int(raw.Class.sum()), "rows": n,
           "best": best, "threshold": thresholds[best],
           "split": {k: [len(v), int(v.Class.sum())] for k, v in parts.items()},
           "no_model_cost": float(amount[y["test"] == 1].sum())}

# 4. Figures
plt.rcParams.update({"font.size": 9})
plt.figure(figsize=(3.4, 2.7))
for name in ["Logistic Regression", "LogReg + SMOTE", "Random Forest",
             "XGBoost", "Isolation Forest"]:
    p, r, _ = precision_recall_curve(y["test"], test_scores[name])
    plt.plot(r, p, label=name, lw=1.2)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=6.5)
plt.tight_layout(); plt.savefig("results/pr_curves.png", dpi=300); plt.close()

xgb_model = fitted["XGBoost"]
contrib = xgb_model.get_booster().predict(xgb.DMatrix(X["test"]), pred_contribs=True)[:, :-1]
imp = pd.Series(np.abs(contrib).mean(0), index=features).nlargest(10)[::-1]
plt.figure(figsize=(3.4, 2.5)); plt.barh(imp.index, imp.values)
plt.xlabel("Mean |SHAP value| (log-odds)")
plt.tight_layout(); plt.savefig("results/shap.png", dpi=300); plt.close()
summary["top_features"] = list(imp.index[::-1])
json.dump(summary, open("results/summary.json", "w"), indent=2)
print(res.round(3).to_string(index=False)); print(summary)
