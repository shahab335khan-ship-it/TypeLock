"""Ablation: ExtraTrees alone vs SVM alone vs their average (soft voting).
   python ablation.py typelock_v41_FINAL.csv"""
import sys, warnings, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import typelock_core as C
warnings.filterwarnings("ignore")
df = pd.read_csv(sys.argv[1], keep_default_na=False, na_values=[""], low_memory=False)
df = df[df.code.notna() & (df.code != "")]; df["code"] = df.code.astype(str)
df["name"] = df.name.astype(str).str.strip().replace({"noorudin": "nooruddin"}); df = df[~df.code.isin(C.BAD)]
rows = []
for k, g in df.groupby(["device_id", "name", "role", "sitting", "trial"]):
    g = g.sort_values("seq"); f = C.feats(g.code.values, g.down_ms.values, g.up_ms.values)
    if f is None: continue
    rows.append(dict(f=f, mode=C.MAP.get(g["mode"].iloc[0], g["mode"].iloc[0]), person=k[0] + "|" + k[1], name=k[1], role=k[2], sitting=str(k[3])))
F = list(rows[0]["f"].keys()); X = np.stack([C.vectorize(r["f"], r["mode"], F) for r in rows]); meta = pd.DataFrame([{k: r[k] for k in ("person", "name", "role", "sitting")} for r in rows])
y = np.where(meta.role == "member", meta.name, "NEG"); isneg = (meta.role != "member").values
people = sorted(meta[isneg].person.unique()); gid = {p: i % 4 for i, p in enumerate(people)}
res = {k: [] for k in ["ExtraTrees alone", "SVM alone", "ET + SVM (ensemble)"]}; lab = []
for fold in range(4):
    g = meta.person.map(gid).fillna(-1).values
    tr = (~isneg & (meta.sitting == "1").values) | (isneg & (g != fold)); te = (~isneg & (meta.sitting != "1").values) | (isneg & (g == fold))
    et = ExtraTreesClassifier(600, class_weight="balanced_subsample", min_samples_leaf=2, random_state=0, n_jobs=-1).fit(X[tr], y[tr])
    sv = make_pipeline(StandardScaler(), SVC(C=3, probability=True, class_weight="balanced", random_state=0)).fit(X[tr], y[tr])
    i = list(et.classes_).index("NEG"); pe, ps = 1 - et.predict_proba(X[te])[:, i], 1 - sv.predict_proba(X[te])[:, i]
    res["ExtraTrees alone"].append(pe); res["SVM alone"].append(ps); res["ET + SVM (ensemble)"].append((pe + ps) / 2); lab.append(~isneg[te])
lab = np.concatenate(lab); print(f"{'Model':24s} {'AUC':>6s}  member accepted @ 3% FAR")
for k, v in res.items():
    s = np.concatenate(v); thr = np.quantile(s[~lab], 0.97); print(f"{k:24s} {roc_auc_score(lab, s):6.3f}  {(s[lab] > thr).mean():.1%}")
