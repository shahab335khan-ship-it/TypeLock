"""Confound check (device / mode): python confound_check.py <dataset.csv>"""
import sys, pickle, warnings, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import typelock_core as C
warnings.filterwarnings("ignore")
df = pd.read_csv(sys.argv[1], keep_default_na=False, na_values=[""], low_memory=False)
df = df[df.code.notna() & (df.code != "")]; df["code"] = df.code.astype(str)
df["name"] = df.name.astype(str).str.strip().replace({"noorudin": "nooruddin"})
df = df[~df.code.isin(C.BAD)]
rows, bank = [], {}
for k, g in df.groupby(["device_id","name","role","sitting","trial"]):
    g = g.sort_values("seq"); f = C.feats(g.code.values, g.down_ms.values, g.up_ms.values)
    if f is None: continue
    mode = C.MAP.get(g["mode"].iloc[0], g["mode"].iloc[0])
    rows.append(dict(dev=k[0], f=f, mode=mode, person=k[0]+"|"+k[1], name=k[1], role=k[2], sitting=str(k[3]), raw=g["mode"].iloc[0]))
    if k[2] == "member":
        bank.setdefault(tuple(g.code.values), []).append(np.diff(g.down_ms.values))
F = list(rows[0]["f"].keys())
X = np.stack([C.vectorize(r["f"], r["mode"], F) for r in rows])
meta = pd.DataFrame([{k: r[k] for k in ("person","name","role","sitting","raw","dev")} for r in rows])
members = sorted(meta[meta.role == "member"].name.unique())
y = np.where(meta.role == "member", meta.name, "NEG")
print("trials:", meta.role.value_counts().to_dict(), "| members:", members)

def fit(Xt, yt):
    et = ExtraTreesClassifier(600, class_weight="balanced_subsample", min_samples_leaf=2, random_state=0, n_jobs=-1).fit(Xt, yt)
    sv = make_pipeline(StandardScaler(), SVC(C=3, probability=True, class_weight="balanced", random_state=0)).fit(Xt, yt)
    return et, sv
def score(models, Xe):
    et, sv = models; cls = list(et.classes_)
    P = (et.predict_proba(Xe) + sv.predict_proba(Xe)) / 2
    idx = [cls.index(m) for m in members]
    s = P[:, idx]; return s.max(1), np.array(members)[s.argmax(1)]

# --- threshold: person-group CV (member sitting 1 = train, later sittings = test) ---
neg_people = sorted(meta[meta.role != "member"].person.unique()); gid = {p: i % 4 for i, p in enumerate(neg_people)}
out = []
for fold in range(4):
    isneg = (meta.role != "member").values; g = meta.person.map(gid).fillna(-1).values
    tr = (~isneg & (meta.sitting == "1").values) | (isneg & (g != fold))
    te = (~isneg & (meta.sitting != "1").values) | (isneg & (g == fold))
    m = fit(X[tr], y[tr]); s, b = score(m, X[te]); mt = meta[te].reset_index(drop=True)
    out.append(mt.assign(score=s, best=b))
R = pd.concat(out); M = R[R.role == "member"]; N = R[R.role != "member"]
thr = float(np.quantile(N.score, 0.97))
tp = ((M.score > thr) & (M.best == M.name)).mean(); far = (N.score > thr).mean()
print(f"\nCV (unseen people + later sittings): thr={thr:.2f} | member per-try accept {tp:.1%} | OTHER+ATTACK per-try accept {far:.1%}")
print(f"member in within 3 tries: {1-(1-tp)**3:.1%} | any outsider in within 3 tries: {1-(1-far)**3:.1%}")
Mm = M.assign(open=(M.score > thr) & (M.best == M.name))
print("member per-try acceptance by mode:", Mm.groupby("raw").open.agg(["mean","count"]).round(2).to_dict("index"))
N2 = N.assign(open=N.score > thr); print("per-try acceptance by type:", N2.groupby("raw").open.mean().round(3).to_dict())


N3 = N.assign(open=N.score > thr)
print("\n=== CONFOUND CHECK: outsider acceptance by device ===")
print(N3.groupby(["role","dev"]).open.agg(["mean","count"]).round(3).to_string())
from sklearn.metrics import roc_auc_score
for dv in N.dev.unique():
    n_ = N[N.dev==dv]; print(f"AUC member vs negatives on {dv}:", round(roc_auc_score(np.r_[np.ones(len(M)),np.zeros(len(n_))], np.r_[M.score, n_.score]),3), "| negatives:", len(n_))
