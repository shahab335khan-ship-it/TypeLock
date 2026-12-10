"""python mini_models.py typelock_FINAL.csv
Comparison of simple (mini) algorithms on a small dataset. KNN and K-Means are implemented from scratch in NumPy."""
import sys, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
import typelock_core as C
warnings.filterwarnings("ignore")

# ---------- from-scratch algorithms (NumPy) ----------
class MyKNN:
    def __init__(self, k=5): self.k = k
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.X = (X - self.mu) / self.sd; self.y = np.asarray(y); self.classes_ = np.unique(self.y); return self
    def predict_proba(self, X):
        Z = (X - self.mu) / self.sd; out = np.zeros((len(Z), len(self.classes_)))
        for i, z in enumerate(Z):
            d = np.sqrt(((self.X - z) ** 2).sum(1)); idx = np.argsort(d)[:self.k]; w = 1 / (d[idx] + 1e-9)
            for j, c in enumerate(self.classes_): out[i, j] = w[self.y[idx] == c].sum()
        return out / out.sum(1, keepdims=True)

def my_kmeans(X, k, iters=100, seed=0):
    r = np.random.default_rng(seed); cen = X[r.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - cen[None]) ** 2).sum(2), 1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
        if np.allclose(new, cen): break
        cen = new
    return lab, cen

# ---------- data ----------
df = pd.read_csv(sys.argv[1], keep_default_na=False, na_values=[""], low_memory=False)
df = df[df.code.notna() & (df.code != "")]; df["code"] = df.code.astype(str)
df["name"] = df.name.astype(str).str.strip().replace({"noorudin": "nooruddin"}); df = df[~df.code.isin(C.BAD)]
rows = []
for k, g in df.groupby(["device_id", "name", "role", "sitting", "trial"]):
    if k[1] in ("forgery_bot", "replay_attack"): continue
    g = g.sort_values("seq"); f = C.feats(g.code.values, g.down_ms.values, g.up_ms.values)
    if f is None: continue
    rows.append(dict(f=f, mode=C.MAP.get(g["mode"].iloc[0], g["mode"].iloc[0]), person=k[0] + "|" + k[1], name=k[1], role=k[2], sitting=str(k[3])))
F = list(rows[0]["f"].keys())
X = np.stack([C.vectorize(r["f"], r["mode"], F) for r in rows]); meta = pd.DataFrame([{k: r[k] for k in ("person", "name", "role", "sitting")} for r in rows])
members = sorted(meta[meta.role == "member"].name.unique()); y = np.where(meta.role == "member", meta.name, "NEG")
isneg = (meta.role != "member").values
people = sorted(meta[isneg].person.unique()); gid = {p: i % 4 for i, p in enumerate(people)}; grp = meta.person.map(gid).fillna(-1).values
print("trials:", meta.role.value_counts().to_dict(), "| members:", members)

class Ens:   # the lock's ensemble: average of Extra Trees + SVM
    def fit(self, X, y):
        self.et = ExtraTreesClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, random_state=0, n_jobs=-1).fit(X, y)
        self.sv = make_pipeline(StandardScaler(), SVC(C=3, probability=True, class_weight="balanced", random_state=0)).fit(X, y)
        self.classes_ = self.et.classes_; return self
    def predict_proba(self, X): return (self.et.predict_proba(X) + self.sv.predict_proba(X)) / 2
models = {
 "Random Forest": lambda: RandomForestClassifier(400, class_weight="balanced", random_state=0, n_jobs=-1),
 "MLP (small neural network)": lambda: make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-2, max_iter=800, random_state=0)),
 "LOCK ENSEMBLE: Extra Trees + SVM": lambda: Ens(),
 "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, class_weight="balanced")),
 "Naive Bayes (Gaussian)": lambda: make_pipeline(StandardScaler(), GaussianNB()),
 "Decision Tree (depth 5)": lambda: DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=0),
 "LDA": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
 "KNN (own NumPy)": lambda: MyKNN(5),
}
def run(make):
    out = []
    for fold in range(4):
        tr = (~isneg & (meta.sitting == "1").values) | (isneg & (grp != fold)); te = (~isneg & (meta.sitting != "1").values) | (isneg & (grp == fold))
        m = make().fit(X[tr], y[tr]); cls = list(m.classes_); P = m.predict_proba(X[te])
        s = P[:, [cls.index(c) for c in members]]; out.append(pd.DataFrame(dict(score=s.max(1), best=np.array(members)[s.argmax(1)], true=y[te], neg=isneg[te])))
    return pd.concat(out)
def report(R):
    M, N = R[~R.neg], R[R.neg]; thr = np.quantile(N.score, 0.97)
    return roc_auc_score(np.r_[np.ones(len(M)), np.zeros(len(N))], np.r_[M.score, N.score]), ((M.score > thr) & (M.best == M.true)).mean()

# baseline: speed-only rule (score = closeness to the member's median typing speed)
j = F.index("per_key_ms"); out = []
for fold in range(4):
    tr = (~isneg & (meta.sitting == "1").values) | (isneg & (grp != fold)); te = (~isneg & (meta.sitting != "1").values) | (isneg & (grp == fold))
    med = {m: np.median(X[tr & (meta.name == m).values, j]) for m in members}
    d = np.stack([np.abs(np.log(X[te, j] / med[m])) for m in members], 1)
    out.append(pd.DataFrame(dict(score=np.exp(-d.min(1)), best=np.array(members)[d.argmin(1)], true=y[te], neg=isneg[te])))
res = {"BASELINE: speed-only rule": report(pd.concat(out))}
for name, mk in models.items(): res[name] = report(run(mk))
print("\nComparison (unseen people + later sittings; member acceptance at ~3% outsider FAR):")
print(f"{'Model':32s} {'AUC':>6s} {'Member acc.':>13s}")
for k, (auc, tp) in res.items(): print(f"{k:32s} {auc:6.3f} {tp:12.1%}")

# Mahalanobis distance (one model per member): distance from the member's own trial cloud
out = []
for fold in range(4):
    tr = (~isneg & (meta.sitting == "1").values) | (isneg & (grp != fold)); te = (~isneg & (meta.sitting != "1").values) | (isneg & (grp == fold))
    sc = StandardScaler().fit(X[tr]); D = []
    for m in members:
        A = sc.transform(X[tr & (meta.name == m).values]); lw = LedoitWolf().fit(A)
        D.append(lw.mahalanobis(sc.transform(X[te])))
    D = np.stack(D, 1); out.append(pd.DataFrame(dict(score=-D.min(1), best=np.array(members)[D.argmin(1)], true=y[te], neg=isneg[te])))
R = pd.concat(out); a_, t_ = report(R); print(f"{'Mahalanobis (per-member)':32s} {a_:6.3f} {t_:12.1%}")

# PCA: 2D plot of members vs outsiders
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Zs = StandardScaler().fit_transform(X); P2 = PCA(2).fit_transform(Zs)
plt.figure(figsize=(7, 5.5))
plt.scatter(P2[isneg, 0], P2[isneg, 1], s=8, c="#b8c0d0", label="OTHER + ATTACK")
for m, c in zip(members, ["#d62459", "#2459d6", "#1a9a5a"]):
    k = (meta.name == m).values & ~isneg; plt.scatter(P2[k, 0], P2[k, 1], s=14, c=c, label=m)
plt.legend(); plt.title("PCA: 2D projection of typing features"); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.tight_layout(); plt.savefig("pca_plot.png", dpi=140)
print("PCA graph: pca_plot.png")

# K-Means (own implementation): do the three members' trials form separate clusters?
mem = (~isneg); Z = (X[mem] - X[mem].mean(0)) / (X[mem].std(0) + 1e-9); lab, _ = my_kmeans(Z, 3)
ct = pd.crosstab(meta[mem].name.values, lab); pur = ct.max(0).sum() / ct.values.sum()
print("\nK-Means (K=3) clusters vs true member:\n", ct.to_string(), f"\nPurity: {pur:.1%} (33% = chance, 100% = perfectly separated)")
