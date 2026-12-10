"""python train_final.py typelock_FINAL.csv  ->  typelock_model.pkl"""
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
    rows.append(dict(f=f, mode=mode, person=k[0]+"|"+k[1], name=k[1], role=k[2], sitting=str(k[3]), raw=g["mode"].iloc[0]))
    if k[2] == "member":
        bank.setdefault(tuple(g.code.values), []).append(np.diff(g.down_ms.values))
F = list(rows[0]["f"].keys())
X = np.stack([C.vectorize(r["f"], r["mode"], F) for r in rows])
meta = pd.DataFrame([{k: r[k] for k in ("person","name","role","sitting","raw")} for r in rows])
members = sorted(meta[meta.role == "member"].name.unique())
y = np.where(meta.role == "member", meta.name, "NEG")
print("trials:", meta.role.value_counts().to_dict(), "| members:", members)

from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
ID_CONF = 0.55  # minimum identity-model confidence required to name a member (0.6 = strict, 0.5 = lenient)
def fit(Xt, yt):          # Stage 1: gate (member vs outsider)
    et = ExtraTreesClassifier(600, class_weight="balanced_subsample", min_samples_leaf=2, random_state=0, n_jobs=-1).fit(Xt, yt)
    sv = make_pipeline(StandardScaler(), SVC(C=3, probability=True, class_weight="balanced", random_state=0)).fit(Xt, yt)
    return et, sv
def gate(models, Xe):
    et, sv = models; cls = list(et.classes_)
    return 1 - ((et.predict_proba(Xe) + sv.predict_proba(Xe)) / 2)[:, cls.index("NEG")]
def fit_id(Xt, yt):       # Stage 2: identity among the 3 members (SVM+LR+LDA)
    return [make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0)).fit(Xt, yt),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xt, yt),
            make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()).fit(Xt, yt)]
def ident(ms, Xe):
    P = sum(m.predict_proba(Xe) for m in ms) / len(ms); return P.max(1), np.array(ms[0].classes_)[P.argmax(1)]

isneg_all = (meta.role != "member").values
Xm, mt = X[~isneg_all], meta[~isneg_all].reset_index(drop=True)
# --- CV: gate = person-group (naye log), ID = leave-one-sitting-out ---
neg_people = sorted(meta[meta.role != "member"].person.unique()); gid = {p: i % 4 for i, p in enumerate(neg_people)}
rows_out = []
for fold in range(4):
    g = meta.person.map(gid).fillna(-1).values
    tr = (~isneg_all & (meta.sitting == "1").values) | (isneg_all & (g != fold))
    te = (isneg_all & (g == fold)) | ((~isneg_all & (meta.sitting != "1").values) if fold == 0 else False)
    m = fit(X[tr], y[tr]); mt_ = meta[te].reset_index(drop=True)
    idall = fit_id(Xm, mt.name)       # identity model trained on members only, applied to negatives
    ic, inm = ident(idall, X[te])
    rows_out.append(mt_.assign(gate=gate(m, X[te]), idc=ic, idn=inm))
# --- ROUND CV: 1 round = 3 levels (slow+normal+fast), decision made on all three combined ---
MODES = ["slow", "normal", "fast"]; rng = np.random.default_rng(0)
Pall = {}
R = pd.concat(rows_out, ignore_index=True)
def idP(ms, Xe): return sum(m.predict_proba(Xe) for m in ms) / len(ms)
G = np.full(len(meta), np.nan); PI = np.full((len(meta), len(members)), np.nan)
idall = fit_id(Xm, mt.name)
for fold in range(4):
    g = meta.person.map(gid).fillna(-1).values
    tr = (~isneg_all & (meta.sitting == "1").values) | (isneg_all & (g != fold)); te = isneg_all & (g == fold)
    m = fit(X[tr], y[tr]); G[te] = gate(m, X[te]); PI[te] = idP(idall, X[te])
    if fold == 0:
        for s_ in ["2", "3", "4"]:
            sel = (~isneg_all) & (meta.sitting == s_).values; k = (mt.sitting != s_).values
            G[sel] = gate(m, X[sel]); PI[sel] = idP(fit_id(Xm[k], mt.name[k]), X[sel])
meta["gate"] = G; meta["pmode"] = meta.raw.map(lambda r: C.MAP.get(r, r))
for i, mn in enumerate(members): meta["p_" + mn] = PI[:, i]
V = meta[meta.gate.notna()].reset_index(drop=True)
def rd(rows): return np.mean([r.gate for r in rows]), np.mean([[r["p_" + m] for m in members] for r in rows], 0)
RM = []
Mv = V[V.role == "member"]
for nm in members:
    for s_ in ["2", "3", "4"]:
        gm = Mv[(Mv.name == nm) & (Mv.sitting == s_)]; pools = [gm[gm.pmode == m] for m in MODES]
        if any(len(p) == 0 for p in pools): continue
        for _ in range(170): RM.append((nm, rd([p.iloc[rng.integers(len(p))] for p in pools])))
Nv = V[V.role != "member"]; pools = {m: Nv[Nv.pmode == m] for m in MODES}; people = Nv.person.unique(); RN = []
for _ in range(6000):
    own = Nv[Nv.person == people[rng.integers(len(people))]]; rows = []
    for m in MODES:
        p = own[own.pmode == m]; p = pools[m] if len(p) == 0 else p; rows.append(p.iloc[rng.integers(len(p))])
    RN.append(rd(rows))
thr = float(np.quantile([gt if P.max() >= ID_CONF else 0 for gt, P in RN], 0.99))     # FAR ~1% per round
ok = [(gt > thr and P.max() >= ID_CONF) for _, (gt, P) in RM]
good = np.mean([o and members[P.argmax()] == n for o, (n, (gt, P)) in zip(ok, RM)]); wrong = np.mean([o and members[P.argmax()] != n for o, (n, (gt, P)) in zip(ok, RM)])
far = np.mean([(gt > thr and P.max() >= ID_CONF) for gt, P in RN])
print(f"\nROUND CV (1 round = slow+normal+fast): gate thr={thr:.2f}, ID conf>={ID_CONF}")
print(f"member per-round accepted with CORRECT name {good:.1%} | with WRONG name {wrong:.1%}")
print(f"outsider per-round accepted {far:.1%}")
print(f"member in (correct name) within 3 rounds: {1-(1-good)**3:.1%} | any outsider in within 3 rounds: {1-(1-far)**3:.1%}")

models = fit(X, y); idm = fit_id(Xm, mt.name)
import sklearn
pickle.dump(dict(sk=sklearn.__version__, models=models, idm=idm, id_conf=ID_CONF, F=F, thr=thr, members=members,
                 bank={k: np.stack(v) for k, v in bank.items()}), open("typelock_model.pkl", "wb"))
print("saved typelock_model.pkl")
