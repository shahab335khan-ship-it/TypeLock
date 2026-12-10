import sys
src=open("train_final.py").read().split("isneg_all = ")[0]
import os
CSV = sys.argv[1] if len(sys.argv) > 1 else next((p for p in ("typelock_v41_FINAL.csv", "../data/typelock_v41_FINAL.csv") if os.path.exists(p)), "typelock_v41_FINAL.csv")
exec(src.replace("sys.argv[1]", repr(CSV)))
rng=np.random.default_rng(0)
def idP(ms,Xe): return sum(m.predict_proba(Xe) for m in ms)/len(ms)
isn=(meta.role!="member").values; Xm,mt=X[~isn],meta[~isn].reset_index(drop=True)
mem=list(members)
neg_people=sorted(meta[isn].person.unique()); gid={p:i%4 for i,p in enumerate(neg_people)}
G=np.full(len(meta),np.nan); PI=np.full((len(meta),3),np.nan)
idall=fit_id(Xm,mt.name)
for fold in range(4):
    g=meta.person.map(gid).fillna(-1).values
    tr=(~isn&(meta.sitting=="1").values)|(isn&(g!=fold)); te=isn&(g==fold)
    m=fit(X[tr],y[tr]); G[te]=gate(m,X[te]); PI[te]=idP(idall,X[te])
    if fold==0:
        for s_ in ["2","3","4"]:
            sel=(~isn)&(meta.sitting==s_).values
            ms=fit_id(Xm[(mt.sitting!=s_).values],mt.name[(mt.sitting!=s_).values])
            G[sel]=gate(m,X[sel]); PI[sel]=idP(ms,X[sel])
meta["gate"]=G; meta["pmode"]=meta.raw.map(lambda r:C.MAP.get(r,r))
for i,mn in enumerate(mem): meta["p_"+mn]=PI[:,i]
V=meta[meta.gate.notna()].reset_index(drop=True)
print("modes in negatives:",V[V.role!="member"].pmode.value_counts().to_dict())
MODES=["slow","normal","fast"]
def rounds_member(n=1500):
    out=[]
    M=V[V.role=="member"]
    for nm in mem:
        for s_ in ["2","3","4"]:
            gm=M[(M.name==nm)&(M.sitting==s_)]
            pools=[gm[gm.pmode==m] for m in MODES]
            if any(len(p)==0 for p in pools): continue
            for _ in range(n//9): out.append((nm,[p.iloc[rng.integers(len(p))] for p in pools]))
    return out
def rounds_neg(n=6000):
    N=V[V.role!="member"]; out=[]
    pools={m:N[N.pmode==m] for m in MODES}
    people=N.person.unique()
    for _ in range(n):
        pr=people[rng.integers(len(people))]; own=N[N.person==pr]; rows=[]
        for m in MODES:
            p=own[own.pmode==m]
            if len(p)==0: p=pools[m]            # this person did not do this level -> use another outsider's trial of that level
            rows.append(p.iloc[rng.integers(len(p))])
        out.append((pr,rows))
    return out
RM,RN=rounds_member(),rounds_neg()
def agg(rows):
    gs=np.array([r.gate for r in rows]); P=np.array([[r["p_"+m] for m in mem] for r in rows])
    return gs, P
def summarize(RM,RN,cmin):
    # round score: mean gate (only those whose avg-ID conf >=cmin)
    def sc(rr):
        gs,P=agg(rr[1]); Pm=P.mean(0); return gs.mean(),gs.min(),Pm.max(),mem[Pm.argmax()]
    A=[sc(r) for r in RM]; B=[sc(r) for r in RN]
    return A,B
print("\nROUND = 3 levels, mean-gate & avg ID conf (per-round FAR target 3%)")
A,B=summarize(RM,RN,0)
nm=[r[0] for r in RM]
for c in [0,.5,.6,.7,.8]:
    thr=np.quantile([b[0] if b[2]>=c else 0 for b in B],.97)
    ok=[(a[0]>thr and a[2]>=c) for a in A]; good=[o and a[3]==n for o,a,n in zip(ok,A,nm)]; wrong=[o and a[3]!=n for o,a,n in zip(ok,A,nm)]
    far=np.mean([(b[0]>thr and b[2]>=c) for b in B]); g=np.mean(good)
    print(f"conf>={c}: thr={thr:.2f} correct {g:.1%} wrong {np.mean(wrong):.1%} FAR/round {far:.1%} | 3 tries: correct {1-(1-g)**3:.1%} outsider {1-(1-far)**3:.1%}")
print("\nstricter FAR 1%:")
for c in [0,.5,.6]:
    thr=np.quantile([b[0] if b[2]>=c else 0 for b in B],.99)
    ok=[(a[0]>thr and a[2]>=c) for a in A]; good=[o and a[3]==n for o,a,n in zip(ok,A,nm)]; wrong=[o and a[3]!=n for o,a,n in zip(ok,A,nm)]
    far=np.mean([(b[0]>thr and b[2]>=c) for b in B]); g=np.mean(good)
    print(f"conf>={c}: thr={thr:.2f} correct {g:.1%} wrong {np.mean(wrong):.1%} FAR/round {far:.1%} | 3 tries: correct {1-(1-g)**3:.1%} outsider {1-(1-far)**3:.1%}")
