"""Simulation test against a running server (python typelock_server.py):
   python simulate_test.py   -> rounds for each of the 3 members plus outsider rounds; counts how often the right name appears.
   NOTE: trials are drawn from the training CSV plus a little noise, so numbers are slightly optimistic. The real test is live typing."""
import json, urllib.request as U, numpy as np, pandas as pd
def call(p, d=None):
    r = U.Request("http://localhost:8765" + p, data=json.dumps(d).encode() if d is not None else None, headers={"Content-Type": "application/json"}); return json.load(U.urlopen(r))
import os
_csv = next((p for p in ("typelock_v41_FINAL.csv", "../data/typelock_v41_FINAL.csv") if os.path.exists(p)), "typelock_v41_FINAL.csv")
df = pd.read_csv(_csv, keep_default_na=False, low_memory=False)
M = {"NORMAL": "normal", "FAST": "fast", "SLOW": "slow"}
def trial(role, nm, mode):
    g = df[(df["mode"] == ("atk-veryslow" if role == "attack" else mode)) & (df.role == role)]
    if nm: g = g[g.name == nm]
    keys = g.groupby(["device_id", "name", "sitting", "trial"]).size().index; k = keys[np.random.randint(len(keys))]
    t = g[(g.device_id == k[0]) & (g.name == k[1]) & (g.sitting == k[2]) & (g.trial == k[3])].sort_values("seq"); t0 = t.down_ms.min()
    j = np.random.normal(0, 35, len(t)); return [dict(code=c, down=float(a), up=float(b)) for c, a, b in zip(t.code, (t.down_ms.values - t0) + j, (t.up_ms.values - t0) + j)]
def run(role, nm):
    call("/reset"); st = call("/challenge")
    while st["status"] == "challenge" and not st.get("denied"):
        mode = M[st["instr"].split(":")[0]]
        if role == "other" and mode == "slow": role_, nm_ = "attack", None      # OTHER participants did no slow trials -> use attack slow trials
        else: role_, nm_ = role, nm
        st = call("/verify", dict(events=trial(role_, nm_, mode), text=st["sentence"]))
    return st.get("name", "DENIED")
N = 8
for nm in sorted(df[df.role == "member"].name.unique()):
    r = [run("member", nm) for _ in range(N)]; print(f"{nm}: correct name {r.count(nm)}/{N}, wrong name {sum(x not in (nm, 'DENIED') for x in r)}/{N}, denied {r.count('DENIED')}/{N}")
r = [run("other", None) for _ in range(N * 3)]; print(f"OUTSIDER (other participants): let in {sum(x != 'DENIED' for x in r)}/{len(r)}  (should be as low as possible)")
