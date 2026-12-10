import numpy as np
MODES = ["normal", "fast", "slow", "mixed", "onehand"]
MAP = {"atk-copy":"normal","atk-veryfast":"fast","atk-veryslow":"slow","atk-onefinger":"onehand","atk-onehand":"onehand",
       "atk-stopstart":"mixed","atk-rhythm":"mixed","atk-bot":"normal","atk-replay":"normal"}
BAD = ["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Home","End","Delete","Tab","Insert","PageUp","PageDown","CapsLock",
       "ControlLeft","ControlRight","AltLeft","AltRight","MetaLeft","MetaRight"]

def feats(code, down, up):
    """code/down/up: per-key arrays in typing order. Returns speed-independent features (None if too short)."""
    c = np.asarray(code); d = np.asarray(down, float); u = np.asarray(up, float); n = len(d)
    if n < 12: return None
    dwell = u - d; dd = np.diff(d); ud = d[1:] - u[:-1]
    total = max(u.max() - d[0], 1); md = np.median(dd) + 1e-6; f = {}
    f["per_key_ms"] = total / n
    f["dwell_mean_r"] = dwell.mean() / md; f["dwell_std_r"] = dwell.std() / md
    f["dwell_cv"] = dwell.std() / (dwell.mean() + 1e-6); f["dd_cv"] = dd.std() / (dd.mean() + 1e-6)
    for q in (10, 25, 75, 90): f[f"dd_p{q}_r"] = np.percentile(dd, q) / md
    f["ud_mean_r"] = ud.mean() / md; f["overlap_frac"] = (ud < 0).mean()
    f["pause_frac"] = (dd > 2.5 * md).mean(); f["longest_pause_r"] = dd.max() / md
    sp = dwell[c == "Space"]; f["space_dwell_r"] = (sp.mean() / dwell.mean()) if len(sp) else 1.0
    sh = np.array([("Shift" in k) for k in c]); f["shift_n"] = sh.sum()
    f["shift_dwell_r"] = (dwell[sh].mean() / dwell.mean()) if sh.any() else 1.0
    lead = [d[i+1] - d[i] for i in np.where(sh[:-1])[0] if i + 1 < n]
    f["shift_lead_r"] = (np.mean(lead) / md) if lead else 1.0
    f["backspace_n"] = (c == "Backspace").sum(); f["backspace_flag"] = float(f["backspace_n"] > 0)
    f["rhythm_ac1"] = np.corrcoef(dd[:-1], dd[1:])[0, 1] if len(dd) > 3 else 0.0
    f["first_half_ratio"] = dd[:len(dd)//2].mean() / (dd[len(dd)//2:].mean() + 1e-6)
    return f

def vectorize(f, mode, F):
    row = [f[k] for k in F] + [1.0 if mode == m else 0.0 for m in MODES]
    v = np.nan_to_num(np.array(row, float), nan=0.0, posinf=0.0, neginf=0.0)
    return v


def find_data():
    """Locate the dataset CSV (data/ folder; the real dataset is not part of the public repo)."""
    import os
    return next((p for p in ("typelock_v41_FINAL.csv", "../data/typelock_v41_FINAL.csv", "data/typelock_v41_FINAL.csv") if os.path.exists(p)), None)
