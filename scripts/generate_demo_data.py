"""Generate a SYNTHETIC keystroke dataset with the same schema as the private TypeLock dataset.

The real dataset (69 participants) is not published for privacy reasons. This generator lets anyone run
the whole pipeline (training, evaluation, server) end to end. The data is simulated: each person gets
their own typing "habit" parameters, and each trial is sampled from them. Numbers obtained on it are
NOT comparable to the paper/report results on real people.

    python scripts/generate_demo_data.py [output.csv] [--seed 0]
"""
import sys, string, numpy as np, pandas as pd

SENTENCES = {2: "Please open the vault, Karachi 786?", 3: "Hello World, DUET is my campus #24."}
SHIFT_SYMBOLS = {"?": "Slash", "#": "Digit3", "!": "Digit1"}
PLAIN_SYMBOLS = {",": "Comma", ".": "Period", " ": "Space"}
MEMBERS = ["Alice", "Bob", "Carol"]
MODE_SPEED = {"normal": 1.0, "fast": 0.62, "slow": 1.9}


def key_plan(sentence):
    """-> list of (key code, needs_shift) for each character."""
    plan = []
    for ch in sentence:
        if ch.isalpha(): plan.append(("Key" + ch.upper(), ch.isupper()))
        elif ch.isdigit(): plan.append(("Digit" + ch, False))
        elif ch in SHIFT_SYMBOLS: plan.append((SHIFT_SYMBOLS[ch], True))
        else: plan.append((PLAIN_SYMBOLS[ch], False))
    return plan


def new_person(rng, base=None, spread=1.0):
    """Habit parameters of one typist (optionally a noisy imitation of `base`)."""
    if base is not None:
        p = dict(base)
        p["speed"] *= rng.lognormal(0, 0.25); p["pause_p"] = float(np.clip(p["pause_p"] + rng.normal(0, 0.03), 0, 0.3))
        return p
    return dict(speed=rng.lognormal(np.log(210), 0.28 * spread), jitter=rng.uniform(0.18, 0.42), dwell_r=rng.uniform(0.35, 0.8),
                pause_p=rng.uniform(0.02, 0.14), shift_lead=rng.uniform(25, 110), space_r=rng.uniform(0.8, 1.25),
                overlap=rng.uniform(0.0, 0.3), rhythm=rng.uniform(-0.1, 0.4))


def trial_events(rng, p, sid, speed_mult, drift=1.0):
    plan = key_plan(SENTENCES[sid]); t = 0.0; ev = []; prev = 0.0
    for code, shift in plan:
        base = p["speed"] * speed_mult * drift
        step = base * rng.lognormal(0, p["jitter"]) * (1 + p["rhythm"] * (prev - 1))
        prev = step / base
        if rng.random() < p["pause_p"]: step *= rng.uniform(2.6, 4.0)
        t += step
        dwell = base * p["dwell_r"] * rng.lognormal(0, 0.25) * (p["space_r"] if code == "Space" else 1.0)
        dwell *= (1 + p["overlap"])
        if shift:
            lead = p["shift_lead"] * rng.uniform(0.7, 1.3)
            ev.append(("ShiftLeft", t - lead, t + dwell * 0.6))
        ev.append((code, t, t + dwell))
    ev.sort(key=lambda e: e[1]); t0 = ev[0][1]
    return [(c, d - t0, u - t0) for c, d, u in ev]


def build(seed=0):
    rng = np.random.default_rng(seed); rows = []
    def add(name, role, sitting, trial, mode, sid, ev, target=""):
        total = max(u for _, _, u in ev)
        for i, (c, d, u) in enumerate(ev):
            rows.append(dict(device_id="DEMO", name=name, role=role, sitting=sitting, trial=trial, mode=mode, sentence_id=sid,
                             target_member=target, keyboard="laptop", device="DEMO", seq=i, code=c, down_ms=round(d, 1), up_ms=round(u, 1),
                             total_ms=round(total, 1), backspace_in_trial=0, version="demo", ts="", person_no=0.0, holdout=0.0))
    habits = {m: new_person(rng, spread=0.6) for m in MEMBERS}
    for m in MEMBERS:                                         # 4 sittings x 35 trials
        for s in range(1, 5):
            drift = rng.lognormal(0, 0.05); modes = ["normal"] * 20 + ["fast"] * 8 + ["slow"] * 7; rng.shuffle(modes)
            for t, mode in enumerate(modes, 1):
                sid = (2, 3)[t % 2]; add(m, "member", str(s), t, mode, sid, trial_events(rng, habits[m], sid, MODE_SPEED[mode], drift))
    for i in range(48):                                       # OTHER: 48 people x 8 trials (6 normal + 2 fast)
        p = new_person(rng); name = f"person_{i:02d}"
        for t, mode in enumerate(["normal"] * 6 + ["fast"] * 2, 1):
            sid = (2, 3)[t % 2]; add(name, "other", "1", t, mode, sid, trial_events(rng, p, sid, MODE_SPEED[mode]))
    atk = ["atk-copy"] * 2 + ["atk-veryfast"] * 2 + ["atk-veryslow"] * 2 + ["atk-onefinger", "atk-onehand", "atk-stopstart", "atk-rhythm"]
    sp = {"atk-copy": 1.0, "atk-veryfast": 0.5, "atk-veryslow": 2.6, "atk-onefinger": 2.2, "atk-onehand": 1.5, "atk-stopstart": 1.4, "atk-rhythm": 1.2}
    for i in range(15):                                       # ATTACK: 15 attackers x 10 imitation trials
        target = MEMBERS[i % 3]; p = new_person(rng, base=habits[target]); name = f"attacker_{i:02d}"
        for t, mode in enumerate(atk, 1):
            sid = (2, 3)[t % 2]; q = dict(p); q["pause_p"] = 0.25 if mode == "atk-stopstart" else q["pause_p"]
            q["jitter"] = 0.6 if mode == "atk-rhythm" else q["jitter"]
            add(name, "attack", "1", t, mode, sid, trial_events(rng, q, sid, sp[mode]), target)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    out = args[0] if args and not args[0].isdigit() else "data/demo_keystrokes.csv"
    df = build(seed); df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df):,} key events | roles: {df.groupby('role').apply(lambda g: g.groupby(['name','sitting','trial']).ngroups).to_dict()} trials")
