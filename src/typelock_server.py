"""python typelock_server.py   ->  open http://localhost:8765 in a browser  (debug scores: python typelock_server.py --debug; kiosk: --kiosk)"""
import json, pickle, random, sys, time, os, subprocess, threading, numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import typelock_core as C
import sklearn
def load_model():
    return pickle.load(open("typelock_model.pkl", "rb"))
if not os.path.exists("typelock_model.pkl"):        # the model file is not in the repo (it is built from private data) -> train on first run
    _csv = C.find_data()
    if _csv is None: sys.exit("typelock_model.pkl not found and no dataset available. First run: python train_final.py ../data/typelock_v41_FINAL.csv")
    print("No model found, training now (about 1 minute)...", flush=True); subprocess.run([sys.executable, "train_final.py", _csv], check=True)
M = load_model()
if M.get("sk") != sklearn.__version__:      # model was built with another scikit-learn version -> retrain locally (about 1 min)
    print(f"\n*** Model was built with scikit-learn {M.get('sk')}, this machine has {sklearn.__version__}. Retraining locally (about 1 minute)... ***", flush=True)
    _csv = C.find_data()
    if _csv is None: sys.exit("Dataset not found. Place typelock_v41_FINAL.csv in data/ (see data/README.md) or use the demo data, then run again.")
    subprocess.run([sys.executable, "train_final.py", _csv], check=True); M = load_model()
et, sv = M["models"]; F, THR, MEMBERS, BANK = M["F"], M["thr"], M["members"], M["bank"]
IDM, ID_CONF = M["idm"], M["id_conf"]
POOL = ["My Karachi secret code is 2026!", "Quick brown foxes jump over 13 lazy dogs.", "Please open the vault, Karachi 786?",
        "Hello World, DUET is my campus #24.", "Tea at 5pm near the old library, ok!"]
MODE_TXT = {"normal": "NORMAL: your usual speed", "fast": "FAST: as fast as you can, without stopping",
            "slow": "SLOW: very slowly, one key at a time", "mixed": "MIXED: part fast, part slow",
            "onehand": "ONE HAND: type with one hand only"}
LOCK_MODES = ["normal", "fast", "slow"]   # the three modes present in the final dataset
ACTIVE = [2, 3]                       # the two sentences used in the final dataset
MAX_TRIES, LOCK_SECS = 3, 30
DEBUG = "--debug" in sys.argv
KIOSK = "--kiosk" in sys.argv        # startup mode: after Granted, close the browser and stop the server
ROUND_MODES = ["slow", "normal", "fast"]       # one round = all three levels, random order
S = dict(name="", tries=0, last_sid=-1, sid=0, mode="normal", locked_until=0, granted=False, order=[], step=0, res=[], bad=0)

def new_challenge():                            # naya round shuru
    order = ROUND_MODES[:]; random.shuffle(order)
    S.update(order=order, step=0, res=[], bad=0); next_step()
def next_step():
    sid = random.choice([i for i in ACTIVE if i != S["last_sid"]])
    S.update(sid=sid, last_sid=sid, mode=S["order"][S["step"]])
def is_replay(codes, down):
    b = BANK.get(tuple(codes))
    if b is None: return False
    dd = np.diff(down); return bool(np.min(np.mean(np.abs(b - dd), axis=1)) < 25.0)   # a human cannot type the same sentence twice with identical timing
def step_score(ev, text):
    """-> (status, gate, id_probs).  status: ok / retry (typo / too short) / replay"""
    if text != POOL[S["sid"]] or any(e["code"] in C.BAD for e in ev) or any(e["up"] is None for e in ev): return "retry", 0, None
    ev = sorted(ev, key=lambda e: e["down"]); code = [e["code"] for e in ev]
    down = [e["down"] for e in ev]; up = [e["up"] for e in ev]
    if is_replay(code, down): return "replay", 0, None
    f = C.feats(code, down, up)
    if f is None: return "retry", 0, None
    x = C.vectorize(f, S["mode"], F).reshape(1, -1)
    cls = list(et.classes_); g = 1 - ((et.predict_proba(x) + sv.predict_proba(x)) / 2)[0, cls.index("NEG")]
    Pi = sum(m.predict_proba(x) for m in IDM)[0] / len(IDM)
    return "ok", float(g), Pi
def round_decision():
    g = float(np.mean([r[0] for r in S["res"]])); P = np.mean([r[1] for r in S["res"]], 0); i = int(P.argmax()); who = list(IDM[0].classes_)[i]
    return bool(g > THR and P[i] >= ID_CONF), f"ROUND gate {g:.2f} (need >{THR:.2f}) | id {who} {P[i]:.2f} (need {ID_CONF}) | steps " + ", ".join(f"{m}:{r[0]:.2f}" for m, r in zip(S["order"], S["res"])), who

def close_kiosk():
    time.sleep(3.5)          # show "Welcome <name>" for 3.5 s, then release the lock
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Process -Filter \"name='msedge.exe'\" | Where-Object { $_.CommandLine -like '*typelock_profile*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"], timeout=15)
    except Exception: pass
    os._exit(0)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj, code=200, ctype="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def state(self):
        if S["granted"]: return dict(status="granted", name=S["name"])
        if time.time() < S["locked_until"]: return dict(status="locked", wait=int(S["locked_until"] - time.time()))
        return dict(status="challenge", sentence=POOL[S["sid"]], instr=MODE_TXT[S["mode"]], tries_left=MAX_TRIES - S["tries"], step=S["step"] + 1, steps=len(ROUND_MODES))
    def do_GET(self):
        if self.path == "/challenge":
            if S["tries"] >= MAX_TRIES and time.time() >= S["locked_until"]: S["tries"] = 0; new_challenge()
            return self.send(self.state())
        if self.path == "/reset":
            S.update(granted=False, tries=0, locked_until=0, name=""); new_challenge(); return self.send(self.state())
        if self.path in ("/", "/index.html"): S.update(granted=False, name=""); new_challenge()      # refresh par lock band + naya round (step 4/3 bug fix)
        self.send(open("lock.html", "rb").read(), ctype="text/html; charset=utf-8")
    def fail_round(self):
        S["tries"] += 1
        if S["tries"] >= MAX_TRIES: S["locked_until"] = time.time() + LOCK_SECS
        new_challenge(); st = self.state(); st["denied"] = True; return self.send(st)
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if S["granted"] or time.time() < S["locked_until"]: return self.send(self.state())
        try: st_, g, P = step_score(d["events"], d["text"])
        except Exception as e:
            print("ERROR step_score:", repr(e), flush=True); st_, g, P = "retry", 0, None
        if DEBUG: print(f"  step {S['step']+1}/3 [{S['mode']}] {st_} gate {g:.2f}")
        if st_ == "replay": return self.fail_round()
        if st_ == "retry":
            S["bad"] += 1
            if S["bad"] > 3: return self.fail_round()          # too many mistyped attempts
            r = self.state(); r["retry"] = True; return self.send(r)
        S["res"].append((g, P)); S["step"] += 1
        if S["step"] < len(ROUND_MODES): next_step(); return self.send(self.state())
        ok, why, who = round_decision()
        if DEBUG: print(("GRANT " if ok else "DENY  ") + why)
        if ok:
            S["granted"] = True; S["name"] = who; r = self.send(self.state())
            if KIOSK: threading.Thread(target=close_kiosk, daemon=True).start()
            return r
        self.fail_round()
new_challenge()
print("TypeLock running at http://127.0.0.1:8765  (Ctrl+C to stop)", flush=True)
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
