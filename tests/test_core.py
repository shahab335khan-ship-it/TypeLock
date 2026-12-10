import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import typelock_core as C
import generate_demo_data as G


def _trial(seed=0, sid=2):
    rng = np.random.default_rng(seed)
    ev = G.trial_events(rng, G.new_person(rng), sid, 1.0)
    return [e[0] for e in ev], [e[1] for e in ev], [e[2] for e in ev]


def test_features_have_expected_shape_and_are_finite():
    f = C.feats(*_trial())
    assert f is not None and len(f) == 21
    assert all(np.isfinite(v) for v in f.values())


def test_too_short_trial_is_rejected():
    assert C.feats(list("abc"), [0, 1, 2], [1, 2, 3]) is None


def test_features_are_speed_invariant():
    code, down, up = _trial()
    f1 = C.feats(code, down, up)
    f2 = C.feats(code, np.array(down) * 2.0, np.array(up) * 2.0)   # same rhythm, half the speed
    for k in f1:
        if k != "per_key_ms":                      # absolute speed is the only non-invariant feature
            assert np.isclose(f1[k], f2[k], rtol=1e-6, atol=1e-6), k


def test_vectorize_appends_one_hot_mode():
    f = C.feats(*_trial()); F = list(f)
    v = C.vectorize(f, "fast", F)
    assert len(v) == len(F) + len(C.MODES) and v[len(F) + C.MODES.index("fast")] == 1.0 and v[len(F):].sum() == 1.0


def test_demo_generator_schema_and_roles():
    df = G.build(seed=1)
    assert {"device_id", "name", "role", "sitting", "trial", "mode", "seq", "code", "down_ms", "up_ms"} <= set(df.columns)
    assert set(df.role) == {"member", "other", "attack"} and df[df.role == "member"].name.nunique() == 3
    assert (df.up_ms >= df.down_ms).all()
