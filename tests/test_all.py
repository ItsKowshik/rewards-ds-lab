import sys, pathlib, sqlite3, importlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "01_ab_testing")); sys.path.insert(0, str(root / "03_sql_pipeline"))
import numpy as np
from common.simulate import make_users, run_experiment
import ab


def test_srm_flags_broken_assignment_and_passes_clean():
    u = make_users(40_000)
    clean = run_experiment(u)
    bad = run_experiment(u, srm_break=0.05)
    assert ab.srm_check((clean.treat == 1).sum(), (clean.treat == 0).sum())[1] > 0.001
    assert ab.srm_check((bad.treat == 1).sum(), (bad.treat == 0).sum())[1] < 0.001


def test_ci_coverage_close_to_95_percent():
    hits, n_sims = 0, 150
    for s in range(n_sims):
        e = run_experiment(make_users(6000, seed=100 + s), seed=500 + s)
        _, _, (lo, hi), _ = ab.ate(e.rev14.values, e.treat.values)
        hits += lo <= e.tau_true.mean() <= hi          # same population: truth is the realised mean effect
    assert 0.88 <= hits / n_sims <= 0.99


def test_cuped_cuts_variance_without_moving_the_estimate():
    e = run_experiment(make_users(40_000))
    y, t = e.rev14.values, e.treat.values
    d, se, _, _ = ab.ate(y, t)
    y_adj, _ = ab.cuped(y, e.pre_rev.values, t)
    d2, se2, _, _ = ab.ate(y_adj, t)
    assert se2 < 0.95 * se and abs(d - d2) < 2 * se


def test_peeking_inflates_false_positives():
    pk, fin = ab.peeking_false_positive_rate(n_sims=600, n=2000)
    assert pk > 2 * fin


def test_sql_pipeline_reconciles_and_has_no_bad_rows():
    import gen_raw
    db = root / "03_sql_pipeline" / "test.db"
    gen_raw.build(db, n_users=1500)
    con = sqlite3.connect(db)
    for f in sorted((root / "03_sql_pipeline" / "sql").glob("*.sql")):
        con.executescript(f.read_text())
    one = lambda s: con.execute(s).fetchone()[0]
    assert one("SELECT COUNT(*) - COUNT(DISTINCT event_id) FROM stg_events") == 0
    assert one("SELECT COUNT(*) FROM stg_events WHERE user_id IS NULL OR (event_type='payout' AND amount<0)") == 0
    raw, dups = one("SELECT COUNT(*) FROM raw_events"), one("SELECT COUNT(*)-COUNT(DISTINCT event_id) FROM raw_events")
    assert raw - dups == one("SELECT COUNT(*) FROM stg_events") + one("SELECT COUNT(DISTINCT event_id) FROM rejected_events")
    # feature window: nothing after day 13 may leak into user_features
    assert one("SELECT MAX(sessions_14d) FROM user_features") <= 14
    con.close(); db.unlink()
