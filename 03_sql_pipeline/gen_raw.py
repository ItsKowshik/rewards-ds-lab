"""Generate a raw event log with realistic dirt, so the pipeline has something to catch."""
import sqlite3, numpy as np, pandas as pd

def build(db, n_users=8000, seed=7):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-10-01")
    rows = []; eid = 0
    install_day = rng.integers(0, 30, n_users)
    for u in range(n_users):
        d0 = int(install_day[u]); q = rng.uniform(0.15, 0.9)     # user quality
        rows.append((eid, u, "install", start + pd.Timedelta(days=d0, minutes=int(rng.integers(0, 1440))), 0.0)); eid += 1
        for d in range(d0, 45):
            if rng.random() < q * 0.8 ** ((d - d0) / 6 + 0.01):
                ts = start + pd.Timedelta(days=d, minutes=int(rng.integers(0, 1440)))
                rows.append((eid, u, "session", ts, 0.0)); eid += 1
                if rng.random() < 0.45:
                    rows.append((eid, u, "offer_view", ts, 0.0)); eid += 1
                    if rng.random() < 0.3:
                        rows.append((eid, u, "offer_complete", ts + pd.Timedelta(minutes=5), 0.0)); eid += 1
                        rows.append((eid, u, "payout", ts + pd.Timedelta(minutes=6), round(float(rng.gamma(2, 0.6)), 2))); eid += 1
    df = pd.DataFrame(rows, columns=["event_id", "user_id", "event_type", "ts", "amount"])
    df["ts"] = df.ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    # inject dirt
    dup = df.sample(150, random_state=1); df = pd.concat([df, dup], ignore_index=True)       # duplicate event_ids
    df.loc[df.sample(80, random_state=2).index, "user_id"] = None                           # missing user
    neg = df[df.event_type == "payout"].sample(25, random_state=3).index; df.loc[neg, "amount"] *= -1  # negative payout
    fut = df.sample(40, random_state=4).index; df.loc[fut, "ts"] = "2027-06-01 00:00:00"    # future timestamp
    df = df.sample(frac=1, random_state=9).reset_index(drop=True)
    con = sqlite3.connect(db); df.to_sql("raw_events", con, if_exists="replace", index=False); con.close()
    return df
