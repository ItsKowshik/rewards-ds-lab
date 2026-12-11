"""Synthetic rewards-app data with a KNOWN ground truth.

Why synthetic: with real logs you never learn the true effect of an offer, so you
cannot tell whether your analysis is right. Here the true per-user effect tau(x)
is stored, so every method in this repo can be graded against it.
"""
import numpy as np
import pandas as pd


def make_users(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.exponential(120, n).clip(1, 900)               # days since signup
    sessions = rng.poisson(np.exp(rng.normal(1.6, 0.6, n)))     # sessions in last 7 days
    device = rng.choice(["android", "ios", "web"], n, p=[0.55, 0.35, 0.10])
    country = rng.choice(["US", "DE", "BR", "IN", "UK"], n, p=[0.3, 0.15, 0.2, 0.2, 0.15])
    taste = rng.normal(0, 1, n)                                  # latent, never observed
    # revenue in the 14 days BEFORE the experiment (used for CUPED)
    pre_rev = np.maximum(0, 0.4 * np.log1p(sessions) + 0.3 * taste + rng.normal(0, 0.5, n))
    df = pd.DataFrame(dict(user_id=np.arange(n), tenure=tenure, sessions=sessions,
                           device=device, country=country, pre_rev=pre_rev, _taste=taste))
    return df


def true_tau(df):
    """True effect of the offer on 14-day revenue. Heterogeneous on purpose:
    helps lapsing users, does little for heavy users, slightly hurts brand-new ones."""
    lapsing = np.exp(-df["sessions"] / 4.0)
    new_penalty = -0.15 * (df["tenure"] < 14)
    return 0.80 * lapsing - 0.12 * (1 - lapsing) + new_penalty   # heavy users: reward cost > lift


def run_experiment(df, p_treat=0.5, seed=1, srm_break=0.0):
    """Randomise and generate outcomes. srm_break>0 silently drops that share of
    treated users from the log, to practise catching sample ratio mismatch."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["treat"] = (rng.random(len(d)) < p_treat).astype(int)
    tau = true_tau(d)
    base = 0.9 * d["pre_rev"] + 0.25 * np.log1p(d["sessions"]) + 0.2 * d["_taste"]
    noise = rng.normal(0, 1.0, len(d))
    # potential outcomes share the same noise, so the true effect on the OBSERVED metric is known
    y0 = np.maximum(0, base + noise)
    y1 = np.maximum(0, base + tau + noise)
    d["rev14"] = np.where(d["treat"] == 1, y1, y0)
    d["converted"] = (rng.random(len(d)) < 1 / (1 + np.exp(-(d["rev14"] - 1.0)))).astype(int)
    d["tau_true"] = y1 - y0          # realised individual effect on the metric we analyse
    if srm_break > 0:
        drop = (d["treat"] == 1) & (rng.random(len(d)) < srm_break)
        d = d[~drop].reset_index(drop=True)
    return d
