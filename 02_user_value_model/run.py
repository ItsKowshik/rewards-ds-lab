"""Predict a new user's value in weeks 3-6 from their first two weeks.
Main lesson: a random train/test split flatters the model when behaviour drifts over time."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

out = pathlib.Path(__file__).parent


def simulate(n=40_000, seed=3):
    rng = np.random.default_rng(seed)
    cohort = rng.integers(0, 20, n)                        # signup week
    v = rng.lognormal(0, 0.8, n)                           # latent value, unobserved
    drift = 1.0 - 0.015 * cohort                           # later cohorts monetise less
    dev = rng.choice(["android", "ios", "web"], n, p=[0.55, 0.35, 0.10])
    ios_boost = np.where(dev == "ios", 1.25, 1.0)
    s1 = rng.poisson(3 * v ** 0.5 + 1); s2 = rng.poisson(2.5 * v ** 0.5 + 0.5)
    r1 = rng.gamma(2, 0.25 * v * ios_boost); r2 = rng.gamma(2, 0.22 * v * ios_boost)
    target = rng.gamma(4, 0.30 * v * ios_boost * drift)    # revenue weeks 3-6
    return pd.DataFrame(dict(cohort=cohort, device=dev, s1=s1, s2=s2, r1=r1, r2=r2,
                             r12=r1 + r2, y=target))


df = simulate()
df = pd.get_dummies(df, columns=["device"], dtype=float)
X_cols = [c for c in df.columns if c not in ("y", "cohort")]


def fit_eval(tr, te, name):
    gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=0)
    gbm.fit(tr[X_cols], tr.y)
    lin = Ridge(alpha=1.0).fit(tr[X_cols], tr.y)
    naive = te.r12 * (tr.y.mean() / tr.r12.mean())          # scale early revenue, no model
    res = {}
    for label, pred in [("naive_scaled_early_rev", naive), ("ridge", lin.predict(te[X_cols])),
                        ("gbm", gbm.predict(te[X_cols]))]:
        res[label] = dict(rmse=round(float(np.sqrt(mean_squared_error(te.y, pred))), 4),
                          r2=round(float(r2_score(te.y, pred)), 4),
                          spearman=round(float(spearmanr(te.y, pred)[0]), 4),
                          bias=round(float(pred.mean() - te.y.mean()), 4))
    return res, gbm.predict(te[X_cols])


rng = np.random.default_rng(0)
rand_idx = rng.permutation(len(df)); cut = int(0.7 * len(df))
res_random, _ = fit_eval(df.iloc[rand_idx[:cut]], df.iloc[rand_idx[cut:]], "random")
train, test = df[df.cohort < 14], df[df.cohort >= 14]       # train on past cohorts, test on later ones
res_time, pred_time = fit_eval(train, test, "time")

# decile calibration + capture of top spenders on the time split
t = test.assign(pred=pred_time)
t["decile"] = pd.qcut(t.pred, 10, labels=False, duplicates="drop")
cal = t.groupby("decile").agg(pred=("pred", "mean"), actual=("y", "mean")).round(3)
top = t[t.decile == 9].y.sum() / t.y.sum()
R = dict(random_split=res_random, time_split=res_time,
         top_decile_share_of_revenue=round(float(top), 3), n_train=len(train), n_test=len(test))
json.dump(R, open(out / "results.json", "w"), indent=2)
cal.to_csv(out / "calibration.csv")

plt.figure(figsize=(4.6, 4))
plt.plot(cal.pred, cal.actual, "o-"); m = float(cal.values.max())
plt.plot([0, m], [0, m], "--", color="grey")
plt.xlabel("mean predicted (decile)"); plt.ylabel("mean actual"); plt.title("Calibration, later cohorts")
plt.tight_layout(); plt.savefig(out / "calibration.png", dpi=140)
print(json.dumps(R, indent=1)); print(cal)
