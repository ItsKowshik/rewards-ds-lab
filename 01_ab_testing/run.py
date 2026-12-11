import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.simulate import make_users, run_experiment, true_tau
import ab

out = pathlib.Path(__file__).parent
users = make_users()
exp = run_experiment(users)
true_ate = exp.tau_true.mean()
R = {"true_ate": round(float(true_ate), 4)}

# 1. SRM
c, p = ab.srm_check((exp.treat == 1).sum(), (exp.treat == 0).sum())
R["srm_clean_p"] = round(float(p), 3)
bad = run_experiment(users, srm_break=0.03)
c2, p2 = ab.srm_check((bad.treat == 1).sum(), (bad.treat == 0).sum())
R["srm_broken_p"] = float(f"{p2:.2e}")

# 2. ATE, plain vs CUPED
y, t = exp.rev14.values, exp.treat.values
d, se, ci, pv = ab.ate(y, t)
y_adj, theta = ab.cuped(y, exp.pre_rev.values, t)
d2, se2, ci2, pv2 = ab.ate(y_adj, t)
R.update(ate_plain=round(float(d), 4), se_plain=round(float(se), 4),
         ate_cuped=round(float(d2), 4), se_cuped=round(float(se2), 4),
         se_reduction_pct=round(100 * (1 - se2 / se), 1), theta=round(float(theta), 3))

# 3. Power
sd = y.std(ddof=1)
R["n_per_arm_for_mde_0.05"] = ab.power_n_per_arm(sd, 0.05)
R["n_per_arm_for_mde_0.05_cuped"] = ab.power_n_per_arm(y_adj.std(ddof=1), 0.05)

# 4. Peeking
pk, fin = ab.peeking_false_positive_rate()
R.update(peeking_false_positive=round(pk, 3), single_look_false_positive=round(fin, 3))

# 5. Uplift (T-learner) graded against ground truth
rng = np.random.default_rng(5)
idx = rng.permutation(len(exp)); cut = int(0.6 * len(exp))
tr, te = exp.iloc[idx[:cut]], exp.iloc[idx[cut:]]
feats = ["tenure", "sessions", "pre_rev"]
score = ab.t_learner_uplift(tr, te, feats)
R["uplift_corr_with_true_tau"] = round(float(np.corrcoef(score, te.tau_true)[0, 1]), 3)
# policy: treat only users with predicted uplift > 0
pol = score > 0
R["treat_share_policy"] = round(float(pol.mean()), 3)
R["true_gain_per_user_treat_all"] = round(float(te.tau_true.mean()), 4)
R["true_gain_per_user_policy"] = round(float((te.tau_true * pol).mean()), 4)
R["true_gain_per_user_oracle"] = round(float(te.tau_true.clip(lower=0).mean()), 4)

xs, qs = ab.qini_curve(te.rev14.values, te.treat.values, score)
xr, qr = ab.qini_curve(te.rev14.values, te.treat.values, rng.random(len(te)))
plt.figure(figsize=(5, 3.4))
plt.plot(xs, qs, label="T-learner"); plt.plot(xr, qr, "--", label="random order")
plt.xlabel("share of users treated (highest predicted uplift first)")
plt.ylabel("cumulative incremental revenue"); plt.legend(); plt.tight_layout()
plt.savefig(out / "qini.png", dpi=140)

json.dump(R, open(out / "results.json", "w"), indent=2)
for k, v in R.items(): print(f"{k:34s} {v}")
