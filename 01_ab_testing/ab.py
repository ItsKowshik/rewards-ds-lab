"""Experiment analysis toolkit: SRM, power, ATE, CUPED, peeking, uplift."""
import numpy as np
from scipy import stats


def srm_check(n_treat, n_ctrl, expected=0.5):
    n = n_treat + n_ctrl
    chi2 = (n_treat - n * expected) ** 2 / (n * expected) + (n_ctrl - n * (1 - expected)) ** 2 / (n * (1 - expected))
    return chi2, stats.chi2.sf(chi2, 1)          # p < 0.001 => do NOT trust the result


def ate(y, t, alpha=0.05):
    y1, y0 = y[t == 1], y[t == 0]
    diff = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    z = stats.norm.ppf(1 - alpha / 2)
    return diff, se, (diff - z * se, diff + z * se), 2 * stats.norm.sf(abs(diff / se))


def cuped(y, x, t):
    """Variance reduction with a pre-experiment covariate x. theta from pooled data
    keeps the estimate unbiased because x is unaffected by treatment."""
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    y_adj = y - theta * (x - x.mean())
    return y_adj, theta


def power_n_per_arm(sd, mde, alpha=0.05, power=0.8):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * (z * sd / mde) ** 2))


def peeking_false_positive_rate(n_sims=2000, n=4000, looks=10, alpha=0.05, seed=0):
    """A/A test (no true effect). Stop at the first look with p<alpha vs one look at the end."""
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(n // looks, n, looks).astype(int)
    peek_hits = final_hits = 0
    for _ in range(n_sims):
        a, b = rng.normal(size=n), rng.normal(size=n)
        ps = [stats.ttest_ind(a[:k], b[:k]).pvalue for k in checkpoints]
        peek_hits += min(ps) < alpha
        final_hits += ps[-1] < alpha
    return peek_hits / n_sims, final_hits / n_sims


def t_learner_uplift(train, test, feats):
    from sklearn.ensemble import GradientBoostingRegressor
    m1 = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0)
    m0 = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0)
    m1.fit(train.loc[train.treat == 1, feats], train.loc[train.treat == 1, "rev14"])
    m0.fit(train.loc[train.treat == 0, feats], train.loc[train.treat == 0, "rev14"])
    return m1.predict(test[feats]) - m0.predict(test[feats])


def qini_curve(y, t, score, bins=20):
    """Cumulative incremental revenue when treating the top-k% by predicted uplift."""
    order = np.argsort(-score)
    y, t = y[order], t[order]
    xs, qs = [0.0], [0.0]
    for k in np.linspace(len(y) / bins, len(y), bins).astype(int):
        yt, yc = y[:k][t[:k] == 1], y[:k][t[:k] == 0]
        if len(yt) == 0 or len(yc) == 0:
            continue
        qs.append((yt.mean() - yc.mean()) * k)
        xs.append(k / len(y))
    return np.array(xs), np.array(qs)
