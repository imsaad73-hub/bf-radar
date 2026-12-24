"""Statistics used by the tables, figures and text. The replicate is the unit of analysis."""
import numpy as np
from scipy.stats import wilcoxon, t as tdist
def ci(x): x = np.asarray(x, float); h = tdist.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.std(ddof=1), x.mean() - h, x.mean() + h
def paired(a, b, seed=0):
    """Mean paired difference a - b with a 95% bootstrap interval and the two-sided Wilcoxon signed-rank p-value."""
    d = np.asarray(a, float) - np.asarray(b, float); bs = d[np.random.default_rng(seed).integers(len(d), size=(10000, len(d)))].mean(1)
    return dict(diff=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), p=1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue), wins=int((d < 0).sum()))
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); r = np.empty(len(ps)); m = 0
    for k, i in enumerate(o): m = max(m, ps[i] * (len(ps) - k)); r[i] = min(1, m)
    return r
