"""Statistics: one-sided Wilcoxon tests on question-level differences pooled over the two splits, per-split means,
bootstrap intervals, Holm correction and graded classifications.
"""

import numpy as np
from scipy import stats


def wilcoxon(diff, alternative):
    """Paired signed-rank test on differences (zeros dropped). Returns (median, mean, p)."""
    d = np.asarray(diff, float)
    nz = d[d != 0]
    if len(nz) == 0:
        return float(np.median(d)) if len(d) else 0.0, float(d.mean()) if len(d) else 0.0, 1.0
    p = stats.wilcoxon(nz, alternative=alternative).pvalue
    return float(np.median(d)), float(d.mean()), float(p)


def mcnemar(a, b, alternative="greater"):
    """Exact McNemar on paired booleans: H1 P(a & !b) > P(!a & b) for 'greater'. Returns (n10, n01, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    if n10 + n01 == 0:
        return n10, n01, 1.0
    return n10, n01, float(stats.binomtest(n10, n10 + n01, 0.5, alternative=alternative).pvalue)


def boot_ci(x, fn=np.mean, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    bs = [fn(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def verdict(p_pooled, est_test, est_valid, p_reversed=None):
    """Graded verdict (STRONG / SUPPORTED / PARTIAL / NOT SUPPORTED / REVERSED). est_* are the per-split estimates signed so that > 0 = predicted direction."""
    both = est_test is not None and est_valid is not None and est_test > 0 and est_valid > 0
    if p_reversed is not None and p_reversed < 0.05:
        return "REVERSED"
    if p_pooled < 0.01 and both:
        return "STRONG"
    if p_pooled < 0.05 and both:
        return "SUPPORTED"
    if p_pooled < 0.05 or (p_pooled < 0.15 and both):
        return "PARTIAL"
    return "NOT SUPPORTED"


def holm(ps):
    """Holm-adjusted p-values (same order as input)."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def fmt_p(p):
    return "—" if p is None else (f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}")


def paired_hypothesis(diff_test, diff_valid, two_sided=False):
    """diff_* = per-unit paired differences signed so that > 0 = predicted direction (two_sided: no prediction).
    Pooled Wilcoxon (test + valid units together) + per-split means -> graded verdict."""
    dt, dv = np.asarray(diff_test, float), np.asarray(diff_valid, float)
    d = np.concatenate([dt, dv])
    out = {"n": len(d), "n_test": len(dt), "n_valid": len(dv),
           "mean": float(d.mean()) if len(d) else None, "median": float(np.median(d)) if len(d) else None,
           "ci": boot_ci(d), "mean_test": float(dt.mean()) if len(dt) else None, "mean_valid": float(dv.mean()) if len(dv) else None}
    if len(d) == 0:
        out.update({"p": None, "verdict": "NO DATA"})
        return out
    if two_sided:
        _, _, p = wilcoxon(d, "two-sided")
        out.update({"p": p, "verdict": (f"DIFFERENCE DETECTED ({'positive' if d.mean() > 0 else 'negative'})" if p < 0.05
                                        else "NO DIFFERENCE DETECTED")})
        return out
    _, _, p = wilcoxon(d, "greater")
    _, _, prev = wilcoxon(d, "less")
    out.update({"p": p, "p_reversed": prev, "verdict": verdict(p, out["mean_test"], out["mean_valid"], prev)})
    return out


def hyp_row(name, h, unit=""):
    """Markdown table row for a paired hypothesis result."""
    ci = h.get("ci") or (None, None)
    f = lambda x: "—" if x is None else f"{x:+.3g}"
    return (f"| {name} | {h['n']} ({h.get('n_test', '—')}/{h.get('n_valid', '—')}) | {f(h['mean'])}{unit} [{f(ci[0])}, {f(ci[1])}] | "
            f"{f(h.get('mean_test'))} / {f(h.get('mean_valid'))} | {fmt_p(h.get('p'))} | {fmt_p(h.get('p_holm'))} | **{h['verdict']}** |")


HYP_HEADER = ("| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |\n"
              "|---|---|---|---|---|---|---|")


def log_eps(e, censor):
    return float(np.log(e if e is not None else censor))
