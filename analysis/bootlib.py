# One bootstrap for every interval and p-value in the article and its supplement.
#
# Every script imports these functions, so that the same quantity gets the same interval wherever it is printed:
#   * the random generator of each bootstrap is seeded from the data being resampled (SHA-256 of the per-text
#     differences, rounded to 1e-9 and with the sign removed), not from a script-wide generator; the same per-text
#     differences therefore give the same 20,000 resamples in every script and in every order of calls, and a difference
#     and its negative (loss versus "stripped minus intact") give mirrored intervals;
#   * B = 20,000 resamples everywhere (texts; seeds and texts jointly; the median share over combinations);
#   * resampled means are rounded to 1e-10, which removes floating-point residue (for example -1e-17 for a mean that is
#     exactly zero), so that ties at zero are recognised as ties;
#   * the 95% interval runs from the 500th smallest to the 500th largest of the 20,000 resampled means (order statistics,
#     no interpolation);
#   * the two-sided p-value is 2 * min(share of resampled means <= 0, share >= 0), so ties at zero count in both tails,
#     with a floor of 1/20,000 and a ceiling of 1 (ties at zero counted in both tails could otherwise give a value above 1).
# With these two rules an interval excludes zero exactly when p < 0.05, so the interval and the p-value can never
# disagree about a borderline case.
import hashlib
import numpy as np

B = 20000
K = int(round(0.025 * B))          # 500


def _rng(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.abs(np.round(np.asarray(a, dtype=float), 9)) + 0.0
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))


def _summ(bs):
    bs = np.sort(np.round(bs, 10) + 0.0)
    lo, hi = bs[K - 1], bs[len(bs) - K]
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / len(bs))
    return lo, hi, min(p, 1.0)


def resample_means(d, b=B):
    """Resampled means of a per-text vector d (texts drawn with replacement)."""
    d = np.asarray(d, dtype=float); n = len(d); r = _rng(d)
    return np.concatenate([d[r.integers(0, n, (2000, n))].mean(1) for _ in range(b // 2000)])


def paired(d, b=B):
    """Paired bootstrap over texts of a per-text difference d (correctness already averaged over seeds).
    Returns (mean, lo, hi, p), all in percentage points except p."""
    d = np.asarray(d, dtype=float)
    lo, hi, p = _summ(resample_means(d, b))
    return d.mean() * 100, lo * 100, hi * 100, p


def _joint_means(D, b=B):
    D = np.asarray(D, dtype=float); S, n = D.shape; r = _rng(D); out = np.empty(b)
    for i in range(0, b, 250):
        k = min(250, b - i); si = r.integers(0, S, (k, S)); ti = r.integers(0, n, (k, n))
        out[i:i + k] = D[si[:, :, None], ti[:, None, :]].mean((1, 2))
    return out


def joint(D, b=B):
    """Seeds and texts resampled jointly; D is seed x text. Returns (lo, hi) in points."""
    lo, hi, _ = _summ(_joint_means(D, b))
    return lo * 100, hi * 100


def joint_p(D, b=B):
    """As joint(), from the same resamples, with the two-sided p-value: (lo, hi, p)."""
    lo, hi, p = _summ(_joint_means(D, b))
    return lo * 100, hi * 100, p


def interval(bs):
    """Order-statistic interval of an arbitrary vector of B resampled statistics (same rule as above)."""
    lo, hi, p = _summ(np.asarray(bs, dtype=float))
    return lo, hi


def rng_for(*arrays):
    """Generator seeded from data, for resampling schemes that are not a plain mean (e.g. medians over combinations)."""
    return _rng(*arrays)


def holm(p, alpha=0.05):
    p = np.asarray(p, dtype=float); o = np.argsort(p, kind="stable"); m = len(p); rej = np.zeros(m, bool); adj = np.empty(m); run = 0.0; ok = True
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run; ok = ok and p[i] <= alpha / (m - k); rej[i] = ok
    return rej, adj
