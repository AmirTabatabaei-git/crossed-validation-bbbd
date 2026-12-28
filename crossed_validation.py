"""Validation tools for predictions in which learners are crossed with stimuli.

Small, dependency-light implementations (NumPy, SciPy) of the pipeline described in the
article "Validating predictions when learners are crossed with stimuli":

    splits(...)                 random-row, learner-only, stimulus-only and joint hold-out folds
    within_stimulus_r(...)      within-cell Pearson r, Fisher-averaged (weights n - 3)
    bootstrap_interval(...)     learner-only, stimulus-only or two-way (pigeonhole) bootstrap
    per_stimulus_z(...)         per-stimulus Fisher z and sampling variances
    random_effects(...)         REML random-effects mean, HKSJ interval, Q-profile interval for
                                tau, and a prediction interval for a new stimulus
    sign_flip_test(...)         exact one-sided sign-flip test with stimuli as the unit
    precision(...)              expected 95 % CI half-width for planned numbers of learners and
                                stimuli; learners_required(...) and min_stimuli(...)

A "cell" is a group of rows whose outcomes are compared with each other: usually one stimulus
(in one cohort).  All functions take plain arrays with one entry per learner x stimulus row.
The bootstrap reweights fixed out-of-fold predictions; it does not refit models, so it ignores
model-fitting variability (see the article for its simulated coverage).

TUTORIAL.md walks through an example.
"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq, minimize_scalar

__all__ = ["splits", "within_stimulus_r", "bootstrap_interval", "per_stimulus_z", "random_effects",
           "sign_flip_test", "precision", "learners_required", "min_stimuli"]


def splits(learners, stimuli, scheme="joint", n_learner_folds=5, n_stimulus_folds=None, n_row_folds=10, seed=0):
    """Return a list of (train_index, test_index) for one cross-validation repeat.

    scheme: 'random'   random rows (learners and stimuli shared; leaky contrast only)
            'learner'  learner-grouped folds (stimuli shared): new learners on seen stimuli
            'stimulus' stimulus-grouped folds (learners shared): seen learners on new stimuli
            'joint'    every stimulus fold x learner fold is a test block, trained on rows that
                       share neither its learners nor its stimuli: new learners on new stimuli
    n_stimulus_folds: None = leave one stimulus out."""
    learners, stimuli = np.asarray(learners), np.asarray(stimuli)
    rng = np.random.default_rng(seed)
    ul, us = np.unique(learners), np.unique(stimuli)
    fl = dict(zip(rng.permutation(ul), np.arange(len(ul)) % n_learner_folds))
    ks = len(us) if n_stimulus_folds is None else n_stimulus_folds
    fs = dict(zip(rng.permutation(us), np.arange(len(us)) % ks))
    L = np.array([fl[v] for v in learners])
    S = np.array([fs[v] for v in stimuli])
    idx = np.arange(len(learners))
    if scheme == "random":
        f = rng.permutation(len(idx)) % n_row_folds
        return [(idx[f != k], idx[f == k]) for k in range(n_row_folds)]
    if scheme == "learner":
        return [(idx[L != k], idx[L == k]) for k in range(n_learner_folds)]
    if scheme == "stimulus":
        return [(idx[S != j], idx[S == j]) for j in range(ks)]
    if scheme == "joint":
        out = []
        for j in range(ks):
            for k in range(n_learner_folds):
                te = idx[(S == j) & (L == k)]
                if len(te):
                    out.append((idx[(S != j) & (L != k)], te))
        return out
    raise ValueError(scheme)


def _weighted_r(w, x, y):
    sw = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):     # cells with zero bootstrap weight give NaN
        mx, my = (w @ x) / sw, (w @ y) / sw
        cov = w @ (x * y) / sw - mx * my
        vx, vy = w @ (x * x) / sw - mx ** 2, w @ (y * y) / sw - my ** 2
        return cov / np.sqrt(vx * vy), sw


def within_stimulus_r(pred, y, cells, weights=None):
    """Within-cell Pearson r between predictions and outcomes, averaged over cells with
    Fisher's z (weights n_c - 3).  Invariant to any location and scale shared by the rows of
    a cell, so no outcome normalization is needed.  weights: optional (B, n) row weights
    (bootstrap multiplicities); returns an array of B estimates in that case."""
    pred, y, cells = np.asarray(pred, float), np.asarray(y, float), np.asarray(cells)
    W = np.ones((1, len(y))) if weights is None else np.atleast_2d(weights).astype(float)
    num, den = np.zeros(W.shape[0]), np.zeros(W.shape[0])
    for c in np.unique(cells):
        m = (cells == c) & ~np.isnan(pred) & ~np.isnan(y)
        if m.sum() < 4:
            continue
        r, sw = _weighted_r(W[:, m], pred[m], y[m])
        z = np.arctanh(np.clip(r, -0.999, 0.999))
        wt = np.clip(sw - 3, 0, None)
        ok = np.isfinite(z) & (wt > 0)
        num += np.where(ok, z * wt, 0)
        den += np.where(ok, wt, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = np.tanh(num / den)
    return float(est[0]) if weights is None else est


def bootstrap_interval(pred, y, learners, stimuli, cells, kind="two_way", n_boot=1000, seed=0, level=0.95):
    """Percentile interval for within_stimulus_r by resampling learners ('learner'),
    stimuli ('stimulus') or both independently ('two_way'; row weight = product of the
    multiplicities).  Returns dict(r, lo, hi, z_se, boot)."""
    learners, stimuli = np.asarray(learners), np.asarray(stimuli)
    rng = np.random.default_rng(seed)
    ul, li = np.unique(learners, return_inverse=True)
    us, si = np.unique(stimuli, return_inverse=True)
    W = np.ones((n_boot, len(learners)))
    if kind in ("learner", "two_way"):
        W *= np.stack([np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)) for _ in range(n_boot)])[:, li]
    if kind in ("stimulus", "two_way"):
        W *= np.stack([np.bincount(rng.integers(0, len(us), len(us)), minlength=len(us)) for _ in range(n_boot)])[:, si]
    b = within_stimulus_r(pred, y, cells, weights=W)
    a = (1 - level) / 2
    return {"r": within_stimulus_r(pred, y, cells), "lo": float(np.nanpercentile(b, 100 * a)),
            "hi": float(np.nanpercentile(b, 100 * (1 - a))),
            "z_se": float(np.nanstd(np.arctanh(np.clip(b, -0.999, 0.999)))), "boot": b}


def per_stimulus_z(pred, y, stimuli, cells):
    """Per-stimulus Fisher z of the within-cell r (cells of a stimulus pooled with weights
    n - 3) and its sampling variance 1/(n - 3).  Returns (stimulus ids, z, v)."""
    stimuli = np.asarray(stimuli)
    ids, z, v = [], [], []
    for s in np.unique(stimuli):
        m = stimuli == s
        r = within_stimulus_r(np.asarray(pred)[m], np.asarray(y)[m], np.asarray(cells)[m])
        n = m.sum()
        if np.isfinite(r) and n > 3:
            ids.append(s)
            z.append(np.arctanh(np.clip(r, -0.999, 0.999)))
            v.append(1.0 / (n - 3))
    return np.array(ids), np.array(z), np.array(v)


def random_effects(z, v, level=0.95):
    """REML random-effects meta-analysis of per-stimulus Fisher z values z with sampling
    variances v.  Returns the mean with a Hartung-Knapp-Sidik-Jonkman interval, tau with a
    Q-profile interval, and a prediction interval for the effect in a new stimulus, all on
    the r scale (tau on the z scale)."""
    z, v = np.asarray(z, float), np.asarray(v, float)
    k = len(z)

    def nll(t):
        w = 1 / (v + t)
        mu = np.sum(w * z) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t)) + np.log(np.sum(w)) + np.sum(w * (z - mu) ** 2))
    t2 = float(minimize_scalar(nll, bounds=(0, 4), method="bounded").x) if k > 2 else 0.0
    t2 = 0.0 if nll(0.0) <= nll(t2) else t2
    w = 1 / (v + t2)
    mu = np.sum(w * z) / np.sum(w)
    se = np.sqrt(max(np.sum(w * (z - mu) ** 2) / (k - 1), 1e-12) / np.sum(w))
    a = 1 - (1 - level) / 2
    tc, tp = stats.t.ppf(a, k - 1), stats.t.ppf(a, max(k - 2, 1))
    pi = tp * np.sqrt(t2 + se ** 2)

    def q(t):
        w_ = 1 / (v + t)
        m_ = np.sum(w_ * z) / np.sum(w_)
        return float(np.sum(w_ * (z - m_) ** 2))

    def root(target):
        if q(0.0) <= target:
            return 0.0
        hi = 1.0
        while q(hi) > target and hi < 1e3:
            hi *= 4
        return float(brentq(lambda t: q(t) - target, 0.0, hi))
    return {"k": k, "r_mean": float(np.tanh(mu)), "r_mean_lo": float(np.tanh(mu - tc * se)),
            "r_mean_hi": float(np.tanh(mu + tc * se)), "tau": float(np.sqrt(t2)),
            "tau_lo": float(np.sqrt(root(stats.chi2.ppf(a, k - 1)))),
            "tau_hi": float(np.sqrt(root(stats.chi2.ppf(1 - a, k - 1)))),
            "pi_lo": float(np.tanh(mu - pi)), "pi_hi": float(np.tanh(mu + pi))}


def sign_flip_test(z):
    """Exact one-sided sign-flip test of mean(z) > 0 over all 2^k sign patterns (k <= ~20)."""
    z = np.asarray(z, float)
    k = len(z)
    signs = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)
    return float(np.mean((signs * z).mean(1) >= z.mean() - 1e-12))


def precision(r, z_se_learner, z_se_stimulus, n_learners0, n_stimuli0, n_learners, n_stimuli):
    """Expected 95 % CI half-width of r for a study with n_learners x n_stimuli, from the
    learner-only and stimulus-only bootstrap SEs (Fisher z) of a pilot with n_learners0 x
    n_stimuli0: V = V_L n_L0/n_L + V_S n_S0/n_S (additive components; no interaction)."""
    se = np.sqrt(z_se_learner ** 2 * n_learners0 / np.asarray(n_learners, float)
                 + z_se_stimulus ** 2 * n_stimuli0 / np.asarray(n_stimuli, float))
    z0 = np.arctanh(r)
    return (np.tanh(z0 + 1.96 * se) - np.tanh(z0 - 1.96 * se)) / 2


def _target_se(r, halfwidth):
    z0 = np.arctanh(r)
    return brentq(lambda s: (np.tanh(z0 + 1.96 * s) - np.tanh(z0 - 1.96 * s)) / 2 - halfwidth, 1e-6, 3)


def learners_required(r, z_se_learner, z_se_stimulus, n_learners0, n_stimuli0, n_stimuli, halfwidth):
    """Learners needed for a target 95 % CI half-width with n_stimuli; inf if unattainable."""
    rest = _target_se(r, halfwidth) ** 2 - z_se_stimulus ** 2 * n_stimuli0 / n_stimuli
    return float(np.ceil(z_se_learner ** 2 * n_learners0 / rest)) if rest > 0 else np.inf


def min_stimuli(r, z_se_stimulus, n_stimuli0, halfwidth):
    """Smallest number of stimuli with which the target half-width is attainable at all."""
    return float(np.ceil(z_se_stimulus ** 2 * n_stimuli0 / _target_se(r, halfwidth) ** 2))
