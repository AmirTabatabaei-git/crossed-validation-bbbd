"""Worked example for crossed_validation.py (see TUTORIAL.md). Runs in a few seconds."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import crossed_validation as cv

# 1. Simulated crossed data: 60 learners x 10 stimuli, one row per pair
rng = np.random.default_rng(1)
nL, nS = 60, 10
learner, stimulus = np.repeat(np.arange(nL), nS), np.tile(np.arange(nS), nL)
fingerprint = rng.normal(size=(nL, 3))           # stable learner features (no generalizable signal)
descriptor = rng.normal(size=(nS, 2))            # stimulus descriptors (no generalizable signal)
u, c = rng.normal(0, 1, nL), rng.normal(0, 1, nS)  # learner effects, stimulus-specific slopes
x1, x2 = rng.normal(size=len(learner)), rng.normal(size=len(learner))
X = np.column_stack([x1, x2, fingerprint[learner] + 0.3 * rng.normal(size=(len(learner), 3)), descriptor[stimulus]])
y = rng.normal(0, 1, nS)[stimulus] + 0.6 * x1 + u[learner] + c[stimulus] * x2 + rng.normal(size=len(learner))
cells = stimulus                                  # outcomes are compared within a stimulus


def zscore_within(v, groups, rows):
    """Standardize v within groups using the given (training) rows only."""
    out = np.full(len(v), np.nan)
    for g in np.unique(groups[rows]):
        m = (groups == g) & np.isin(np.arange(len(v)), rows)
        out[m] = (v[m] - v[m].mean()) / v[m].std()
    return out


def cross_validate(scheme):
    pred = np.full(len(y), np.nan)
    for tr, te in cv.splits(learner, stimulus, scheme=scheme, n_stimulus_folds=5, seed=0):
        target = zscore_within(y, cells, tr)       # training target: within-stimulus z, training rows only
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=5, random_state=0)
        pred[te] = model.fit(X[tr], target[tr]).predict(X[te])
    return pred


# 2. Compare the validation schemes
for scheme in ("random", "learner", "stimulus", "joint"):
    print(f"{scheme:9s} within-stimulus r = {cv.within_stimulus_r(cross_validate(scheme), y, cells):.2f}")

# 3. Intervals and stimulus-level inference for the joint hold-out
pred = cross_validate("joint")
for kind in ("learner", "stimulus", "two_way"):
    b = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind=kind, n_boot=1000, seed=0)
    print(f"{kind:9s} bootstrap: r = {b['r']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}], SE(z) = {b['z_se']:.3f}")
ids, z, v = cv.per_stimulus_z(pred, y, stimulus, cells)
re = cv.random_effects(z, v)
print(f"random-effects mean r = {re['r_mean']:.2f} [{re['r_mean_lo']:.2f}, {re['r_mean_hi']:.2f}]; "
      f"tau = {re['tau']:.2f} [{re['tau_lo']:.2f}, {re['tau_hi']:.2f}]; "
      f"95 % PI for a new stimulus [{re['pi_lo']:.2f}, {re['pi_hi']:.2f}]")
print(f"sign-flip p (stimuli as the unit) = {cv.sign_flip_test(z):.3f}")

# 4. Plan a validation study
bl = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind="learner", seed=1)
bs = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind="stimulus", seed=2)
r0 = max(bl["r"], 0.05)
for n_s in (10, 20, 40, 80):
    print(f"{n_s:3d} stimuli: half-width with 200 learners = "
          f"{cv.precision(r0, bl['z_se'], bs['z_se'], nL, nS, 200, n_s):.2f}; learners for +/-.10 = "
          f"{cv.learners_required(r0, bl['z_se'], bs['z_se'], nL, nS, n_s, 0.10)}")
print(f"minimum stimuli for +/-.10: {cv.min_stimuli(r0, bs['z_se'], nS, 0.10):.0f}")
