# Tutorial: validating predictions when learners are crossed with stimuli

`crossed_validation.py` is a small, importable module (NumPy and SciPy only) that implements the validation pipeline of the article. `tutorial_example.py` runs the whole workflow on simulated data in a few seconds:

```
python tutorial_example.py
```

The module works with any model. You supply one row per learner × stimulus pair: the outcome `y`, the learner id, the stimulus id, and the "cell" within which outcomes are compared (usually the stimulus, or stimulus × cohort).

## 1. Choose the hold-out that matches the claim

```python
import crossed_validation as cv
folds = cv.splits(learner, stimulus, scheme="joint", n_learner_folds=5, n_stimulus_folds=None, seed=0)
for train, test in folds:
    ...  # fit on train rows only (including any target standardization), predict test rows
```

| `scheme` | Shared between training and test | Supports a claim about |
|---|---|---|
| `"random"` | learners and stimuli | nothing (leaky contrast) |
| `"learner"` | stimuli | new learners on the sampled stimuli |
| `"stimulus"` | learners | the sampled learners on new stimuli |
| `"joint"` | neither | new learners on new stimuli |

In the example, a gradient-boosting model scores about *r* = .48 with random rows, .35 with learner-only and .28 with stimulus-only hold-out, but .19 with joint hold-out. The simulated true accuracy for new learners on new stimuli is about .2.

## 2. Measure accuracy within stimuli

```python
r = cv.within_stimulus_r(pred, y, cells)
```

This is the Fisher-averaged within-cell Pearson *r*. It is invariant to stimulus-specific location and scale, so outcomes never need to be normalized with evaluation-set statistics.

## 3. Resample learners and stimuli

```python
two_way = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind="two_way", n_boot=1000)
ids, z, v = cv.per_stimulus_z(pred, y, stimulus, cells)
re = cv.random_effects(z, v)       # mean [HKSJ CI], tau [Q-profile CI], prediction interval for a new stimulus
p = cv.sign_flip_test(z)           # stimuli as the sampling unit
```

The bootstrap reweights fixed out-of-fold predictions and does not refit the model. In the article's simulations, learner-only intervals covered the true accuracy far less often than nominal, and two-way intervals came much closer but were still somewhat liberal. With few stimuli, an estimate of τ = 0 is a boundary value; report its Q-profile interval.

## 4. Plan the next study

```python
bl = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind="learner")
bs = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind="stimulus")
cv.precision(r, bl["z_se"], bs["z_se"], n_learners0, n_stimuli0, n_learners=200, n_stimuli=40)
cv.learners_required(r, bl["z_se"], bs["z_se"], n_learners0, n_stimuli0, n_stimuli=40, halfwidth=0.10)
cv.min_stimuli(r, bs["z_se"], n_stimuli0, halfwidth=0.10)
```

These calls give the expected 95 % CI half-width for planned numbers of learners and stimuli, the number of learners needed for a target precision, and the smallest number of stimuli for which that precision is attainable at all.

## Relation to the analysis script

`early_prediction_analysis.py` reproduces every number in the article. It contains the same computations, extended with repeats, reference-viewer features and permutation tests. On identical inputs, `within_stimulus_r`, `random_effects` and `sign_flip_test` return exactly the script's values; the script's `wcell_r_batch`, `reml_meta` and `sign_flip_p` are the counterparts.
