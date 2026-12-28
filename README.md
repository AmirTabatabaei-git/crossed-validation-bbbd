# Validating predictions when learners are crossed with stimuli

Code and derived data for the article

> Tabatabaei Hosseini, S. A., & Moradi, D. *Validating predictions when learners are crossed with stimuli: A worked example with physiological synchrony during educational videos.* Manuscript submitted to *Behavior Research Methods*.

When every participant experiences several stimuli, participants and stimuli are crossed, and a model can look accurate only because it recognizes learners or stimuli it saw in training. The article proposes a validation pipeline for such designs and applies it to the Brain, Body, and Behavior Dataset (BBBD), predicting quiz performance from eye tracking, EEG, and heart rate recorded during short educational videos.

This repository contains:

- the analysis script that reproduces every number, table, and figure in the article and its supplement;
- `crossed_validation.py`, a small module (NumPy and SciPy only) that implements the pipeline for any model, with a tutorial;
- the derived data: result tables, the values plotted in each figure, out-of-fold predictions, saliency traces, and the sealed Experiment 2 predictions with their registered hash.

## Contents

| Path | What it is |
|---|---|
| `early_prediction_analysis.py` | Full analysis: outcome audit, feature extraction, cross-validation, inference, exploratory analyses, leakage simulation, figures, and tables |
| `crossed_validation.py` | Reusable validation module: hold-out schemes, within-stimulus *r*, two-way bootstrap, random-effects meta-analysis, sign-flip test, precision planning |
| `tutorial_example.py`, `TUTORIAL.md` | Worked example of the module on simulated data (runs in seconds) |
| `evaluate_sealed_exp2.py` | Protocol for the sealed Experiment 2 predictions (hash check, label gate, tests) |
| `saliency_reference.py` | DeepGaze IIE saliency model as a synthetic reference viewer (exploratory analysis) |
| `data_bbbd_v1.2/` | The 64 metadata and questionnaire files that changed in BBBD version 1.2 (see "Data") |
| `outputs/figures/` | All figures (PDF, SVG, PNG, 600-dpi TIFF) and, for each figure, the plotted values (`*_source_data.csv`) |
| `outputs/tables/` | All result tables as CSV (`original_split/` holds the results of the original 70/30 split) |
| `outputs/key_results.md`, `outputs/results_values.json`, `outputs/summary.json` | Summary of the results, the values reported in the text, and the run configuration with software versions |
| `outputs/sealed_predictions_exp2_eye_model.csv` | Label-blind Experiment 2 predictions; `.sha256` holds the registered hash |
| `outputs/cache_models/` | Out-of-fold predictions and other model-level results |
| `outputs/cache_saliency/` | Saliency-model gaze traces for the 11 videos and the video metadata |

Figures 1–6 of the article are `outputs/figures/fig1_…` to `fig6_…`. Supplementary Figures S1–S5 are `outputs/figures/figS1_…` to `figS5_…`.

## Data

The recordings are not included here. They are part of BBBD, which is openly available under CC BY 4.0:

- Madsen, J., Kuppa, N., & Parra, L. C. (2026). *The Brain, Body, and Behavior Dataset (BBBD)* (Version 1.2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24024314
- Madsen, J., Kuppa, N., & Parra, L. C. (2026). The Brain, Body, and Behavior Dataset (BBBD): Multimodal recordings during educational videos. *Scientific Data, 13*, Article 920. https://doi.org/10.1038/s41597-026-07215-1

The analysis was run on the version 1.1 file tree. Version 1.2 changed only metadata and questionnaire files: the recordings and derivatives are byte-identical. The 64 changed files are in `data_bbbd_v1.2/` and are read in place of their version 1.1 counterparts. If you download version 1.2 instead, the analysis runs unchanged. Two checks, however, need the version 1.1 questionnaire files and will then read the version 1.2 ones instead: the audit of the Experiment 2 labels as first released, and the recomputation of the sealed predictions.

The script looks for a folder named `Dataset` (containing `Experiment 1` … `Experiment 5`) in the parent directories of the script. Otherwise, set the `BBBD_DATA` environment variable to that folder.

The stimulus videos are not part of the dataset and are not redistributed here. `saliency_reference.py` lists the YouTube versions and can download them (needed only to recompute the saliency traces, which are included).

## Installation

The analysis was run with Python 3.9.13 on Windows. Other platforms should work.

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used. PyTorch was the CPU build; if pip picks a GPU build, install it with `pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`.

## Reproducing the results

```
python early_prediction_analysis.py
```

The first run extracts features from the BBBD recordings and takes about 1.5–2 h on 20 CPU cores. The extracted features are cached in `outputs/cache/` (about 600 MB, not included in this repository), and later runs take 5–15 min. `FORCE=1` recomputes every cache, and `QUICK=1` runs a fast smoke test that writes to `outputs_quick/`. The random seed is fixed (20261023).

Every output in `outputs/` is regenerated. We checked that this code, run with the feature cache, reproduces every table, the figure source data, the figures, and the reported values in `outputs/` exactly.

### Saliency traces (optional)

The saliency traces in `outputs/cache_saliency/` are used as they are. To recompute them, install the packages in `requirements-saliency.txt` and DeepGaze (`pip install git+https://github.com/matthias-k/DeepGaze`). Place the MIT1003 centre-bias file `centerbias_mit1003.npy` from the DeepGaze repository in `outputs/cache_saliency/`. YouTube downloads need `yt-dlp` on Python 3.10 or later and Node.js.

```
YTDLP_PYTHON=<path to python 3.10+> python saliency_reference.py download
python saliency_reference.py saliency    # 2 frames/s, whole videos (about 2 h on CPU)
python saliency_reference.py early       # 10 frames/s, first 15 s (about 40 min)
```

Videos are saved to `stimuli_youtube/` (or the folder in `BBBD_STIMULI`).

## Sealed Experiment 2 predictions

The eye-tracking model was applied to Experiment 2 before valid labels for that cohort existed. The predictions are in `outputs/sealed_predictions_exp2_eye_model.csv`, and their SHA-256 hash is in the `.sha256` file next to it. `evaluate_sealed_exp2.py` evaluates them with the protocol fixed in advance (Supplement S6), and refuses to run if the file does not match the hash:

```
python evaluate_sealed_exp2.py "<BBBD folder>/Experiment 2/phenotype/stimuli_questionnaire_scores.tsv"
```

## Using the validation module

```python
import crossed_validation as cv
folds = cv.splits(learner, stimulus, scheme="joint")
r = cv.within_stimulus_r(pred, y, cells)
ci = cv.bootstrap_interval(pred, y, learner, stimulus, cells, kind="two_way")
```

See `TUTORIAL.md` and `tutorial_example.py`.

## Licence

- Code (`*.py`): MIT licence (see `LICENSE`).
- Derived data and figures (`outputs/`): CC BY 4.0.
- `data_bbbd_v1.2/`: files from BBBD (Madsen, Kuppa, & Parra), CC BY 4.0. Please cite the dataset when you use them.

## Citation

If you use this code or the derived data, please cite the article (citation will be updated on publication) and this repository (see `CITATION.cff`).
