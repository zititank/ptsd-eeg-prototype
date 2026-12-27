<p align="center">
  <img src="media/banner.png" alt="ptsd-eeg-prototype: an honest negative result in resting-EEG PTSD detection" width="100%">
</p>

<h1 align="center">ptsd-eeg-prototype</h1>

<p align="center">
  <b>A resting-EEG model scored AUC 0.816, but the score came from a recording-batch artefact.</b>
</p>

<p align="center">
  <a href="https://github.com/zititank/ptsd-eeg-prototype/actions/workflows/ci.yml"><img src="https://github.com/zititank/ptsd-eeg-prototype/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/result-honest%20negative-orange.svg" alt="Negative result">
  <img src="https://img.shields.io/badge/validation-nested%20LOSO-brightgreen.svg" alt="Nested LOSO">
  <img src="https://img.shields.io/badge/pre--registered-SHA--256-brightgreen.svg" alt="Pre-registered">
  <a href="DISCLAIMER.md"><img src="https://img.shields.io/badge/not%20a-medical%20device-red.svg" alt="Not a medical device"></a>
</p>

> **Research prototype. Not a medical device. Not for diagnosis, screening or clinical decisions.**

A pipeline for scoring one-minute, eyes-closed recordings from a six-channel consumer EEG headset.

The result was driven by a control batch whose 46 recordings had no alpha peak. Against the 20 controls with valid
recordings, AUC was 0.435 [0.256, 0.604]; EDF header fields alone gave AUC 0.97. This is a recording-quality
problem, not evidence of a PTSD biomarker. See [the project story](docs/story.md) for the audit and [the plain-language
summary](docs/eli5.md).

## Method at a glance

| Step | What happens | Code |
|---|---|---|
| Input | the single eyes-closed rest file of a subject (O1, T3, Fp1, Fp2, T4, O2 at about 125 Hz) | [`io.py`](src/ptsd_eeg/io.py) |
| Minimum-data gate | shorter than 30 s, truncated or unreadable → fixed fallback score 24/90 = 0.267 | [`qc.py`](src/ptsd_eeg/qc.py) |
| Features (Set A) | Welch spectrum of O1/O2 → individual alpha frequency and three relative band powers | [`features.py`](src/ptsd_eeg/features.py) |
| Transforms | centred log-ratio / logit, then in-fold median imputation, winsorising (1st/99th percentile), robust scaling | [`transforms.py`](src/ptsd_eeg/transforms.py) |
| Classifier | shrinkage LDA, 100 stratum-balanced bootstrap bags, output clipped to [0.02, 0.98] | [`model.py`](src/ptsd_eeg/model.py) |
| Ensemble | the deployed score is the mean of the 90 nested-LOSO fold members | [`weights/`](weights/) |

![From a rest EDF file to a score](figures/pipeline_overview.png)

*From a rest EDF to a score: minimum-data gate (fallback 24/90), cleaning and epoching, Welch PSD, the four Set A
features, C1 transforms, the 90 × 100 bagged shrinkage-LDA ensemble, decision at 0.5.*

Full description: [docs/science.md](docs/science.md) and [docs/pipeline.md](docs/pipeline.md).

## Validation

Nested leave-one-subject-out validation held out one person per fold; all learned steps were fitted within each
training fold. The selection rule was hashed before candidate scoring. A label-permutation check scored AUC 0.349,
within the null range [0.142, 0.580]. Details: [docs/model_selection.md](docs/model_selection.md).

## Results

Out-of-fold scores on 90 training subjects; somatoform and 65+ groups scored by the ensemble; 95% bootstrap CIs
(2000 resamples, stratified by batch).

| Metric | v3 (previous model) | C2G (shipped, v4.1) |
|---|---|---|
| AUC, PTSD vs all training controls | 0.749 [0.629, 0.843] | 0.816 [0.750, 0.875] |
| AUC, PTSD vs valid controls | 0.410 [0.235, 0.577] | **0.435 [0.256, 0.604]** |
| AUC, PTSD vs control batch B | 0.896 [0.768, 1.000] | 0.982 [0.937, 1.000] |
| Sensitivity at 0.5 | 9/24 | 5/24 |
| False-positive rate, somatoform + 65+ | 21/97 | 13/97 [0.072, 0.206] |
| Proxy points (pre-registered score) | 30.59 | 36.30 (Δ +5.70 [+1.78, +10.91]) |
| Decision flip rate under refitting | 0.106 | 0.089 |

C2G was selected because it flagged fewer somatoform and 65+ participants; sensitivity fell from 9/24 to 5/24.

## Figures

Figures are rebuilt with `make figures`. They use aggregate results, public data, or synthetic signals; no data
from the confidential cohort are shown. See [figure captions](figures/CAPTIONS.md).

![ROC curves: the AUC is high against all controls and batch B, but near chance against valid controls](figures/roc_ci.png)

![AUC and positive rate across control batches](figures/per_batch_auc_fpr.png)

![Synthetic illustration of the recording-quality checks](figures/brain_vs_nonbrain.png)

## Quickstart

Requires Python 3.12 (3.11+ works; the pinned versions were built with 3.12.13). No project data are needed for
anything in this block.

```bash
git clone https://github.com/zititank/ptsd-eeg-prototype.git
cd ptsd-eeg-prototype
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock && pip install -e .

make demo          # writes 13 synthetic subjects to .demo/edf/ and scores them -> .demo/predictions.csv
make test          # synthetic test suite (the same one CI runs)
make privacy       # privacy scan, 0 hits required (private lists are used when present)
make figures       # rebuilds every figure from the aggregate CSVs in results/
make animations    # rebuilds the animations in media/ (needs ffmpeg)
make numbers       # tools/check_numbers.py: every key number in the docs vs results/
make links         # tools/check_links.py: relative links, anchors and images in the docs

# the `ptsd-eeg` command exists after `pip install -e .`
ptsd-eeg verify-weights                             # checksums of weights/ and the model metadata
ptsd-eeg predict .demo/edf my_predictions.csv       # any folder of subject folders

# without installing the package: the same CLI as a module (run from the repository root)
PYTHONPATH=src python -m ptsd_eeg.cli verify-weights
PYTHONPATH=src python -m ptsd_eeg.cli predict .demo/edf my_predictions.csv
```

The Makefile uses `python` (override with `PYTHON`). It runs from `src/`; `pip install -e .` is needed only for the
`ptsd-eeg` command.

`ptsd-eeg predict [--weights DIR] INPUT_DIR OUTPUT_CSV` scores each subject folder. The demo includes normal
synthetic recordings and edge cases. Generate another set with
`python examples/make_synthetic_edf.py demo my_synthetic/`.

The original data are confidential and not available ([DATA_ACCESS.md](DATA_ACCESS.md)). The data-gated targets
exist for the author and for any reviewer granted access under the data agreement; `LAYOUT` points to a private
JSON file with the dataset's folder names (see [`src/ptsd_eeg/layout.py`](src/ptsd_eeg/layout.py)):

```bash
make test-full DATA=/path/to/data LAYOUT=/path/to/layout.json   # adds the data-gated tests
make reproduce DATA=/path/to/data LAYOUT=/path/to/layout.json   # retrains nested LOSO, compares with results/metrics.csv
```

The three reproducibility levels (demo, figures, full retrain) are described in
[docs/reproducibility.md](docs/reproducibility.md).

## Repository contents

| Path | Contents |
|---|---|
| [`src/ptsd_eeg/`](src/ptsd_eeg/) | Pipeline and command-line tool |
| [`weights/`](weights/) | Model weights, metadata and checksums |
| [`results/`](results/) | Aggregate metrics and provenance |
| [`examples/`](examples/), [`tests/`](tests/) | Synthetic data, demo and tests |
| [`figures/`](figures/), [`media/`](media/) | Figures and animations |
| [`docs/`](docs/) | Story, methods, results and reproducibility |
| [MODEL_CARD.md](MODEL_CARD.md), [ETHICS.md](ETHICS.md), [DATA_ACCESS.md](DATA_ACCESS.md) | Intended use, ethics and data access |

For code review, see [docs/REVIEW_GUIDE.md](docs/REVIEW_GUIDE.md).

## Limitations (summary)

The small cohort, batch artefact and underpowered external check limit interpretation. See
[docs/limitations.md](docs/limitations.md) for details.

## Ethics and data

Only aggregate metrics and identifier-free weights are included. See [DATA_ACCESS.md](DATA_ACCESS.md) and
[ETHICS.md](ETHICS.md).

## How to cite

If you use this code, please cite the repository (a `CITATION.cff` is included):

```bibtex
@software{ptsd_eeg_prototype_2026,
  author  = {{Bogdan (zititank)} and {AdetyTy} and {Qwertyqwerty579}},
  title   = {ptsd-eeg-prototype: a nested-LOSO resting-EEG pipeline and an honest negative result},
  year    = {2026},
  version = {4.1.1},
  url     = {https://github.com/zititank/ptsd-eeg-prototype}
}
```

Please also cite the public dataset used in the external check (du Bois et al. 2022, CC BY 4.0) if you rerun it.
All references are in [docs/references.md](docs/references.md).

## Contributing

Issues and pull requests are welcome. Before submitting, run `make test`, `make privacy`, `make numbers` and
`make links`. Do not add raw EEG, subject-level data, subject codes or recording dates.

## Team

| Who | GitHub | Role |
|---|---|---|
| Bogdan (zititank) | [@zititank](https://github.com/zititank) | Main contributor and maintainer: pipeline, audits, pre-registration, presentation and oral defense |
| AdetyTy | [@AdetyTy](https://github.com/AdetyTy) | Technical lead and ML engineer: model implementation and data analysis |
| Qwertyqwerty579 | [@Qwertyqwerty579](https://github.com/Qwertyqwerty579) | Hackathon team lead: overall model design and leave-one-subject-out validation |

The project reached the oral defense stage of an international medical AI hackathon (name withheld under the data
agreement). The organisers and the people who recorded the data are not named, for the same reason. Development
was heavily AI-assisted: see [docs/ai_assistance.md](docs/ai_assistance.md). Credits and acknowledgements:
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

Code and weights: [MIT](LICENSE), © 2026 Bogdan (zititank). The license does not make the model fit for clinical use; see
[DISCLAIMER.md](DISCLAIMER.md) and [MODEL_CARD.md](MODEL_CARD.md).
