# A reusable workflow for preprocessing PPMI clinical data and its impact on prediction and longitudinal analysis

Compare direct extraction from curated tables and source-checked preprocessing across two prediction tasks and two longitudinal analyses in the Parkinson's Precision Medicine Initiative (PPMI).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Paper and citation

Jing Wang, Pengwei Wang, Yanfang Chen, and Kunpeng Xia. *A reusable workflow for preprocessing PPMI clinical data and its impact on prediction and longitudinal analysis*.

Use [CITATION.cff](CITATION.cff) for the software citation.

## Overview

The workflow evaluates each procedure in its own eligible sample and then matches participants across workflows.
For two-year prediction, participants are split once at the patient level (70% development, 30% fixed test), with five-fold cross-validation inside development and refitting on the full training sample before test evaluation.
All transformations—type-specific imputation, unordered handedness encoding (14 columns from 13 clinical predictors, without missingness indicators) and standardisation—are fitted strictly within training data.
The treatment analysis compares scheduled visits, elapsed clinical visit months and verified form months in a common risk set.
The autonomic analysis matches repeated prodromal visits to separate scoring rules from elapsed time.

| Task | Main estimate |
| --- | --- |
| Two-year motor function | Mean absolute error for MDS-UPDRS II on the fixed test set |
| Two-year cognitive status | Brier score for investigator-rated impairment on the fixed test set |
| Treatment documentation | Cumulative probability at 24 and 27 months |
| Autonomic symptoms | Within-person annual slope of a 21-item nonsexual score |

## Data access and setup

Apply through the [PPMI data access portal](https://www.ppmi-info.org/access-data-specimens/download-data) (RRID:SCR_006431).
Use the 10 August 2026 curated release and the dated source forms listed in [the input guide](data/README.md).
The clinical visit cutoff is July 2026. Set `PPMI_DATA_DIR` to an authorised input directory or place the files under `data/raw/`.
Keep all participant-level intermediates inside an approved workspace. Only code, synthetic tests and documentation are distributed here.

## Environment and usage

The analysis used Python 3.14.6. In a clean environment, install the recorded dependencies and run the synthetic test suite without clinical data:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

With authorised PPMI data, run the scripts in order from the repository root with assertions enabled:

```sh
python sources.py
python prepare.py
python predict.py
python longitudinal.py
python verify.py
python tables.py
python figures.py
```

Intermediate panels and predictions are written to `data/derived/workflow/`.
Aggregate JSON outputs are written to `results/workflow/`. Confirm `"status": "passed"` in `verification.json` before generating the LaTeX table bodies and vector figures under `results/workflow/tables/` and `results/workflow/figures/`.

## Repository structure

| File | Purpose |
| --- | --- |
| [sources.py](sources.py) | Restrict the curated panel to eligible cohorts, annual visits and cutoff dates |
| [prepare.py](prepare.py) | Check prediction origins, link forms, verify scores and build task tables |
| [predict.py](predict.py) | Run the 70/30 holdout split, inner five-fold validation and fixed-test evaluation |
| [longitudinal.py](longitudinal.py) | Estimate cumulative treatment documentation probabilities and autonomic slopes |
| [verify.py](verify.py) | Independently verify splits, alternative numerical solutions, KM curves and slopes |
| [tables.py](tables.py) | Export LaTeX table bodies from the verified aggregate summaries |
| [figures.py](figures.py) | Generate vector figures for source checks, prediction shifts and treatment timing |
| [tests](tests/) | Synthetic unit tests and an end-to-end synthetic pipeline check |

## License and contact

The [MIT License](LICENSE) applies to the software. PPMI data remain governed by the applicable PPMI Data Use Agreement.
Correspondence: [Jing Wang](mailto:wangjing@xynu.edu.cn).
