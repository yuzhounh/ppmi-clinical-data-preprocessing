# A reusable workflow for preprocessing PPMI clinical data and its impact on prediction and longitudinal analysis

Compare direct extraction and source-checked preprocessing for two predictions and two longitudinal estimates in the Parkinson's Precision Medicine Initiative (PPMI).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Paper and citation

Jing Wang, Pengwei Wang, Yanfang Chen, and Kunpeng Xia. *A reusable workflow for preprocessing PPMI clinical data and its impact on prediction and longitudinal analysis*.

Use [CITATION.cff](CITATION.cff) for the software citation.

## Overview

The workflow first evaluates each procedure on its eligible sample, then compares the same people.
For motor and cognitive prediction it also matches outcomes and validation folds. The treatment analysis compares scheduled and recorded months of first annual documentation. The autonomic analysis matches repeated visits to separate changes in scoring from changes in elapsed time.

| Task | Main estimate |
| --- | --- |
| Two-year motor function | Mean absolute error for MDS-UPDRS II |
| Two-year cognitive status | Brier score for investigator-rated impairment |
| Treatment documentation | Cumulative probability at 24 and 27 months |
| Autonomic symptoms | Within-person change in a 21-item nonsexual score per year |

The first documented positive treatment record may occur after treatment began.
For prediction, paired intervals condition on the saved held-out predictions.

## Data access and setup

Apply through the [PPMI data access portal](https://www.ppmi-info.org/access-data-specimens/download-data) (RRID:SCR_006431).
Use the 10 August 2026 curated release and the dated forms in [the input guide](data/README.md).
The clinical visit cutoff is July 2026. Set `PPMI_DATA_DIR` to an authorised input directory or use `data/raw/`.
Keep all participant-level intermediates in an approved environment. Only code and documentation are distributed here.

## Environment and usage

The analysis used Python 3.14.6. In a clean environment, install the recorded dependencies and run the synthetic tests without clinical data.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

With authorised data, run the following commands in order from the repository root. Keep Python assertions enabled.

```sh
python sources.py
python prepare.py
python predict.py
python longitudinal.py
python verify.py
python tables.py
python figures.py
```

Intermediate panels and held-out predictions go to `data/derived/workflow/`.
The analysis writes aggregate JSON files to `results/workflow/`. Check for `"status": "passed"` in `verification.json` before using the tables and figures.
The last two commands create LaTeX table bodies and three statistical plots under that results directory.
Running the pipeline again replaces these outputs. Font substitution may change plot layout if Arial is unavailable.

## Repository structure

| File | Purpose |
| --- | --- |
| [sources.py](sources.py) | Restrict the curated panel to eligible cohorts, visits and dates |
| [prepare.py](prepare.py) | Match forms, score items and construct task-specific records |
| [predict.py](predict.py) | Fit repeated five-fold ridge and logistic models and compare predictions |
| [longitudinal.py](longitudinal.py) | Estimate treatment documentation probabilities and symptom slopes |
| [verify.py](verify.py) | Check source linkage, paired partitions and alternative numerical solutions |
| [tables.py](tables.py) | Format the aggregate estimates and sample counts |
| [figures.py](figures.py) | Plot source checks, prediction changes and treatment timing |
| [tests](tests/) | Exercise rules using synthetic examples |

## License and contact

The [MIT License](LICENSE) applies to the software. PPMI data remain subject to the applicable data use agreement.
Correspondence: [Jing Wang](mailto:wangjing@xynu.edu.cn).
