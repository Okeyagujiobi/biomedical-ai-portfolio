# Research Notebooks

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

These six notebooks separate historical MSc research from an independently implemented reliability-focused research extension. Default public runs require no restricted medical data.

| Notebook | Default public execution | Optional / private execution |
|---|---|---|
| [01 — MIAS classification](01_mias_classification.ipynb) | Invented annotations, grouping and PGM fixture | Authorised MIAS images, classical model evaluation and optional CNN |
| [02 — INbreast classification](02_inbreast_classification.ipynb) | Invented annotations, image-conditioning and grouped evaluation checks | Authorised DICOM data and optional CNN |
| [03 — VGG16 feature extraction](03_vgg16_feature_extraction.ipynb) | Artificial images, simulated activation shapes and feature archive checks | Authorised images, actual pretrained VGG16 inference |
| [04 — Stacked ensemble](04_stacked_ensemble.ipynb) | 480 synthetic observations; nested group-aware RF/SVM stacking | Authorised feature archive and optional XGBoost |
| [05 — Model evaluation](05_model_evaluation.ipynb) | Recomputed synthetic benchmark, metrics, group bootstrap and figures | Private held-out prediction archive |
| [06 — Probability calibration](06_probability_calibration.ipynb) | Separate modular synthetic benchmark, three-way group separation, sigmoid and isotonic calibration | Optional XGBoost stack |

## How to run

Clone the repository, install [pinned dependencies](../requirements.txt) in a Python 3.11 environment, then launch JupyterLab from the project directory:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest tests/ -v --tb=short
jupyter lab
```

Open any notebook and run all cells with the default switches. Run notebook 04 before notebook 05 only when using the optional local prediction archive; the default notebooks are standalone. No external datasets, saved predictions or pretrained weights are required for the default paths.

## Verification and interpretation

GitHub Actions workflow #8 successfully installed the pinned dependencies and passed the 20 tests and 3 subtests without reported test warnings. On 29 December 2026, a separate audit executed the default code cells of all six notebooks in isolated Python 3.12.16 processes using a non-interactive plotting backend; the 20 tests passed there too. The reported synthetic numerical results were reproduced to the displayed precision. This was not a Jupyter-kernel execution in the pinned CI environment.

The optional authorised-data, CNN, actual VGG16 and XGBoost paths have not been independently verified in this audit. MIAS image-only grouping is not equivalent to verified patient-level grouping. Neither the synthetic benchmarks nor the historical dataset-origin experiment establishes clinical breast cancer diagnostic performance.

[Project overview](../README.md) | [Methodology](../docs/METHODOLOGY.md) | [Results](../docs/RESULTS.md) | [Limitations](../docs/LIMITATIONS.md) | [Data availability](../docs/DATA_AVAILABILITY.md)
