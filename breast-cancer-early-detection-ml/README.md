# Early Detection of Breast Cancer Using Machine Learning

### MSc Research | Biomedical AI | Medical Imaging | Model Reliability

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

Edge Hill University, United Kingdom  
MSc Data Science and Artificial Intelligence (Distinction)

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
![Research](https://img.shields.io/badge/Research-Biomedical_AI-176B55)
[![Biomedical AI - Automated Tests](https://github.com/Okeyagujiobi/biomedical-ai-portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/Okeyagujiobi/biomedical-ai-portfolio/actions/workflows/tests.yml)

---

## Research Overview

This project presents my MSc research into the application of classical machine learning, deep learning, transfer learning and ensemble modelling to mammographic image classification within the broader context of early breast cancer detection.

The investigation progressed from comparative pilot studies using the MIAS and INbreast datasets to VGG16-based feature extraction, hyperparameter optimisation and stacked ensemble development.

Building on my electrical and electronic engineering background, this research established the foundation for my continuing interests in biomedical AI, medical image analysis, model generalisation, explainability and predictive reliability.

## Start Here

[Notebook guide](notebooks/README.md) | [Methodology](docs/METHODOLOGY.md) | [Results](docs/RESULTS.md) | [Limitations](docs/LIMITATIONS.md) | [Data availability](docs/DATA_AVAILABILITY.md)

The historical MSc findings and the public research engineering extension are reported separately. The latter uses artificial fixtures and independent synthetic data by default; no new clinical performance is claimed.

**Verification as of 29 December 2026:** GitHub Actions workflow #8 passed 20 tests and 3 subtests with no reported test warnings or broken requirements on Linux/Python 3.11.18. A separate audit executed the default code cells of all six notebooks and reran the 20 tests under Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0 and Matplotlib 3.10.8. Optional authorised-data, CNN, actual VGG16 and XGBoost notebook paths were not executed in that audit.

## Research Objectives

- Develop preprocessing and feature extraction pipelines for mammographic images.
- Investigate classical machine learning and deep learning approaches to image classification.
- Compare predictive performance across multiple algorithms and experimental configurations.
- Apply pretrained convolutional neural networks to medical image feature extraction.
- Develop and optimise stacked ensemble architectures.
- Explore model interpretation, generalisation and reliability.

## Research Datasets

| Dataset | Imaging Format | Research Application |
|---|---|---|
| MIAS | PGM | Mammographic abnormality classification and comparative model evaluation |
| INbreast | DICOM | BI-RADS classification, incremental sample-size experiments and combined-dataset ensemble development |

Additional mammographic datasets, including DDSM and CBIS-DDSM, were considered during the initial research scoping and dataset selection process.

## Public Demonstration Results

### Nested grouped synthetic evaluation

Notebook 04 and notebook 05 use the same synthetic reference protocol (480 observations, 160 simulated groups, 12 numerical features, seed 42). Four outer and three inner grouped folds are used.

| Model | Accuracy | Macro F1 | Brier score | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.8271 | 0.8052 | 0.1391 | 0.8680 |
| RF/SVM stack | 0.8417 | 0.8269 | 0.1200 | 0.8930 |
| SVM (hard labels) | 0.8333 | 0.8222 | — | — |

### Separate probability calibration benchmark

Notebook 06 uses the modular synthetic generator and a different evaluation design (four outer grouped folds, separate inner calibration groups). Brier scores below are not directly comparable to the different benchmark in notebook 05.

| Model | Baseline | Sigmoid | Isotonic |
|---|---:|---:|---:|
| Logistic Regression | 0.1454 | 0.1439 | 0.1481 |
| Random Forest | 0.1623 | 0.1653 | 0.1713 |
| RF/SVM stack | 0.1498 | 0.1498 | 0.1575 |

Lower is better. Sigmoid calibration modestly improved Logistic Regression in this simulation, but not Random Forest; isotonic calibration increased Brier error across these models. These are exploratory synthetic findings, not evidence of clinical effectiveness or universal calibration benefit. Full metrics and caveats are in [Results](docs/RESULTS.md).

## Research Workflow

```mermaid
flowchart TD
    A["Mammographic Imaging Research"] --> B["MIAS Pilot Study"]
    A --> C["INbreast Pilot Study"]
    B --> D["Image Preprocessing & Feature Extraction"]
    C --> D
    D --> E["Classical ML & CNN Comparison"]
    E --> F["VGG16 Transfer Learning"]
    F --> G["Stacked Ensemble Development"]
    G --> H["Hyperparameter Optimisation"]
    H --> I["Experimental Evaluation"]
    I --> J["Continuing Model Reliability Research"]
    style A fill:#153B5B,color:#FFFFFF
    style G fill:#153B5B,color:#FFFFFF
    style J fill:#176B55,color:#FFFFFF
```

## Research Methodology

### 1. MIAS Pilot Study

The initial investigation explored seven-category mammographic abnormality classification using classical machine learning and convolutional neural networks.

The implementation loaded 330 image-label entries and incorporated:

- Mammographic image loading and grayscale conversion.
- Image resizing to 64 × 64 pixels.
- Pixel-based feature representation using 4,096 features.
- Feature standardisation and categorical label encoding.
- Stratified sampling and comparative model evaluation.
- Custom CNN architecture development.
- Data augmentation and class imbalance experiments.
- Confusion matrices, ROC analysis and precision-recall curves.
- SHAP-based feature attribution.

### 2. INbreast Pilot Study

The INbreast investigation extended the experimental framework to full-field digital mammography and BI-RADS classification.

The implementation incorporated:

- DICOM image loading and processing.
- Image normalisation and resizing to 224 × 224 pixels.
- Incremental experiments using samples of 100, 200, 300 and 400 entries.
- Classical machine learning and deep learning comparisons.
- Training-set SMOTE experiments.
- Classification reports and confusion matrix analysis.

### 3. VGG16 Transfer Learning

ImageNet-pretrained VGG16 was employed as a convolutional feature extractor, exploring the integration of deep visual representations with classical machine learning algorithms.

| Architecture Component | Configuration |
|---|---|
| Pretrained network | VGG16 |
| Initial weights | ImageNet |
| Input dimensions | 224 × 224 × 3 |
| Classification head | Excluded |
| Feature representation | Flattened convolutional output |
| Feature dimensionality | 25,088 per image |

### 4. Stacked Ensemble Architecture

```mermaid
flowchart TD
    A["Mammograms: PGM / DICOM"] --> B["Image Preprocessing"]
    B --> C["224 × 224 × 3 Input"]
    C --> D["VGG16 Feature Extraction"]
    D --> E["25,088-Dimensional Feature Vector"]
    E --> F1["Random Forest"]
    E --> F2["XGBoost"]
    E --> F3["Support Vector Machine"]
    F1 --> G["Logistic Regression Meta-Learner"]
    F2 --> G
    F3 --> G
    G --> H["Experimental Classification"]
    H --> I["Model Evaluation"]
    style D fill:#153B5B,color:#FFFFFF
    style G fill:#176B55,color:#FFFFFF
```

The final historical ensemble combined Random Forest, XGBoost and Support Vector Machine base learners through a Logistic Regression meta-classifier.

Model optimisation incorporated GridSearchCV and five-fold stratified cross-validation.

The combined-dataset experiment investigated dataset-origin classification as an exploratory implementation of the proposed ensemble architecture.

## Machine Learning and Deep Learning Models

| Model Category | Implemented Algorithms |
|---|---|
| Linear Models | Logistic Regression |
| Distance-Based Learning | K-Nearest Neighbours |
| Probabilistic Learning | Gaussian Naive Bayes |
| Kernel-Based Learning | Support Vector Machine |
| Decision Trees | Decision Tree |
| Ensemble Learning | Random Forest, XGBoost |
| Deep Learning | Custom Convolutional Neural Networks |
| Transfer Learning | VGG16 |
| Stacked Ensemble | Random Forest, XGBoost, SVM and Logistic Regression |

## Experimental Results

### MIAS Pilot Study

| Model | Accuracy | Weighted F1-Score |
|---|---:|---:|
| Random Forest | **65.15%** | **53.53%** |
| XGBoost | 63.64% | 52.79% |
| CNN | 62.12% | 47.61% |
| SVM | 60.61% | 46.88% |
| KNN | 56.06% | 50.33% |

Random Forest demonstrated the strongest recorded accuracy and weighted F1-score in this experimental iteration.

### Initial INbreast Pilot Study

| Model | Accuracy |
|---|---:|
| Random Forest | **60.00%** |
| SVM | 53.33% |
| Decision Tree | 46.67% |
| KNN | 43.33% |
| CNN | 40.00% |
| XGBoost | 40.00% |
| Logistic Regression | 33.33% |
| Gaussian Naive Bayes | 23.33% |

### Exploratory Stacked Ensemble Results

| Experimental Stage | Recorded Accuracy |
|---|---:|
| Initial hold-out evaluation (n = 4) | 75.00% |
| Initial mean five-fold cross-validation | 86.67% |
| Initial GridSearchCV best CV score | 88.33% |
| Optimised hold-out evaluation (n = 12) | 100.00% |

The exploratory ensemble experiments demonstrated the implementation of a hybrid architecture integrating pretrained deep visual features, conventional machine learning classifiers and a stacked meta-learner.

These historical results relate to dataset-origin classification on small experimental samples, including augmented observations, rather than independently validated pathology-based cancer detection. They are drawn from the original implementation notebooks and academic research report and have not been independently reproduced.

## Model Evaluation and Explainability

The research incorporated the following evaluation and interpretation techniques:

- Accuracy, precision, recall and weighted F1-score.
- Confusion matrix analysis.
- Receiver Operating Characteristic curves.
- Area Under the ROC Curve.
- Precision-recall analysis.
- Cross-validation and hyperparameter optimisation.
- SHAP-based feature attribution.

These methods provided a foundation for investigating predictive performance, classification behaviour and model interpretability.

## Continuing Research: Beyond Classification Accuracy

My continuing research builds on the original MSc implementation, with particular emphasis on improving experimental rigour and predictive reliability in biomedical AI.

Priority areas include consistent pathology labels, patient-level validation, training-only augmentation and preprocessing, independent evaluation and probability reliability assessment.

### Long-term clinical research architecture (proposed)

```mermaid
flowchart TD
    A["Authorised Medical Imaging Data"] --> B["Pathology Label Harmonisation"]
    B --> C["Patient-Level Data Partitioning"]
    C --> D["Training-Only Preprocessing"]
    D --> E["Classical & Deep Feature Extraction"]
    E --> F["Leakage-Aware Model Development"]
    F --> G["Hyperparameter Optimisation"]
    G --> H["Voting & Stacked Ensembles"]
    H --> I["Probability Calibration"]
    I --> J["Independent External Evaluation"]
    J --> K["Uncertainty & Explainability"]
    K --> L["Model Reliability & Error Analysis"]
    style C fill:#153B5B,color:#FFFFFF
    style I fill:#176B55,color:#FFFFFF
    style L fill:#176B55,color:#FFFFFF
```

### Research Directions

- Classical medical image feature engineering.
- Texture and intensity-based feature extraction.
- Patient-level and group-aware cross-validation.
- Data leakage prevention and experimental reproducibility.
- Hyperparameter optimisation.
- Voting and stacked ensemble modelling.
- Cross-dataset generalisation.
- Probability calibration and reliability diagrams.
- Brier score analysis.
- Predictive uncertainty estimation.
- Explainable artificial intelligence.
- Selective prediction and uncertainty-aware decision support.

The public extension implements group-aware validation, nested stacking, calibration and synthetic evaluation. Retrospective limitations of the original experiments motivate further authorised-data evaluation, harmonised clinical targets, augmentation and resampling within training partitions, and external validation.

## Repository Structure

```text
biomedical-ai-portfolio/
├── .github/workflows/tests.yml
├── .gitignore
├── README.md
└── breast-cancer-early-detection-ml/
    ├── README.md
    ├── requirements.txt
    ├── data/
    │   ├── README.md
    │   └── synthetic/README.md
    ├── docs/
    │   ├── DATA_AVAILABILITY.md
    │   ├── LIMITATIONS.md
    │   ├── METHODOLOGY.md
    │   └── RESULTS.md
    ├── notebooks/
    │   ├── README.md
    │   ├── 01_mias_classification.ipynb
    │   ├── 02_inbreast_classification.ipynb
    │   ├── 03_vgg16_feature_extraction.ipynb
    │   ├── 04_stacked_ensemble.ipynb
    │   ├── 05_model_evaluation.ipynb
    │   └── 06_probability_calibration.ipynb
    ├── src/
    │   ├── __init__.py
    │   ├── calibration.py
    │   ├── ensemble.py
    │   ├── evaluation.py
    │   ├── feature_extraction.py
    │   ├── models.py
    │   ├── preprocessing.py
    │   └── synthetic_data.py
    └── tests/
        ├── test_calibration.py
        └── test_leakage_prevention.py
```

## Reproduce the public demonstrations

From a local clone of the repository:

```bash
cd breast-cancer-early-detection-ml
python -m venv .venv
# Activate the environment (Linux/macOS)
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest tests/ -v --tb=short
jupyter lab
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Python 3.11 is the CI reference; the direct dependencies are pinned, not the entire transitive environment. Use the repository's [notebook guide](notebooks/README.md) and keep all restricted-data and optional training switches disabled for public reproduction. Notebooks 01–03 run smoke tests by default; notebooks 04–06 run synthetic benchmarks. Raw and processed medical data are not provided.

## Research and Implementation Status

| Component | Status |
|---|---|
| Original MSc research and historical results | Completed and documented; not independently reproduced |
| Public reconstructed notebooks | Six published; default code paths independently executed |
| Synthetic group-aware ensemble and evaluation | Implemented and demonstrated |
| Probability calibration | Implemented and demonstrated |
| Modular Python source code and 20 automated tests | CI verified |
| Authorised imaging re-evaluation and full VGG16/XGBoost notebook paths | Require separate validation |
| Pathology harmonisation and external clinical validation | Future research |

## Technical Stack

| Domain | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | NumPy, Pandas |
| Classical Machine Learning | Scikit-learn, XGBoost |
| Class Imbalance | Imbalanced-learn, SMOTE |
| Deep Learning | TensorFlow, Keras, CNNs |
| Transfer Learning | VGG16 |
| Medical Image Processing | OpenCV, Pillow, Pydicom, Scikit-image |
| Explainable AI | SHAP |
| Statistical Evaluation | Cross-Validation, ROC-AUC, Classification Metrics |
| Visualisation | Matplotlib, Seaborn |
| Development | Jupyter Notebook, GitHub |

## Academic Research Provenance

This project is based on the original Research and Development investigation undertaken at Edge Hill University as part of the MSc Data Science and Artificial Intelligence programme.

The supporting research materials comprise:

- Original MIAS implementation notebook.
- Original INbreast implementation notebook.
- Ensemble method implementation notebook.
- Final academic research project report.

The portfolio distinguishes completed historical academic work, implemented public synthetic research extensions and future clinical validation.

## Data Availability and Research Ethics

This public repository does not distribute restricted mammographic datasets, identifiable patient information or confidential clinical records.

Implementation materials and supplementary figures will be shared subject to applicable dataset licences, institutional requirements and intellectual property permissions.

Default public experiments use independently generated synthetic data and artificial fixtures. Authorised medical data are required for the optional imaging experiments.

This project is intended for academic and technical research and does not constitute a clinically validated diagnostic system.

## Author and Researcher

### Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

**ML/RL Research Engineer [Contract] | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

- MSc Data Science and Artificial Intelligence (Distinction) — Edge Hill University, United Kingdom
- BEng Electrical and Electronic Engineering (Second Class Upper) — Enugu State University of Science and Technology, Nigeria
- COREN-Registered Electrical Engineer
- Professional Member, British Computer Society (MBCS)
- Member, Nigerian Society of Engineers (MNSE)
- [Microsoft Certified: Azure AI Fundamentals (AI-900)](https://www.credly.com/badges/26f486cc-95ce-4ec7-ae1f-e027ae5a0a72/linked_in_profile)
- [BCS Level 5 Accredited Programme: Microsoft AI Fundamentals — Digital Badge](https://www.bcs.org/validate-your-digital-badge/?credential=80c234fc-17be-4d55-9eff-1edcc9fd6128)

## Research and Professional Collaboration

I welcome interdisciplinary research collaborations and professional opportunities in biomedical AI, medical imaging, machine learning engineering, model reliability, explainable AI and intelligent engineering systems.

My broader research interests focus on developing reliable, interpretable and reproducible AI solutions for complex healthcare and industrial environments.

## Connect With Me

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Biomedical AI Research Portfolio](https://github.com/Okeyagujiobi/biomedical-ai-portfolio)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)
- **Email:** [okey.agujiobi@yahoo.com](mailto:okey.agujiobi@yahoo.com)
