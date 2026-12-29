# Early Detection of Breast Cancer Using Machine Learning

### MSc Research | Biomedical AI | Medical Imaging | Model Reliability

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

Edge Hill University, United Kingdom  
MSc Data Science and Artificial Intelligence (Distinction)

---

## Research Overview

This project investigates the application of classical machine learning, deep learning, transfer learning and ensemble modelling to mammographic image classification within the broader context of early breast cancer detection.

The original research progressed from independent MIAS and INbreast pilot studies to VGG16-based feature extraction, hyperparameter optimisation and stacked ensemble development.

This portfolio documents the historical implementation, experimental findings and methodological limitations, providing a foundation for continuing research into reliable, interpretable and reproducible biomedical AI.

## Research Objectives

- Develop medical image preprocessing and feature extraction pipelines.
- Compare classical machine learning algorithms with convolutional neural networks.
- Investigate pretrained deep learning architectures for mammographic feature extraction.
- Combine complementary machine learning models through stacked ensemble learning.
- Evaluate predictive performance using established classification metrics.
- Investigate model generalisation, experimental reliability and methodological limitations.

## Research Datasets

| Dataset | Imaging Format | Research Application |
|---|---|---|
| MIAS | PGM | Mammographic abnormality classification and comparative model evaluation |
| INbreast | DICOM | BI-RADS classification, incremental sample-size experiments and combined-dataset ensemble development |

DDSM and CBIS-DDSM were also considered during the initial dataset selection process.

The original mammographic images and dataset annotations are not distributed through this repository.

## Research Workflow

```mermaid
flowchart TD
    A["Mammographic Imaging Research"] --> B["MIAS Pilot Study"]
    A --> C["INbreast Pilot Study"]
    B --> D["Image Preprocessing"]
    C --> D
    D --> E["Classical ML & CNN Comparison"]
    E --> F["VGG16 Feature Extraction"]
    F --> G["Stacked Ensemble Development"]
    G --> H["Hyperparameter Optimisation"]
    H --> I["Experimental Evaluation"]
    I --> J["Retrospective Methodological Review"]
    J --> K["Independent Model Reliability Extension"]
    style A fill:#153B5B,color:#FFFFFF
    style G fill:#153B5B,color:#FFFFFF
    style K fill:#176B55,color:#FFFFFF
```

## Research Methodology

### 1. MIAS Pilot Study

The initial investigation evaluated classical machine learning and deep learning approaches to seven-category mammographic abnormality classification.

The implementation loaded 330 image-label entries and explored:

- Grayscale conversion and image resizing to 64 × 64 pixels.
- Pixel-based feature representation using 4,096 features.
- Feature standardisation and categorical label encoding.
- Stratified sampling and model comparison.
- Custom convolutional neural networks.
- Data augmentation and class imbalance handling.
- Confusion matrices, ROC analysis and precision-recall curves.
- SHAP-based feature attribution.

### 2. INbreast Pilot Study

The INbreast investigation extended the experimental framework to full-field digital mammography.

The implementation explored:

- DICOM image loading and processing.
- BI-RADS classification.
- Image normalisation and resizing to 224 × 224 pixels.
- Incremental experiments using samples of 100, 200, 300 and 400 entries.
- Training-set SMOTE experiments.
- Comparative classical machine learning and CNN evaluation.
- Classification reports and confusion matrix analysis.

### 3. VGG16 Transfer Learning

ImageNet-pretrained VGG16 was used as a convolutional feature extractor for the combined-dataset experiments.

| Component | Configuration |
|---|---|
| Input dimensions | 224 × 224 × 3 |
| Pretrained architecture | VGG16 |
| Pretrained weights | ImageNet |
| Classification head | Excluded |
| Feature representation | Flattened convolutional output |
| Extracted features | 25,088 per image |

This hybrid approach explored the integration of deep visual representations with conventional machine learning algorithms.

### 4. Stacked Ensemble Architecture

```mermaid
flowchart TD
    A["Mammograms: PGM / DICOM"] --> B["Image Preprocessing"]
    B --> C["224 × 224 × 3 Input"]
    C --> D["VGG16 Feature Extractor"]
    D --> E["25,088-Dimensional Feature Vector"]
    E --> F1["Random Forest"]
    E --> F2["XGBoost"]
    E --> F3["Support Vector Machine"]
    F1 --> G["Logistic Regression Meta-Learner"]
    F2 --> G
    F3 --> G
    G --> H["Dataset-Origin Classification"]
    H --> I["Experimental Performance Evaluation"]
    style D fill:#153B5B,color:#FFFFFF
    style G fill:#176B55,color:#FFFFFF
```

The final historical stacked ensemble combined Random Forest, XGBoost and Support Vector Machine base learners through a Logistic Regression meta-classifier.

Hyperparameter optimisation was performed using GridSearchCV with five-fold stratified cross-validation.

## Machine Learning Models

| Category | Algorithms |
|---|---|
| Linear Models | Logistic Regression |
| Distance-Based Learning | K-Nearest Neighbours |
| Probabilistic Learning | Gaussian Naive Bayes |
| Kernel-Based Learning | Support Vector Machine |
| Tree-Based Learning | Decision Tree |
| Ensemble Learning | Random Forest, XGBoost |
| Deep Learning | Custom Convolutional Neural Networks |
| Transfer Learning | VGG16 Feature Extraction |
| Combined Ensemble | Stacking with Logistic Regression Meta-Classifier |

## Experimental Results

### MIAS Pilot Study

Recorded results from the five-model comparison:

| Model | Accuracy | Weighted F1-Score |
|---|---:|---:|
| Random Forest | **65.15%** | **53.53%** |
| XGBoost | 63.64% | 52.79% |
| CNN | 62.12% | 47.61% |
| SVM | 60.61% | 46.88% |
| KNN | 56.06% | 50.33% |

Random Forest achieved the highest recorded accuracy and weighted F1-score in this experimental iteration.

### Initial INbreast Pilot Study

Recorded results from the initial 100-entry experiment:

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

### Stacked Ensemble Experiments

| Experimental Stage | Recorded Accuracy |
|---|---:|
| Initial hold-out evaluation (n = 4) | 75.00% |
| Initial mean five-fold cross-validation | 86.67% |
| Initial GridSearchCV best CV score | 88.33% |
| Optimised hold-out evaluation (n = 12) | 100.00% |

The final historical ensemble experiment used 20 original images and their augmented versions, generating 60 feature vectors.

The recorded accuracy, precision, recall and F1-score reached 1.00 on the final 12-observation evaluation subset.

**Interpretation:** The combined-dataset implementation used dataset-origin labels rather than confirmed pathology labels. These results describe preliminary dataset-origin classification experiments and do not establish breast cancer diagnostic accuracy.

All reported figures are extracted from saved historical notebook outputs and the original academic report. They have not been independently reproduced.

## Evaluation Framework

| Evaluation Method | Purpose |
|---|---|
| Accuracy | Overall classification performance |
| Precision | Proportion of positive predictions that are correct |
| Recall / Sensitivity | Proportion of positive examples correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Examination of classification errors |
| ROC-AUC | Discrimination across classification thresholds |
| Precision-Recall Analysis | Evaluation of performance across precision-recall trade-offs |
| SHAP | Investigation of model feature contributions |

## Retrospective Methodological Review

A subsequent inspection of the original implementation identified several methodological limitations that inform the next phase of research.

| Identified Limitation | Proposed Improvement |
|---|---|
| Dataset-origin labels rather than pathology ground truth | Harmonised clinical classification labels |
| Oversampling before data splitting in some MIAS experiments | Resampling exclusively within training partitions |
| Feature standardisation before splitting in some experiments | Training-only preprocessing pipelines |
| Augmentation before partitioning in the final ensemble experiment | Augmentation restricted to training images |
| Absence of explicit patient-level grouping | Patient-level and group-aware cross-validation |
| Small evaluation subsets | Larger, independently defined evaluation cohorts |
| Potential cross-dataset confounding | Independent external validation with consistent outcomes |
| Limited probability reliability assessment | Probability calibration and uncertainty quantification |

These findings highlight the distinction between experimental predictive performance and the reliability required for biomedical AI applications.

## Independent Research Extension

### Beyond Accuracy: Reliable and Explainable Biomedical AI

Building on the original MSc investigation, my continuing research will examine how machine learning models behave when evaluated under more rigorous validation conditions.

```mermaid
flowchart TD
    A["Authorised Mammographic Data"] --> B["Pathology Label Harmonisation"]
    B --> C["Patient-Level Data Partitioning"]
    C --> D["Training-Only Preprocessing"]
    D --> E["Classical & Deep Feature Extraction"]
    E --> F["Leakage-Aware Model Development"]
    F --> G["Hyperparameter Optimisation"]
    G --> H["Voting & Stacked Ensembles"]
    H --> I["Probability Calibration"]
    I --> J["Independent External Evaluation"]
    J --> K["Uncertainty & Explainability"]
    K --> L["Error Analysis & Research Conclusions"]
    style C fill:#153B5B,color:#FFFFFF
    style I fill:#176B55,color:#FFFFFF
    style J fill:#176B55,color:#FFFFFF
```

### Research Focus

- Classical image feature engineering, including texture and intensity descriptors.
- Patient-level and group-aware cross-validation.
- Leakage-aware preprocessing and model development.
- Comparative classical machine learning experiments.
- Voting and stacked ensemble optimisation.
- Cross-dataset generalisation.
- Probability calibration and reliability diagrams.
- Brier score analysis.
- Predictive uncertainty estimation.
- Explainable AI and systematic failure-mode analysis.
- Selective prediction and uncertainty-aware decision support.

The independent research extension is planned and is distinguished from the completed historical MSc implementation.

## Planned Repository Structure

```text
breast-cancer-early-detection-ml/
│
├── README.md
│
├── docs/
│   ├── METHODOLOGY.md
│   ├── RESULTS.md
│   ├── DATA_AVAILABILITY.md
│   └── LIMITATIONS.md
│
├── notebooks/
│   ├── 01_mias_pilot_study.ipynb
│   ├── 02_inbreast_pilot_study.ipynb
│   ├── 03_vgg16_feature_extraction.ipynb
│   ├── 04_stacked_ensemble.ipynb
│   └── 05_model_reliability_extension.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── models.py
│   ├── evaluation.py
│   └── calibration.py
│
├── figures/
├── tests/
├── requirements.txt
└── .gitignore
```

## Reproducibility & Implementation Status

| Research Component | Status |
|---|---|
| Original MSc research | Completed |
| MIAS implementation notebook | Recovered and reviewed |
| INbreast implementation notebook | Recovered and reviewed |
| VGG16 and stacked ensemble notebook | Recovered and reviewed |
| Original academic research report | Recovered and reviewed |
| Historical experimental results | Documented |
| Detailed public methodology | In preparation |
| Public implementation notebooks | Pending permissions and sanitisation |
| Reproducible software modules | Planned |
| Independent model reliability experiments | Planned |

Execution instructions and verified software dependencies will be provided when the reviewed implementation is made available.

## Technical Stack

| Domain | Tools & Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Classical Machine Learning | Scikit-learn, XGBoost |
| Class Imbalance | Imbalanced-learn, SMOTE |
| Deep Learning | TensorFlow, Keras, CNNs, VGG16 |
| Medical Image Processing | OpenCV, Pillow, Pydicom, Scikit-image |
| Explainable AI | SHAP |
| Statistical Evaluation | Classification Metrics, ROC-AUC, Cross-Validation |
| Visualisation | Matplotlib, Seaborn |
| Development | Jupyter Notebook, GitHub |

## Academic Research Provenance

The historical experimental documentation is based on:

- Original MIAS Research and Development implementation notebook.
- Original INbreast Research and Development implementation notebook.
- Original ensemble method implementation notebook.
- Final Research and Development academic project report, Edge Hill University.

The public documentation distinguishes recorded experimental findings from results that require further independent verification.

## Research Ethics & Data Governance

Restricted mammographic datasets, identifiable patient information, confidential clinical records and proprietary commercial materials are excluded from this repository.

Original research materials will only be publicly released after appropriate review of dataset licences, institutional requirements, intellectual property permissions and data-sharing conditions.

Independent public demonstrations may use appropriately licensed or synthetic data where suitable.

**Research disclaimer:** This work is intended for academic and technical investigation. It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical judgement.

## Author

### Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

**ML/RL Research Engineer [Contract] | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

- MSc Data Science and Artificial Intelligence (Distinction) — Edge Hill University, United Kingdom
- BEng Electrical and Electronic Engineering (Second Class Upper) — Enugu State University of Science and Technology, Nigeria
- COREN-Registered Electrical Engineer
- Professional Member, British Computer Society (MBCS)
- Member, Nigerian Society of Engineers (MNSE)
- [Microsoft Certified: Azure AI Fundamentals (AI-900)](https://www.credly.com/badges/26f486cc-95ce-4ec7-ae1f-e027ae5a0a72/linked_in_profile)
- [BCS Level 5 Accredited Programme: Microsoft AI Fundamentals — Digital Badge](https://www.bcs.org/validate-your-digital-badge/?credential=80c234fc-17be-4d55-9eff-1edcc9fd6128)

## Research & Professional Collaboration

I welcome opportunities to collaborate with researchers, engineers, academic institutions and industry professionals working in biomedical AI, medical imaging, model reliability, explainable AI and intelligent engineering systems.

My wider research interests include uncertainty-aware machine learning, trustworthy clinical AI, interdisciplinary engineering research and reliable AI-assisted decision support.

## Connect With Me

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Biomedical AI Research Portfolio](https://github.com/Okeyagujiobi/biomedical-ai-portfolio)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)
- **Email:** [okey.agujiobi@yahoo.com](mailto:okey.agujiobi@yahoo.com)
