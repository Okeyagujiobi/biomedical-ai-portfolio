
# Experimental Results

## Early Detection of Breast Cancer Using Machine Learning

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

Edge Hill University, United Kingdom  
MSc Data Science and Artificial Intelligence (Distinction)

---

[Project Overview](../README.md) | [Methodology](METHODOLOGY.md) | **Results** | [Research Considerations](LIMITATIONS.md) | [Data Availability](DATA_AVAILABILITY.md)

---

## 1. Results Overview

This document presents the experimental findings from the original MSc Research and Development investigation into mammographic image classification using classical machine learning, deep learning, transfer learning and ensemble modelling.

The experimental results are organised into four principal stages:

1. MIAS preliminary model comparison.
2. MIAS extended model evaluation and class imbalance experiments.
3. INbreast incremental model evaluation.
4. VGG16-based stacked ensemble experiments.

Sections 2–10 document historical saved implementation outputs and reported academic research results. Section 11 reports separately reproduced synthetic benchmarks; neither is presented as independently validated clinical performance.

The underlying model development procedures, architectural configurations and experimental design are documented in the accompanying [Research Methodology](METHODOLOGY.md).

## 2. MIAS Preliminary Model Comparison

### 2.1 Initial Experimental Sample

The preliminary experiments used a stratified sample of approximately 30% of the loaded MIAS observations.

| Experimental Partition | Observations |
|---|---:|
| Total sample | 99 |
| Training subset | 79 |
| Testing subset | 20 |

### 2.2 Initial Classifier Performance

| Model | Accuracy | Weighted F1-Score |
|---|---:|---:|
| XGBoost | 60.00% | **46.45%** |
| Random Forest | 60.00% | 45.00% |
| Support Vector Machine | 60.00% | 45.00% |
| Optimised CNN | 60.00% | 45.00% |
| K-Nearest Neighbours | 50.00% | 42.86% |
| Decision Tree | 45.00% | 40.00% |
| Logistic Regression | 35.00% | 35.00% |
| Gaussian Naive Bayes | 5.00% | 7.50% |

### Experimental Observation

Random Forest, XGBoost, SVM and CNN demonstrated comparable initial accuracy, while XGBoost recorded the highest weighted F1-score in this iteration.

The preliminary findings informed the selection of classifiers for subsequent experiments.

## 3. MIAS Extended Model Evaluation

The five selected classifiers were subsequently evaluated using the full loaded image-label dataset.

| Model | Accuracy | Weighted F1-Score |
|---|---:|---:|
| Random Forest | **65.15%** | **53.53%** |
| XGBoost | 63.64% | 52.79% |
| Optimised CNN | 62.12% | 47.61% |
| Support Vector Machine | 60.61% | 46.88% |
| K-Nearest Neighbours | 56.06% | 50.33% |

### Comparative Accuracy

```mermaid
xychart-beta
    title "MIAS Model Comparison"
    x-axis ["RF", "XGBoost", "CNN", "SVM", "KNN"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [65.15, 63.64, 62.12, 60.61, 56.06]
```

Random Forest recorded the highest accuracy and weighted F1-score in this extended experimental iteration.

The comparative results supported further investigation of ensemble-based classifiers and their potential integration with deep convolutional feature representations.

## 4. MIAS Class Imbalance Experiments

The investigation also explored random oversampling to address differences in representation across mammographic abnormality categories.

### 4.1 Resampling Experiment

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
|---|---:|---:|---:|---:|
| Random Forest | 99.66% | 99.66% | 99.66% | 99.66% |
| XGBoost | 96.90% | 97.05% | 96.90% | 96.74% |
| K-Nearest Neighbours | 86.90% | 88.75% | 86.90% | 82.93% |

### 4.2 Subsequent Resampling Experiment

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
|---|---:|---:|---:|---:|
| Random Forest | 97.59% | 97.75% | 97.59% | 97.52% |
| XGBoost | 97.59% | 97.72% | 97.59% | 97.51% |

These experiments examined the behaviour of classifiers under oversampled class distributions.

Because resampling preceded data partitioning, related or duplicated observations may have appeared across training and testing subsets. The recorded figures are therefore treated as exploratory results rather than independent measures of predictive generalisation.

The findings informed the continuing research interest in training-only resampling and group-aware evaluation.

## 5. INbreast Initial Model Comparison

The initial INbreast experiment evaluated eight machine learning and deep learning models using a 100-entry sample and a 30-observation evaluation subset.

### 5.1 Recorded Classification Performance

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
|---|---:|---:|---:|---:|
| Random Forest | **60.00%** | 69.49% | 60.00% | 48.41% |
| SVM | 53.33% | 75.11% | 53.33% | 37.10% |
| Decision Tree | 46.67% | 53.95% | 46.67% | 44.92% |
| KNN | 43.33% | 55.87% | 43.33% | 38.12% |
| CNN | 40.00% | — | — | — |
| XGBoost | 40.00% | 54.49% | 40.00% | 32.82% |
| Logistic Regression | 33.33% | 44.74% | 33.33% | 31.63% |
| Gaussian Naive Bayes | 23.33% | 43.08% | 23.33% | 22.99% |

A dash indicates that the corresponding metric was not included in the extracted result summary.

### 5.2 Comparative Accuracy

```mermaid
xychart-beta
    title "INbreast Initial Model Comparison"
    x-axis ["RF", "SVM", "DT", "KNN", "CNN", "XGB", "LR", "NB"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [60, 53.33, 46.67, 43.33, 40, 40, 33.33, 23.33]
```

Random Forest demonstrated the strongest recorded accuracy in the initial INbreast experimental comparison.

## 6. INbreast Incremental Model Evaluation

The original implementation investigated model behaviour across increasing experimental sample sizes.

### 6.1 Comparative Accuracy Across Experimental Iterations

| Model | 100 Entries | 200 Entries | 300 Entries |
|---|---:|---:|---:|
| Random Forest | 60.00% | 30.00% | 41.11% |
| SVM | 53.33% | 33.33% | 31.11% |
| Decision Tree | 46.67% | 26.67% | 31.11% |
| KNN | 43.33% | 16.67% | 16.67% |
| CNN | 40.00% | 41.67% | 57.78% |

These figures represent distinct experimental iterations involving changes in sample composition and model configurations. They should not be interpreted as a controlled learning-curve experiment.

### 6.2 CNN Experimental Progression

| Experimental Configuration | Recorded Accuracy |
|---|---:|
| Initial 100-entry experiment | 40.00% |
| 200-entry experiment | 41.67% |
| 300-entry experiment | **57.78%** |
| Subsequent 300-entry experiment | 46.67% |
| Expanded 400-entry experiment | 49.17% |

```mermaid
xychart-beta
    title "INbreast CNN Experimental Iterations"
    x-axis ["100", "200", "300-A", "300-B", "400"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [40, 41.67, 57.78, 46.67, 49.17]
```

The experimental progression demonstrated variability across model configurations and sample compositions, providing a foundation for further investigation into model stability and generalisation.

## 7. VGG16 and Stacked Ensemble Experiments

### 7.1 Feature Extraction Configuration

| Component | Recorded Configuration |
|---|---|
| Feature extraction architecture | VGG16 |
| Pretrained weights | ImageNet |
| Image input | 224 × 224 × 3 |
| Feature representation | Flattened convolutional output |
| Feature vector dimensions | 25,088 |
| Base learners | Random Forest, XGBoost, SVM |
| Meta-classifier | Logistic Regression |

The hybrid architecture combined pretrained convolutional feature extraction with classical machine learning decision models.

Stacked generalisation was investigated as a means of integrating the predictive behaviour of complementary base learners.

### 7.2 Exploratory Ensemble Performance

| Experimental Stage | Recorded Accuracy |
|---|---:|
| Initial hold-out evaluation (n = 4) | 75.00% |
| Initial mean five-fold cross-validation | 86.67% |
| Initial GridSearchCV best CV score | 88.33% |
| Optimised hold-out evaluation (n = 12) | 100.00% |

```mermaid
xychart-beta
    title "Historical Ensemble Experimental Performance"
    x-axis ["Initial Test", "Mean CV", "Grid Search", "Final Test"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [75, 86.67, 88.33, 100]
```

The optimised historical experiment generated 60 feature representations from 20 original images and their augmented versions.

The combined-dataset experiments used image-source labels to distinguish MIAS and INbreast representations. Accordingly, the reported results describe exploratory dataset-origin classification rather than confirmed breast cancer pathology classification.

The figures represent different experimental configurations and evaluation procedures rather than a controlled comparison on an identical independent test set.

## 8. Final Ensemble Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Class 0 — MIAS | 1.00 | 1.00 | 1.00 | 4 |
| Class 1 — INbreast | 1.00 | 1.00 | 1.00 | 8 |
| Macro Average | 1.00 | 1.00 | 1.00 | 12 |
| Weighted Average | 1.00 | 1.00 | 1.00 | 12 |

### Confusion Matrix

| Actual / Predicted | MIAS | INbreast |
|---|---:|---:|
| MIAS | 4 | 0 |
| INbreast | 0 | 8 |

The historical experiment demonstrates the implementation of VGG16-based feature extraction, stacked ensemble integration and hyperparameter optimisation.

The small evaluation subset, dataset-source labels and augmentation before data partitioning constrain interpretation of the recorded performance.

The continuing research programme will extend this implementation through independently defined partitions, harmonised clinical outcome labels and patient-aware validation.

## 9. Recorded Ensemble Hyperparameters

| Model | Parameter | Optimised Value |
|---|---|---|
| Random Forest | Number of estimators | 100 |
| Random Forest | Maximum depth | None |
| XGBoost | Number of estimators | 50 |
| XGBoost | Learning rate | 0.1 |
| XGBoost | Maximum depth | 3 |
| SVM | Regularisation C | 0.1 |
| SVM | Kernel | Linear |
| Logistic Regression | Regularisation C | 10 |

These parameters provide a recorded reference configuration for the historical stacked ensemble implementation.

Their suitability for independent biomedical classification tasks will be assessed through subsequent experiments.

## 10. Principal Research Findings

The historical implementation established practical experience in:

- Comparative classical machine learning experimentation.
- Mammographic image preprocessing.
- Custom CNN development.
- Class imbalance investigation.
- DICOM medical image processing.
- VGG16-based feature extraction.
- Hyperparameter optimisation.
- Stacked ensemble modelling.
- Classification performance evaluation.
- SHAP-based model interpretation.

### Comparative Research Observations

| Research Area | Experimental Observation |
|---|---|
| MIAS Classical Machine Learning | Random Forest recorded the highest accuracy and weighted F1-score in the extended five-model comparison |
| MIAS Class Imbalance | Oversampled experiments demonstrated strong recorded classification performance within their experimental configurations |
| INbreast Classical Machine Learning | Random Forest recorded the highest accuracy in the initial eight-model comparison |
| INbreast CNN Development | Classification performance varied across sample sizes and experimental configurations |
| VGG16 Feature Extraction | Deep convolutional representations were successfully integrated with conventional machine learning models |
| Stacked Ensemble Development | The architecture combined multiple base learners through Logistic Regression meta-learning |
| Model Interpretation | SHAP investigations provided a foundation for further exploration of feature contributions |

The experimental variations also motivate further investigation into validation design, dataset characteristics, predictive uncertainty and model reliability.

## 11. Public Synthetic Research Extension

### 11.1 Nested group-aware model evaluation (notebooks 04–05)

The reference simulation contains 480 observations from 160 simulated groups, 12 abstract numerical features, and a seed of 42. The default stack contains Random Forest and SVM with Logistic Regression as meta-classifier. Four outer folds and three inner grouped folds generate held-out predictions.

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8271 | 0.7983 | 0.8052 | 0.8248 | 0.8680 | 0.7586 |
| RF/SVM stack | 0.8417 | 0.8288 | 0.8269 | 0.8421 | 0.8930 | 0.8225 |
| SVM (hard labels) | 0.8333 | 0.8333 | 0.8222 | 0.8356 | — | — |

| Model | Brier score | Log loss | Confidence ECE | Group-bootstrap accuracy interval |
|---|---:|---:|---:|---|
| Random Forest | 0.1391 | 0.4435 | 0.0740 | 0.7771–0.8708 |
| RF/SVM stack | 0.1200 | 0.3919 | 0.0266 | 0.7938–0.8833 |
| SVM (hard labels) | — | — | — | 0.7854–0.8771 |

The stack improved pooled accuracy by 1.46 percentage points over Random Forest in this simulation; it did not exceed SVM on balanced accuracy. Bootstrap intervals use 1,000 resamples of complete groups for fixed out-of-fold predictions. They do not include all training variability or establish external generalisation. The confidence ECE here compares confidence with correctness, not positive-class probability with observed outcome.

### 11.2 Three-way grouped probability calibration (notebook 06)

This separate benchmark uses the modular generator: 480 observations from 160 groups (312 negative, 168 positive), 12 features, seed 42. Each outer split separates model fitting, calibration and held-out evaluation groups. Sigmoid and isotonic mappings are evaluated on the same held-out observations as the baseline.

| Model | Calibration | Brier score | Positive-class ECE | Log loss | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Baseline | 0.1454 | 0.0673 | 0.4646 | 0.8454 |
| Logistic Regression | Sigmoid | 0.1439 | 0.0494 | 0.4495 | 0.8506 |
| Logistic Regression | Isotonic | 0.1481 | 0.0772 | 1.2033 | 0.8421 |
| Random Forest | Baseline | 0.1623 | 0.0411 | 0.4954 | 0.8080 |
| Random Forest | Sigmoid | 0.1653 | 0.0683 | 0.4998 | 0.8080 |
| Random Forest | Isotonic | 0.1713 | 0.0633 | 0.8565 | 0.8018 |
| RF/SVM stack | Baseline | 0.1498 | 0.0500 | 0.4726 | 0.8332 |
| RF/SVM stack | Sigmoid | 0.1498 | 0.0591 | 0.4645 | 0.8383 |
| RF/SVM stack | Isotonic | 0.1575 | 0.0547 | 1.0253 | 0.8237 |

Lower Brier, ECE and log loss and higher ROC-AUC are preferable. Sigmoid modestly reduced Logistic Regression Brier error (about 0.0016 using unrounded values) and log loss, but increased Random Forest Brier error. The stack's Brier change with sigmoid rounded to zero. Isotonic increased Brier error and log loss in all three comparisons; limited calibration samples and extreme probabilities deserve scrutiny. Calibration is not guaranteed to improve reliability, and no single result establishes a universally preferred method. Differences in pooled ROC-AUC may reflect cross-fold score transformations; they are not evidence that a monotonic mapping improves within-fold ranking.

The two synthetic protocols use different generated samples and modelling/partition definitions; their absolute scores should not be directly compared. These results were reproduced to displayed precision when executing the default code cells in a separate Python 3.12.16 audit. No restricted clinical data were accessed.

### 11.3 Software verification

GitHub Actions workflow #8 (29 December 2026): Python 3.11.18 on Linux, 20 tests and 3 subtests passed, no reported test warnings, no broken package requirements. In a separate local audit, the six notebooks' default code cells completed and all 20 unittest tests passed. The CI workflow verifies the configured unit tests, not every optional imaging experiment. See [notebook guide](../notebooks/README.md).

Further work includes pathology-based external evaluation, larger calibration cohorts, repeated grouped resampling and selective prediction. See [limitations](LIMITATIONS.md).

## 12. Research Provenance and Interpretation

The historical results in sections 2–10 are based on:

- Original MIAS implementation notebook.
- Original INbreast implementation notebook.
- Original ensemble method implementation notebook.
- Final academic Research and Development project report.

The historical numerical findings in sections 2–10 are transcribed from saved outputs rather than newly executed medical-image experiments. Section 11 is explicitly separate and reports independently rerun synthetic demonstrations.

Intermediate debugging experiments using randomly generated feature arrays are excluded from the mammographic experiment summaries.

The historical experiments provide a technical foundation for continuing investigation into biomedical AI, medical imaging, ensemble learning and machine learning reliability.

The documented research is intended for academic and technical investigation and does not establish clinical diagnostic effectiveness.

Information concerning the availability of original research materials and future public implementations is provided in [Data Availability, Research Ethics & Reproducibility](DATA_AVAILABILITY.md).

---

## Author

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

**Machine Learning & Reinforcement Learning Research Engineer | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Biomedical AI Research Portfolio](https://github.com/Okeyagujiobi/biomedical-ai-portfolio)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)

---

[Project Overview](../README.md) | [Methodology](METHODOLOGY.md) | **Results** | [Research Considerations](LIMITATIONS.md) | [Data Availability](DATA_AVAILABILITY.md)
