
# Research Methodology

## Early Detection of Breast Cancer Using Machine Learning

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

Edge Hill University, United Kingdom  
MSc Data Science and Artificial Intelligence (Distinction)

---

[Project Overview](../README.md) | **Methodology** | [Results](RESULTS.md) | [Research Considerations](LIMITATIONS.md) | [Data Availability](DATA_AVAILABILITY.md)

---

## 1. Research Design

The research adopted a comparative experimental approach to investigating classical machine learning, deep learning, transfer learning and ensemble modelling for mammographic image classification.

The investigation progressed through four principal stages:

1. MIAS pilot study and preliminary model comparison.
2. INbreast pilot study and incremental experimental evaluation.
3. VGG16-based feature extraction and hybrid model development.
4. Stacked ensemble implementation and hyperparameter optimisation.

This progressive approach supported the investigation of individual classifier capabilities, deep visual feature representations and combined machine learning architectures.

## 2. Research Framework

```mermaid
flowchart TD
    A["Dataset Selection"] --> B1["MIAS: PGM Images"]
    A --> B2["INbreast: DICOM Images"]
    B1 --> C["Exploratory Data Analysis"]
    B2 --> C
    C --> D["Image Preprocessing"]
    D --> E["Classical ML & CNN Experiments"]
    E --> F["Comparative Model Evaluation"]
    F --> G["VGG16 Feature Extraction"]
    G --> H["Stacked Ensemble Development"]
    H --> I["Hyperparameter Optimisation"]
    I --> J["Experimental Evaluation"]
    J --> K["Continuing Model Reliability Research"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style H fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style K fill:#176B55,color:#FFFFFF,stroke:#176B55
```

## 3. Dataset Selection and Preparation

The original research selected two mammographic imaging datasets.

| Dataset | Imaging Format | Experimental Application |
|---|---|---|
| MIAS | PGM | Mammographic abnormality classification and comparative model evaluation |
| INbreast | DICOM | BI-RADS classification and incremental sample-size experiments |
| Combined MIAS and INbreast | PGM and DICOM | Exploratory VGG16 feature extraction and stacked ensemble development |

Dataset selection considered:

- Image quality and resolution.
- Availability of associated annotations.
- Diversity of imaging characteristics.
- Suitability for supervised learning.
- Relevance to mammographic image analysis.
- Dataset access and research governance requirements.

Other mammographic datasets, including DDSM and CBIS-DDSM, were considered during the initial research scoping process.

Further information concerning dataset provenance and access conditions is available in the [Data Availability](DATA_AVAILABILITY.md) document.

## 4. MIAS Pilot Study

### 4.1 Data Preparation and Annotation Processing

The original MIAS implementation processed mammographic images and associated annotations using Python.

The extracted annotation information included:

- Image identifiers.
- Breast tissue categories.
- Mammographic abnormality categories.
- Available severity annotations.
- Available lesion coordinates.
- Available lesion radii.

The experimental classification target was derived from mammographic abnormality categories.

### 4.2 Classification Categories

| Category | Description |
|---|---|
| ARCH | Architectural distortion |
| ASYM | Asymmetry |
| CALC | Calcification |
| CIRC | Circumscribed masses |
| MISC | Miscellaneous abnormalities |
| NORM | Normal |
| SPIC | Spiculated masses |

The implementation loaded 330 image-label entries across seven categories. These represent loaded observations rather than a verified count of independent patients.

### 4.3 Image Preprocessing

```mermaid
flowchart LR
    A["PGM Image"] --> B["Grayscale Conversion"]
    B --> C["64 × 64 Resizing"]
    C --> D["NumPy Array"]
    D --> E1["Flattening: 4,096 Features"]
    D --> E2["Normalisation: CNN Input"]
    E1 --> F1["Classical ML Models"]
    E2 --> F2["CNN Model"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style F1 fill:#176B55,color:#FFFFFF,stroke:#176B55
    style F2 fill:#176B55,color:#FFFFFF,stroke:#176B55
```

The preprocessing workflow incorporated:

- Image loading using Pillow.
- Grayscale conversion.
- Resizing to 64 × 64 pixels.
- Conversion to numerical arrays.
- Categorical label encoding.
- Flattening for conventional machine learning classifiers.
- Feature standardisation.
- Pixel normalisation for convolutional neural networks.

### 4.4 Experimental Sampling and Partitioning

The initial investigation used stratified sampling of approximately 30% of the loaded image-label entries.

| Experimental Partition | Observations |
|---|---:|
| Initial sample | 99 |
| Training subset | 79 |
| Testing subset | 20 |

Selected models were subsequently evaluated using the full loaded dataset with a stratified 80:20 train-test split.

The original experiments used a random seed of 42 for the principal sampling and partitioning operations.

### 4.5 Classical Machine Learning Models

| Algorithm | Experimental Role |
|---|---|
| Random Forest | Bagging-based ensemble classification |
| XGBoost | Gradient-boosted tree classification |
| Support Vector Machine | Kernel-based discriminative learning |
| K-Nearest Neighbours | Distance-based classification |
| Decision Tree | Tree-based classification |
| Gaussian Naive Bayes | Probabilistic classification |
| Logistic Regression | Linear classification |

The comparative framework supported investigation of model performance and selection of promising algorithms for further experimentation.

### 4.6 Convolutional Neural Network Architecture

A custom CNN was implemented to investigate hierarchical spatial feature learning directly from mammographic images.

```mermaid
flowchart TD
    A["Input: 64 × 64 × 1"] --> B["Conv2D: 32 Filters, ReLU"]
    B --> C["Max Pooling & Dropout"]
    C --> D["Conv2D: 64 Filters, ReLU"]
    D --> E["Max Pooling & Dropout"]
    E --> F["Conv2D: 128 Filters, ReLU"]
    F --> G["Max Pooling & Dropout"]
    G --> H["Flatten"]
    H --> I["Dense: 128 Units, ReLU"]
    I --> J["Dropout"]
    J --> K["Softmax: Seven Categories"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style K fill:#176B55,color:#FFFFFF,stroke:#176B55
```

#### CNN Experimental Configuration

| Parameter | Configuration |
|---|---|
| Input dimensions | 64 × 64 × 1 |
| Convolutional filters | 32, 64, 128 |
| Convolutional kernel | 3 × 3 |
| Hidden activation | ReLU |
| Pooling | Max pooling |
| Convolutional dropout | 0.25 |
| Fully connected layer | 128 units |
| Dense-layer dropout | 0.50 |
| Output activation | Softmax |
| Optimiser | Adam |
| Loss function | Categorical cross-entropy |
| Batch size | 32 |
| Maximum epochs | 50 |
| Training callbacks | Early stopping and learning-rate scheduling |

This configuration represents the optimised historical MIAS CNN experiment.

### 4.7 Data Augmentation and Class Imbalance

The CNN experiments explored geometric image transformations.

| Augmentation | Configuration |
|---|---|
| Rotation | Up to 20 degrees |
| Width shift | 0.20 |
| Height shift | 0.20 |
| Shear | 0.20 |
| Zoom | 0.20 |
| Horizontal flipping | Enabled |
| Fill mode | Nearest |

Additional experiments investigated random oversampling to address differences in class representation.

## 5. INbreast Pilot Study

### 5.1 DICOM Image Processing

The INbreast implementation extended the investigation to full-field digital mammography.

The processing workflow incorporated:

- DICOM image loading using Pydicom.
- Pixel-array extraction.
- Image normalisation.
- Image resizing using OpenCV.
- BI-RADS annotation processing.
- Categorical label encoding.
- Numerical feature conversion.

### 5.2 Image Preprocessing Architecture

```mermaid
flowchart LR
    A["INbreast DICOM"] --> B["Pixel-Array Extraction"]
    B --> C["Image Normalisation"]
    C --> D["224 × 224 Resizing"]
    D --> E["Feature Representation"]
    E --> F1["Classical ML"]
    E --> F2["CNN"]
    F1 --> G["BI-RADS Classification"]
    F2 --> G

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style G fill:#176B55,color:#FFFFFF,stroke:#176B55
```

### 5.3 Incremental Experimental Design

The INbreast investigation explored model performance across increasing experimental sample sizes.

| Experimental Stage | Target Sample Size |
|---|---:|
| Initial model comparison | 100 |
| Extended model comparison | 200 |
| Further model development | 300 |
| Expanded CNN investigation | 400 |

The experiments generally incorporated a 70:30 train-test partition.

### 5.4 Class Imbalance Handling

Selected INbreast experiments incorporated Synthetic Minority Over-sampling Technique (SMOTE) within training data where applicable.

The methodology explored whether improved representation of minority categories could support classification performance.

Feature scaling in these experiments was fitted using the training partition and applied to the corresponding evaluation partition.

### 5.5 Comparative Model Evaluation

Classical machine learning and CNN experiments investigated performance using:

- Accuracy.
- Precision.
- Recall.
- Weighted F1-score.
- Classification reports.
- Confusion matrices.

## 6. VGG16 Transfer Learning

### 6.1 Feature Extraction Strategy

ImageNet-pretrained VGG16 was employed as a convolutional feature extractor.

The original classification head was excluded, enabling the extraction of deep visual representations for subsequent classical machine learning experiments.

```mermaid
flowchart TD
    A["Mammographic Image"] --> B["Image Normalisation"]
    B --> C["Resize: 224 × 224"]
    C --> D["Three-Channel Conversion"]
    D --> E["VGG16 Preprocessing"]
    E --> F["ImageNet-Pretrained VGG16"]
    F --> G["Feature Map: 7 × 7 × 512"]
    G --> H["Flattened Representation"]
    H --> I["25,088-Dimensional Feature Vector"]

    style F fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style I fill:#176B55,color:#FFFFFF,stroke:#176B55
```

### 6.2 Feature Extraction Configuration

| Architecture Component | Configuration |
|---|---|
| Network | VGG16 |
| Pretrained weights | ImageNet |
| Input dimensions | 224 × 224 × 3 |
| Classification head | Excluded |
| Feature extraction | Convolutional backbone |
| Output feature map | 7 × 7 × 512 |
| Flattened feature dimensions | 25,088 |

This hybrid modelling approach investigated the combination of deep visual representations with conventional machine learning classifiers.

## 7. Stacked Ensemble Architecture

### 7.1 Model Integration

The final historical ensemble combined:

- Random Forest.
- XGBoost.
- Support Vector Machine.

Logistic Regression served as the meta-classifier, integrating predictions from the base learners.

```mermaid
flowchart TD
    A["VGG16 Feature Representation"] --> B1["Random Forest"]
    A --> B2["XGBoost"]
    A --> B3["Support Vector Machine"]
    B1 --> C["Base-Model Predictions"]
    B2 --> C
    B3 --> C
    C --> D["Logistic Regression Meta-Learner"]
    D --> E["Dataset-Origin Classification"]
    E --> F["Experimental Evaluation"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style D fill:#176B55,color:#FFFFFF,stroke:#176B55
    style F fill:#176B55,color:#FFFFFF,stroke:#176B55
```

The original combined-dataset experiment assigned target labels according to image source, distinguishing MIAS from INbreast.

This exploratory task investigated the feasibility of the implemented ensemble architecture and is distinguished from pathology-based breast cancer classification.

### 7.2 Stacking Strategy

Stacking was implemented using Scikit-learn's StackingClassifier.

The architecture incorporated:

- Complementary base estimators.
- Cross-validated base-model predictions.
- Logistic Regression meta-learning.
- Hyperparameter optimisation.
- Hold-out performance assessment.

The final historical experiment incorporated five-fold cross-validation within the stacking architecture.

## 8. Hyperparameter Optimisation

GridSearchCV was used to investigate alternative model configurations and identify suitable ensemble parameters.

### 8.1 Historical Hyperparameter Search Space

| Model | Parameter | Search Values |
|---|---|---|
| Random Forest | Number of estimators | 50, 100, 200 |
| Random Forest | Maximum depth | None, 10, 20 |
| XGBoost | Number of estimators | 50, 100 |
| XGBoost | Learning rate | 0.01, 0.1, 0.2 |
| XGBoost | Maximum depth | 3, 5, 7 |
| SVM | Regularisation C | 0.1, 1, 10 |
| SVM | Kernel | Linear, RBF |
| Logistic Regression | Regularisation C | 0.1, 1, 10 |

The final grid search used five-fold StratifiedKFold cross-validation and accuracy-based scoring.

### 8.2 Recorded Optimised Parameters

| Model | Parameter | Recorded Configuration |
|---|---|---|
| Random Forest | Number of estimators | 100 |
| Random Forest | Maximum depth | None |
| XGBoost | Number of estimators | 50 |
| XGBoost | Learning rate | 0.1 |
| XGBoost | Maximum depth | 3 |
| SVM | Regularisation C | 0.1 |
| SVM | Kernel | Linear |
| Logistic Regression | Regularisation C | 10 |

These configurations are extracted from the saved historical ensemble implementation and are specific to that experiment.

## 9. Experimental Evaluation Framework

| Evaluation Metric | Research Purpose |
|---|---|
| Accuracy | Overall classification performance |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of positive observations correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Examination of classification behaviour and errors |
| ROC-AUC | Discriminative performance across classification thresholds |
| Precision-Recall Analysis | Assessment of precision-recall trade-offs |
| Cross-Validation | Evaluation across multiple data partitions |
| SHAP | Investigation of feature contributions |

Multiclass ROC and precision-recall analyses were explored using class-specific evaluations.

The numerical findings are documented separately in the [Experimental Results](RESULTS.md) document.

## 10. Explainable Artificial Intelligence

SHAP was investigated to support interpretation of tree-based machine learning models.

The original implementation explored feature attribution for Random Forest and XGBoost.

This work provided a foundation for continuing research into:

- Model transparency.
- Feature contribution analysis.
- Interpretation consistency.
- Predictive uncertainty.
- Explanation reliability in medical imaging applications.

## 11. Methodological Considerations

The historical experiments provide practical foundations for further investigation into reliable machine learning.

Retrospective examination identified important areas for methodological development:

- Consistent pathology-based outcome definitions.
- Separation of original images and related augmented observations.
- Patient-level grouping across development and evaluation partitions.
- Training-only preprocessing, augmentation and resampling.
- Verification of pretrained network input conventions.
- Larger and independently defined evaluation cohorts.
- Cross-dataset model generalisation.

Selected historical experiments applied preprocessing, augmentation or resampling before data partitioning. Patient-level grouping was not consistently enforced across the original experimental configurations.

The public implementation addresses selected methodological considerations using explicit group-aware splitting, training-only scaling and held-out prediction checks. Authorised pathology-based and external validation remain future work.

Further discussion is provided in [Research Scope, Methodological Considerations & Future Directions](LIMITATIONS.md).

## 12. Independent Research Extension

### Leakage-Aware and Reliability-Focused Biomedical AI

The public research extension implements selected components of the framework below using synthetic data and artificial fixtures. The diagram represents the broader future authorised clinical research programme, not a fully executed clinical pipeline.

```mermaid
flowchart TD
    A["Authorised Mammographic Data"] --> B["Data Audit & Label Harmonisation"]
    B --> C["Patient-Level Partitioning"]
    C --> D["Training-Only Preprocessing"]
    D --> E["Classical & Deep Feature Engineering"]
    E --> F["Group-Aware Cross-Validation"]
    F --> G["Model Selection & Optimisation"]
    G --> H["Probability Calibration"]
    H --> I["Independent External Evaluation"]
    I --> J["Uncertainty & Explainability"]
    J --> K["Statistical Evaluation & Error Analysis"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style C fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style H fill:#176B55,color:#FFFFFF,stroke:#176B55
    style K fill:#176B55,color:#FFFFFF,stroke:#176B55
```

The broader research programme includes:

- Intensity-based and statistical image descriptors.
- Grey-Level Co-occurrence Matrix (GLCM) texture features.
- Local Binary Patterns (LBP).
- Histogram of Oriented Gradients (HOG).
- Dimensionality reduction.
- Conventional machine learning benchmarks.
- Voting and stacked ensembles.
- Patient-level model evaluation.
- Probability calibration.
- Brier score analysis.
- Reliability diagrams.
- Predictive uncertainty.
- Independent cross-dataset evaluation.
- Explainable AI and systematic error analysis.

## Implemented public evaluation protocols

- **Notebooks 01–03:** artificial fixtures exercise annotation parsing, grouping, image conditioning, feature dimensions and archive integrity. Actual authorised image experiments and VGG16 inference are not part of the default execution.
- **Notebooks 04–05:** identical standalone synthetic reference protocol, 160 groups × 3 observations, 12 features, seed 42. Four outer group folds provide held-out evaluation, and three inner group folds generate meta-features. Random Forest supplies probabilities; SVM supplies decision scores and hard predictions. Logistic Regression learns from inner out-of-fold features. The optional XGBoost base learner is disabled by default. Notebook 05 adds grouped bootstrap percentiles for fixed out-of-fold accuracy predictions, which do not capture full training variability.
- **Notebook 06:** separate modular synthetic generator with 160 groups × 3 observations, 12 features, positive fraction 0.35 and seed 42. Four outer grouped folds hold out evaluation groups. Within the outer development fold, a class-feasible inner grouped partition is reserved for calibration; the remaining groups train the estimator. Sigmoid calibration fits Logistic Regression to clipped log-odds of baseline probabilities, and isotonic regression fits a monotonic probability mapping. All three methods are evaluated on the same held-out observations. The stack itself uses three inner group folds. ECE uses ten equal-width positive-probability bins; notebook 05 instead assesses confidence versus correctness, so its ECE is not the same metric.
- **Automated tests:** verify group separation, training-only scaling, nested prediction coverage, probability validity, ECE boundary cases, reliability plotting and deterministic synthetic generation.

The actual imaging experiments, independent clinical validation, selective prediction and additional explainability experiments remain distinct future work. See [notebook guide](../notebooks/README.md) and [results](RESULTS.md).

## 13. Reproducibility and Software Engineering

The public implementation incorporates the following software engineering practices, with optional real-data paths subject to separate verification:

- Configurable dataset paths.
- Clearly documented dependencies.
- Reusable preprocessing functions.
- Modular feature extraction utilities.
- Structured model configurations.
- Deterministic experimental seeds where supported.
- Group-aware validation procedures.
- Independent evaluation scripts.
- Data integrity checks.
- Automated leakage-prevention tests.
- Version-controlled research documentation.

The historical methodology is documented from the recovered implementation notebooks and has not been independently reproduced. The pinned Linux CI environment passed 20 tests and 3 subtests; a separate Python 3.12.16 audit executed the six default notebook code paths and reran the 20 tests. See the [notebook guide](../notebooks/README.md) for the scope.

## 14. Research Ethics and Data Governance

The research recognises the importance of responsible medical image analysis, patient privacy and appropriate data governance.

The public repository excludes:

- Restricted mammographic images.
- Identifiable patient information.
- Confidential clinical records.
- Unauthorised dataset annotations.
- Proprietary commercial research materials.

Public implementation materials will be released subject to applicable licences, institutional requirements and intellectual property permissions.

Further information is available in [Data Availability, Research Ethics & Reproducibility](DATA_AVAILABILITY.md).

This project is intended for academic and technical research. It is not a clinically validated diagnostic system.

## 15. Research Provenance

This methodology is documented from the original academic research materials:

1. MIAS Research and Development implementation notebook.
2. INbreast Research and Development implementation notebook.
3. Ensemble method implementation notebook.
4. Final Research and Development project report submitted at Edge Hill University.

The documentation distinguishes historical research implementation from subsequent methodological developments and proposed independent experiments.

---

## Author

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

**Machine Learning & Reinforcement Learning Research Engineer | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Biomedical AI Research Portfolio](https://github.com/Okeyagujiobi/biomedical-ai-portfolio)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)

---

[Project Overview](../README.md) | **Methodology** | [Results](RESULTS.md) | [Research Considerations](LIMITATIONS.md) | [Data Availability](DATA_AVAILABILITY.md)
