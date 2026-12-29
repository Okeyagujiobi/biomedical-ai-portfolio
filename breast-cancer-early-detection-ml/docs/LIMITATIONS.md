
# Research Scope, Methodological Considerations & Future Directions

### Early Detection of Breast Cancer Using Machine Learning

**Author:** Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE  
**Institution:** Edge Hill University, United Kingdom  
**Research Focus:** Biomedical AI, Medical Imaging & Machine Learning Reliability

---

[Project Overview](../README.md) | [Methodology](METHODOLOGY.md) | [Results](RESULTS.md) | **Research Considerations** | [Data Availability](DATA_AVAILABILITY.md)

---

## 1. Research Context

The original MSc dissertation investigated the application of classical machine learning, convolutional neural networks, transfer learning and ensemble modelling to mammographic image classification.

The research progressed through comparative classifier experiments using MIAS and INbreast, followed by deep feature extraction with VGG16 and the development of a stacked ensemble architecture combining Random Forest, XGBoost and Support Vector Machines with a Logistic Regression meta-classifier.

This progression provided an opportunity to examine different approaches to medical image representation, classification and model optimisation within an academic research environment.

My continuing research builds on this foundation, with particular emphasis on predictive reliability, model generalisation, interpretability and reproducibility.

## 2. Research Contributions

The original investigation brought together several complementary areas of machine learning and medical image analysis.

| Research Area | Contribution |
|---|---|
| Medical Image Processing | Preparation and transformation of mammographic images for computational analysis |
| Comparative Machine Learning | Evaluation of classical classifiers and neural network architectures |
| Transfer Learning | Extraction of deep visual representations using ImageNet-pretrained VGG16 |
| Feature Engineering | Transformation of imaging information into structured numerical representations |
| Ensemble Learning | Integration of complementary classifiers through stacked generalisation |
| Hyperparameter Optimisation | Systematic exploration of model configurations using GridSearchCV |
| Performance Evaluation | Comparative analysis of recorded classification outcomes |

These contributions underpin my subsequent interest in developing more comprehensive evaluation frameworks for biomedical AI.

## 3. Mammographic Dataset Characteristics

MIAS and INbreast represent distinct mammographic imaging resources with differences in acquisition methods, image characteristics and annotation conventions.

The research investigated these datasets through complementary experimental stages:

- MIAS abnormality classification and comparative machine learning experiments.
- INbreast BI-RADS classification and incremental sample-size investigations.
- VGG16-based feature extraction and exploratory combined-dataset ensemble modelling.

Each stage addressed a different aspect of the model development process.

The combined-dataset experiments investigated ensemble behaviour using dataset-origin labels. Their recorded outcomes relate to that experimental classification task rather than independently validated malignancy detection.

An important direction for further research is the development of harmonised classification frameworks using consistent pathology-based outcome definitions across imaging datasets.

## 4. Deep Feature Representation and Ensemble Architecture

A central component of the research was the use of VGG16 as a pretrained convolutional feature extractor.

Mammographic images were transformed into 224 × 224 × 3 inputs, generating 25,088-dimensional feature representations for subsequent machine learning experiments.

The stacked ensemble combined three complementary learning approaches:

- **Random Forest:** Tree-based ensemble classification.
- **XGBoost:** Sequential gradient-boosted learning.
- **Support Vector Machines:** Margin-based classification.

Logistic Regression served as the meta-classifier, combining information from the base learners.

This architecture provides a useful foundation for investigating the relationship between deep visual representations and classical machine learning decision boundaries.

### Continuing Investigations

- Comparison of flattened VGG16 features with global average pooling.
- Dimensionality reduction and feature selection.
- Evaluation of feature representation consistency across imaging datasets.
- Comparison with alternative convolutional architectures.
- Investigation of Vision Transformers for mammographic image analysis.
- Assessment of individual base-learner contributions to ensemble performance.

## 5. Experimental Design and Validation Strategy

The original investigation employed multiple experimental configurations to examine classifier behaviour, sample-size effects, class imbalance and ensemble optimisation.

These exploratory experiments informed model selection and provided direction for subsequent implementation stages.

The public extension implements group-aware partitioning and held-out evaluation on simulated data; its MIAS workflow can fall back to original-image grouping, which is not verified patient grouping. Authorised patient-level and external clinical validation remain future work.

Particular attention will be given to the placement of augmentation, oversampling and preprocessing operations within training partitions to minimise potential information leakage.

These refinements are especially relevant when multiple observations originate from the same patient or original mammographic image.

### Proposed Extended Evaluation Framework

```mermaid
flowchart TD
    A["Mammographic Imaging Data"] --> B["Patient Identification and Label Harmonisation"]
    B --> C["Group-Aware Partitioning"]
    C --> D["Training and Model Development"]
    C --> E["Independent Evaluation Dataset"]
    D --> F["Training-Only Preprocessing and Augmentation"]
    F --> G["VGG16 and Alternative Feature Extractors"]
    G --> H["Classical ML and Ensemble Modelling"]
    H --> I["Cross-Validation and Optimisation"]
    I --> J["Probability Calibration"]
    J --> K["Independent Performance Assessment"]
    E --> K
    K --> L["Model Reliability and Generalisation"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style C fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style H fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style J fill:#176B55,color:#FFFFFF,stroke:#176B55
    style K fill:#176B55,color:#FFFFFF,stroke:#176B55
    style L fill:#176B55,color:#FFFFFF,stroke:#176B55
```

## 6. From Classification Performance to Predictive Reliability

The original MSc experiments focused primarily on comparative classification performance and model development.

My continuing research extends this focus to a broader question:

> How reliably does a machine learning model communicate confidence in its predictions, particularly when evaluated beyond its original development environment?

This distinction is particularly relevant to biomedical AI, where predictive confidence and uncertainty may be as important as classification performance.

| Evaluation Dimension | Continuing Research Focus |
|---|---|
| Discrimination | ROC-AUC, precision-recall analysis and class separation |
| Classification | Accuracy, sensitivity, specificity and F1-score |
| Probability Calibration | Alignment between predicted probabilities and observed outcomes |
| Predictive Uncertainty | Confidence assessment under varying experimental conditions |
| Generalisation | Performance across independent imaging populations |
| Interpretability | Understanding the features influencing model predictions |
| Selective Prediction | Identification of observations requiring further assessment |

### 6.1 Probability Calibration

Notebook 06 compares baseline probabilities with sigmoid and isotonic calibration using disjoint simulated fitting, calibration and evaluation groups. The default benchmark has been executed and reproduced; its findings are reported in [Results](RESULTS.md). It does not establish calibration in a clinical population.

The implemented evaluation incorporates:

- Brier scores.
- Calibration curves and reliability diagrams.
- Expected Calibration Error (ECE).
- ROC-AUC and discrimination performance.
- Comparative assessment of predictive confidence.

The objective is to investigate whether predictive probabilities can be made more informative without materially compromising model discrimination.

### 6.2 Predictive Uncertainty

Further research will investigate how uncertainty estimates can support the identification of predictions for which a model has insufficient confidence.

This includes examining the relationship between predictive confidence, classification errors, dataset characteristics and selective prediction strategies.

Such investigations are relevant to biomedical applications where uncertain predictions may require additional expert assessment.

## 7. Statistical Reliability and Generalisation

The original research involved a series of experiments with different sample sizes and modelling configurations.

The recorded results provide a historical account of model development and comparative experimental behaviour.

Selected ensemble experiments used small exploratory hold-out partitions, with the final combined-dataset implementation evaluating 12 observations derived from an augmented image collection.

These outcomes remain specific to their experimental samples, partitioning arrangements and classification objectives. They have not been independently reproduced.

Future investigations will extend this work through:

- Larger independent evaluation cohorts.
- Repeated patient-grouped cross-validation.
- Nested model selection and hyperparameter optimisation.
- Statistical confidence intervals.
- Comparative evaluation across imaging datasets.
- Sensitivity analysis under different experimental conditions.

These approaches will support a more comprehensive understanding of model stability and generalisation.

## 8. Explainable AI in Mammographic Image Analysis

My interest in explainable artificial intelligence arises from the need to understand how computational models interpret medical imaging information.

In mammography, this includes investigating the relationship between learned image representations and characteristics relevant to breast abnormalities.

Future research will examine:

| Interpretability Method | Research Application |
|---|---|
| Grad-CAM | Visualisation of image regions influencing convolutional neural network predictions |
| SHAP | Assessment of individual feature contributions |
| Feature Importance | Investigation of influential variables within classical machine learning models |
| Integrated Gradients | Analysis of input-level contributions to neural network predictions |
| Spatial Attention | Investigation of regions prioritised by attention-based architectures |
| Explanation Consistency | Comparative assessment of attribution patterns across models and experimental conditions |

The emphasis will be on understanding model behaviour and investigating the relationship between predictive decisions and meaningful imaging characteristics.

Interpretability findings will be considered alongside statistical evaluation and independent validation rather than as standalone evidence of clinical effectiveness.

## 9. Research Continuity

The completed MSc investigation represents the foundation of a broader research programme in biomedical AI and machine learning reliability.

```mermaid
flowchart TD
    A["MSc Research: Breast Cancer Detection"] --> B["Medical Image Analysis and Feature Extraction"]
    B --> C["Classical ML and Deep Learning"]
    C --> D["Stacked Ensemble Modelling"]
    D --> E["Extended Validation Framework"]
    E --> F["Probability Calibration and Uncertainty"]
    E --> G["Explainable AI and Interpretability"]
    F --> H["Reliable Biomedical AI"]
    G --> H
    H --> I["Multimodal and Translational Research"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style D fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style E fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style F fill:#176B55,color:#FFFFFF,stroke:#176B55
    style G fill:#176B55,color:#FFFFFF,stroke:#176B55
    style H fill:#176B55,color:#FFFFFF,stroke:#176B55
    style I fill:#176B55,color:#FFFFFF,stroke:#176B55
```

### Research Development Roadmap

| Research Stream | Focus | Research Status |
|---|---|---|
| Mammographic Image Classification | Classical ML and CNN architectures | Completed MSc research |
| Deep Feature Extraction | VGG16 transfer learning | Completed MSc research |
| Stacked Ensemble Modelling | RF, XGBoost, SVM and Logistic Regression | Completed MSc research |
| Model Reliability | Probability calibration and predictive confidence | Synthetic benchmark implemented and executed |
| Patient-Level Validation | Group-aware experimental evaluation | Synthetic grouping implemented/tested; verified clinical groups and external validation remain future work |
| Uncertainty Quantification | Predictive confidence and selective prediction | Continuing research interest |
| Explainable Biomedical AI | Model transparency and visual attribution | Future research |
| Vision Transformers | Advanced medical image representations | Future research |
| Multimodal Biomedical AI | Integration of imaging and structured information | Future research |
| Translational AI | Clinical workflow integration and independent validation | Long-term research direction |

## 10. Research Reproducibility and Data Governance

The continuing development of this portfolio prioritises transparent experimental documentation and responsible handling of biomedical research materials.

The public implementation incorporates:

- Documented model architectures and experimental configurations.
- Reproducible preprocessing and feature extraction workflows.
- Explicit dataset and classification target definitions.
- Appropriate software dependency management.
- Version-controlled implementation code.
- Clearly defined validation and evaluation protocols.
- Transparent reporting of experimental performance.
- Separation of historical academic findings from subsequent independent research.

Original medical imaging datasets remain subject to their respective access, licensing and institutional requirements.

Public demonstrations will use authorised research materials, appropriately licensed datasets or synthetic data where suitable.

Confidential clinical information, restricted datasets and proprietary commercial research materials are excluded from this portfolio.

### Interpretation of verified software and synthetic experiments

- The 20 passing automated tests cover specified scenarios, not exhaustive code coverage or clinical safety. All six default notebook code paths ran in a separate Python 3.12 audit; the pinned Python 3.11 CI workflow did not execute the full notebooks.
- The authorised MIAS/INbreast/CNN/VGG16 paths and optional XGBoost notebook variants were not exercised in the audit. The artificial VGG16 activation fixtures verify shape and archive handling, not learned features or inference.
- Synthetic groups share generated targets and have correlated observations. Performance depends on the chosen simulation and seed. Equal observation weighting and pooled out-of-fold metrics do not establish patient-level clinical performance.
- The two synthetic reference protocols differ; absolute scores across them are not comparable. Group-bootstrap intervals omit full retraining variability, and calibration metrics depend on binning, sample size and evaluation design.
- Direct dependency pins were verified under Linux/Python 3.11.18. Exact transitive locking and validation across operating systems remain limitations.

## 11. Translational Research Perspective

My background in electrical and electronic engineering, artificial intelligence and practical exposure to UK healthcare environments informs my interest in the relationship between computational performance and real-world implementation.

Beyond developing predictive models, I am interested in the requirements for integrating AI into complex healthcare and engineering environments, including:

- Model reliability and operational consistency.
- Interpretability and transparency.
- Diagnostic uncertainty and predictive confidence.
- Research reproducibility.
- Clinical workflow integration.
- Responsible data governance.
- Human oversight and decision support.

My multidisciplinary engineering background also informs my approach to system-level reliability, structured experimentation and the assessment of technical performance under varying operational conditions.

These considerations connect my interests in biomedical AI with broader applications of reliable and intelligent engineering systems.

The present portfolio documents academic and technical research. Clinical application would require appropriate independent validation and evaluation within the intended healthcare environment.

## 12. Research Outlook

This MSc research established a technical foundation in mammographic image analysis, comparative machine learning, convolutional feature extraction and stacked ensemble modelling.

My continuing research seeks to extend that foundation towards a more comprehensive understanding of model reliability, predictive uncertainty, interpretability and generalisation.

I am particularly interested in interdisciplinary collaboration that brings together machine learning, biomedical imaging, statistics, engineering and clinical domain expertise to advance reliable and reproducible AI-assisted decision support.

The longer-term objective is to investigate artificial intelligence systems that demonstrate not only predictive capability but also transparent behaviour, dependable confidence estimates and robust performance across diverse environments.

---

## Author

### Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

**Machine Learning & Reinforcement Learning Research Engineer | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

- **MSc Data Science and Artificial Intelligence (Distinction)** — Edge Hill University, United Kingdom
- **BEng Electrical and Electronic Engineering (Second Class Upper)** — Enugu State University of Science and Technology, Nigeria
- **COREN-Registered Electrical Engineer**
- **Professional Member, British Computer Society (MBCS)**
- **Member, Nigerian Society of Engineers (MNSE)**
- **Microsoft Certified: Azure AI Fundamentals (AI-900)** — [Verify Credential](https://www.credly.com/badges/26f486cc-95ce-4ec7-ae1f-e027ae5a0a72/linked_in_profile)
- **BCS Level 5 Accredited Programme: Microsoft AI Fundamentals** — [Verify Digital Badge](https://www.bcs.org/validate-your-digital-badge/?credential=80c234fc-17be-4d55-9eff-1edcc9fd6128)

### Professional & Research Links

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Biomedical AI Research Portfolio](https://github.com/Okeyagujiobi/biomedical-ai-portfolio)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)
- [Email: okey.agujiobi@yahoo.com](mailto:okey.agujiobi@yahoo.com)

---

[Project Overview](../README.md) | [Methodology](METHODOLOGY.md) | [Results](RESULTS.md) | **Research Considerations** | [Data Availability](DATA_AVAILABILITY.md)
