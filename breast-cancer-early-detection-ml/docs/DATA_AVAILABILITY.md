
# Data Availability, Research Ethics & Reproducibility

### Early Detection of Breast Cancer Using Machine Learning

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

Edge Hill University, United Kingdom  
MSc Data Science and Artificial Intelligence (Distinction)

---

[Project Overview](../README.md) | [Methodology](METHODOLOGY.md) | [Results](RESULTS.md) | [Research Considerations](LIMITATIONS.md) | **Data Availability**

---

## 1. Research Data Overview

The original MSc research investigated classical machine learning, deep learning, transfer learning and stacked ensemble modelling using established mammographic imaging research datasets.

This document outlines dataset provenance, research data availability, responsible data governance and the approach to reproducible public implementation.

The portfolio communicates the underlying research methodology and experimental findings without redistributing restricted medical imaging resources.

## 2. Dataset Provenance

| Dataset | Imaging Format | Experimental Application |
|---|---|---|
| MIAS | PGM | Mammographic abnormality classification and comparative machine learning experiments |
| INbreast | DICOM | BI-RADS classification, incremental sample-size experiments and CNN development |
| Combined MIAS and INbreast Subsets | PGM and DICOM | VGG16 feature extraction and exploratory stacked ensemble modelling |

DDSM and CBIS-DDSM were considered during the broader research scoping process and are distinguished from the datasets used in the documented experimental implementation.

### 2.1 MIAS

The Mammographic Image Analysis Society dataset supported investigations into:

- Mammographic image preprocessing.
- Abnormality category classification.
- Classical machine learning algorithms.
- Convolutional neural network development.
- Class imbalance and resampling strategies.
- Comparative performance evaluation.

### 2.2 INbreast

The INbreast dataset supported investigations into:

- DICOM medical image processing.
- BI-RADS annotation processing.
- Image normalisation and feature extraction.
- Incremental sample-size evaluation.
- Classical machine learning and deep learning.
- Transfer learning and ensemble modelling.

### 2.3 Combined-Dataset Experiments

Selected images from MIAS and INbreast were used to investigate VGG16 feature extraction and stacked ensemble architecture.

The exploratory combined-dataset implementation used dataset-origin labels. Its recorded outcomes relate to that classification objective rather than independently validated pathology-based breast cancer diagnosis.

Further technical information is available in the [Research Methodology](METHODOLOGY.md) and [Experimental Results](RESULTS.md) documents.

## 3. Data Availability Statement

The original mammographic imaging datasets are not redistributed through this public repository.

Access to these datasets remains subject to the applicable provider requirements, dataset licences, institutional conditions and data-sharing arrangements.

| Research Material | Public Availability |
|---|---|
| Original MIAS images | Not redistributed |
| Original INbreast images | Not redistributed |
| Restricted clinical annotations | Not distributed |
| Identifiable patient information | Excluded |
| Research methodology | Available |
| Historical experimental findings | Available |
| Model architecture documentation | Available |
| Original implementation notebooks | Pending permissions and sanitisation review |
| Independent implementation code | Available in src/ and six public notebooks |
| Authorised or synthetic demonstration data | Synthetic data generated on demand; restricted imaging data not distributed |
| Confidential commercial materials | Excluded |

Researchers seeking access to the original medical imaging datasets should consult the relevant providers and follow their authorised access arrangements.

## 4. Public Implementation Framework

The public implementation distinguishes original research materials from independently shareable technical components.

```mermaid
flowchart TD
    A["Completed MSc Research"] --> B["Research Methodology and Code"]
    A --> C["Original Medical Imaging Data"]
    B --> D["Implementation and Permissions Review"]
    C --> E["Controlled Data Access"]
    D --> F["Sanitised Implementation"]
    D --> G["Model Architecture and Evaluation"]
    F --> H["Authorised or Synthetic Data"]
    G --> I["Public Research Portfolio"]
    H --> I
    E --> J["No Unauthorised Redistribution"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style B fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style C fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style D fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style F fill:#176B55,color:#FFFFFF,stroke:#176B55
    style H fill:#176B55,color:#FFFFFF,stroke:#176B55
    style I fill:#176B55,color:#FFFFFF,stroke:#176B55
    style J fill:#176B55,color:#FFFFFF,stroke:#176B55
```

The public implementation includes reusable utilities, model configurations, evaluation modules and notebooks. The broader research scope includes:

- Medical image preprocessing utilities.
- Classical machine learning configurations.
- Convolutional neural network architectures.
- VGG16 feature extraction pipelines.
- Stacked ensemble implementations.
- Hyperparameter optimisation procedures.
- Model evaluation functions.
- Probability calibration utilities.
- Research visualisations and technical documentation.

All future additions require permissions and disclosure review before publication.

## 5. Research Ethics and Data Governance

The continuing development of this portfolio is guided by:

- Respect for dataset ownership and licensing conditions.
- Responsible handling of biomedical imaging information.
- Protection of identifiable patient information.
- Transparent reporting of experimental methodology.
- Responsible interpretation of research findings.
- Reproducibility within applicable data access conditions.
- Separation of public research and confidential professional engagements.

Original research materials will only be released where appropriate permissions exist.

## 6. Reproducibility Framework

| Component | Reproducibility Strategy |
|---|---|
| Development Environment | Documented Python versions and software dependencies |
| Data Preparation | Defined input structures and preprocessing procedures |
| Feature Extraction | Documented VGG16 and image representation configurations |
| Model Development | Reusable classifier and ensemble implementations |
| Optimisation | Recorded hyperparameter configurations |
| Validation | Clearly defined partitioning and cross-validation protocols |
| Performance Evaluation | Consistent evaluation metrics and reporting procedures |
| Randomness Control | Documented experimental random seeds |
| Model Reliability | Probability calibration and uncertainty assessment |
| Research Provenance | Separation of historical and independent experiments |

The objective is to support transparent and reproducible machine learning research while respecting the access conditions governing original research datasets.

## 7. Authorised and Synthetic Research Demonstrations

The public extension currently uses independently simulated data and artificial image/annotation fixtures for methodological evaluation. Its implemented checks include group-aware evaluation, probability calibration and reproducible generation. Future authorised or synthetic experiments may further investigate:

- Patient-level cross-validation.
- Data leakage prevention.
- Class imbalance handling.
- Out-of-fold probability estimation.
- Probability calibration.
- Brier score analysis.
- Calibration curves.
- Predictive uncertainty.
- Model generalisation.
- Selective prediction.

Synthetic demonstrations are explicitly labelled and distinguished from historical and optional authorised mammographic experiments. The synthetic generator is available at [src/synthetic_data.py](../src/synthetic_data.py); see [synthetic data guide](../data/synthetic/README.md) and [notebook guide](../notebooks/README.md).

Their purpose is to demonstrate computational methodology, experimental reliability and evaluation behaviour rather than establish clinical diagnostic effectiveness.

## 8. Repository Data Protection

Before implementation materials are published, they will be reviewed for:

- Embedded mammographic images within notebook outputs.
- Patient identifiers and medical imaging metadata.
- Restricted dataset paths and local directory information.
- Saved feature arrays and derived research data.
- Model checkpoints and stored weights.
- Confidential institutional or commercial information.
- Authentication credentials and access tokens.

Repository exclusion rules will be maintained through the [.gitignore](../../.gitignore) file.

These rules support responsible repository management but do not replace manual review, notebook sanitisation or appropriate data access controls.

## 9. Research Independence and Intellectual Property

This portfolio documents my academic research and independently developed technical investigations in biomedical AI, medical imaging and machine learning reliability.

My professional experience in machine learning and large language model evaluation informs my continuing interest in reproducible experimentation and reliable artificial intelligence systems.

Confidential commercial research, proprietary evaluation frameworks, client-owned deliverables and restricted contractual materials are excluded from this public repository.

Any future software licence applied to independently developed implementation code will not extend to third-party datasets or externally owned intellectual property.

## 10. Responsible Interpretation

The experimental findings presented in this portfolio relate to academic machine learning experiments conducted using specific datasets, model configurations and evaluation procedures.

Historical findings are distinguished from subsequent independent implementations.

The portfolio does not constitute a clinically validated diagnostic system. Practical clinical application would require appropriate independent validation and institutional approval.

## 11. Research Outlook

My continuing research interests focus on developing reliable, interpretable and reproducible artificial intelligence systems for biomedical imaging and complex engineering environments.

By separating restricted research materials from publicly shareable methodology and implementation, this portfolio supports responsible technical investigation, academic collaboration and continued research development.

I welcome collaboration with researchers, engineers, academic institutions and industry teams working in biomedical AI, medical imaging, model reliability and responsible artificial intelligence.

---

## Author

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

**Machine Learning & Reinforcement Learning Research Engineer | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

- MSc Data Science and Artificial Intelligence (Distinction) — Edge Hill University, United Kingdom
- BEng Electrical and Electronic Engineering (Second Class Upper) — Enugu State University of Science and Technology, Nigeria
- COREN-Registered Electrical Engineer
- Professional Member, British Computer Society (MBCS)
- Member, Nigerian Society of Engineers (MNSE)

### Professional & Research Links

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Biomedical AI Research Portfolio](https://github.com/Okeyagujiobi/biomedical-ai-portfolio)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)
- [Email: okey.agujiobi@yahoo.com](mailto:okey.agujiobi@yahoo.com)

---

[Project Overview](../README.md) | [Methodology](METHODOLOGY.md) | [Results](RESULTS.md) | [Research Considerations](LIMITATIONS.md) | **Data Availability**
