
# Research Data Directory

### Early Detection of Breast Cancer Using Machine Learning

**Author:** Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE  
**Institution:** Edge Hill University, United Kingdom

---

[Project Overview](../README.md) | [Methodology](../docs/METHODOLOGY.md) | [Results](../docs/RESULTS.md) | [Research Considerations](../docs/LIMITATIONS.md) | [Data Availability](../docs/DATA_AVAILABILITY.md)

---

## 1. Purpose

This directory defines the local data organisation for the implementation of mammographic image classification, feature extraction, ensemble modelling and machine learning reliability experiments.

Original medical imaging datasets are not redistributed through this repository.

Researchers must obtain authorised access to the relevant datasets before executing experiments that require original mammographic images.

## 2. Dataset Overview

| Dataset | Image Format | Research Application |
|---|---|---|
| MIAS | PGM | Abnormality classification, classical machine learning and CNN experiments |
| INbreast | DICOM | BI-RADS classification and medical image analysis |
| Combined Imaging Subsets | PGM and DICOM | VGG16 feature extraction and exploratory ensemble modelling |
| Synthetic Demonstration Data | CSV or generated arrays | Validation, probability calibration and reliability experiments |

## 3. Proposed Local Directory Structure

The following directory structure provides a standardised arrangement for local experimental execution.

```text
data/
├── README.md
│
├── raw/
│   ├── MIAS/
│   │   ├── images/
│   │   └── annotations/
│   │
│   └── INbreast/
│       ├── images/
│       └── annotations/
│
├── processed/
│   ├── images/
│   ├── features/
│   └── metadata/
│
└── synthetic/
    └── README.md
```

The raw and processed directories are intended for local use and are excluded from Git tracking.

The notebooks expose configurable local paths to accommodate differences in authorised dataset distribution formats.

## 4. MIAS Data Organisation

The MIAS experiments require mammographic images and corresponding annotation records.

The original implementation investigated the following abnormality categories:

| Label | Description |
|---|---|
| ARCH | Architectural distortion |
| ASYM | Asymmetry |
| CALC | Calcification |
| CIRC | Circumscribed masses |
| MISC | Miscellaneous abnormalities |
| NORM | Normal |
| SPIC | Spiculated masses |

Authorised MIAS images should be placed in the local `data/raw/MIAS/images/` directory.

Corresponding annotation records should be placed in `data/raw/MIAS/annotations/`.

The supplied annotation format will be inspected and processed by the dataset preparation utilities.

## 5. INbreast Data Organisation

The INbreast experiments require DICOM mammographic images and corresponding annotation information.

The local directories are intended to contain:

- Authorised DICOM images.
- Image identifiers.
- Available BI-RADS classifications.
- Relevant permitted annotation information.

Images should be placed in `data/raw/INbreast/images/`.

Annotation records should be placed in `data/raw/INbreast/annotations/`.

These materials remain local and must not be uploaded to the public repository without appropriate permissions.

## 6. Proposed Standardised Metadata Schema

The extended implementation will investigate a consistent metadata representation to support preprocessing, model development and group-aware validation.

| Field | Description |
|---|---|
| sample_id | Unique experimental observation identifier |
| image_id | Original image identifier |
| patient_group_id | Permitted pseudonymous grouping identifier, where available |
| dataset | Source imaging dataset |
| image_path | Configurable local image location |
| abnormality_label | Recorded abnormality category, where available |
| birads_label | Recorded BI-RADS classification, where available |
| pathology_label | Confirmed pathology label, where available |
| original_image_id | Identifier linking augmented observations to their original image |

These fields represent a proposed harmonised schema rather than a claim that every original dataset contains all listed variables.

Unavailable patient or pathology information will not be fabricated.

## 7. Data Processing Workflow

```mermaid
flowchart TD
    A["Authorised Local Dataset"] --> B["Image and Annotation Verification"]
    B --> C["Metadata Preparation"]
    C --> D["Outcome Definition"]
    D --> E["Patient or Original-Image Grouping"]
    E --> F["Training and Evaluation Partitioning"]
    F --> G["Training-Only Transformations"]
    G --> H["Feature Extraction and Model Development"]
    F --> I["Independent Evaluation Data"]
    H --> J["Model Evaluation"]
    I --> J
    J --> K["Reliability and Generalisation Assessment"]

    style A fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style E fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style F fill:#153B5B,color:#FFFFFF,stroke:#153B5B
    style J fill:#176B55,color:#FFFFFF,stroke:#176B55
    style K fill:#176B55,color:#FFFFFF,stroke:#176B55
```

This proposed workflow extends the historical implementation through explicit outcome definitions, group-aware partitioning and stronger separation of development and evaluation data.

## 8. Synthetic Data Demonstrations

Independently generated synthetic data are used by the public notebooks and tests to demonstrate:

- Group-aware cross-validation.
- Training and testing separation.
- Class imbalance handling.
- Out-of-fold probability estimation.
- Sigmoid and isotonic calibration.
- Brier score calculation.
- Reliability curve generation.
- Expected Calibration Error.
- Predictive uncertainty and selective prediction.

Public synthetic demonstrations are documented and do not contain original patient records or restricted medical images. See the [synthetic data guide](synthetic/README.md). Selective prediction remains a future research direction.

Synthetic demonstrations are intended for methodological evaluation rather than clinical diagnostic validation.

## 9. Data Protection

The repository-level [.gitignore](../../.gitignore) excludes designated raw and processed data directories, medical imaging formats, materials within the excluded raw and processed directories, archived datasets and other potentially restricted research materials.

Before publishing implementation notebooks or experimental outputs, materials will be reviewed for:

- Embedded medical imaging data.
- Patient-identifiable information.
- Restricted annotations.
- Private file paths.
- Confidential metadata.
- Proprietary research materials.

Git exclusions complement but do not replace appropriate data access controls and manual review.

## 10. Reproducibility

The project incorporates the following features, with optional clinical-data execution subject to separate validation:

- Configurable dataset paths.
- Dataset integrity checks.
- Image and annotation validation.
- Reusable preprocessing functions.
- Documented experimental seeds.
- Group-aware validation procedures.
- Reproducible evaluation configurations.
- Automated tests for data separation.

The project dependencies are documented in [requirements.txt](../requirements.txt).

For further information regarding dataset provenance, access conditions and research ethics, refer to [Data Availability](../docs/DATA_AVAILABILITY.md).

---

## Author

**Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE**

Machine Learning & Reinforcement Learning Research Engineer | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging

- [GitHub Profile](https://github.com/Okeyagujiobi)
- [Personal Website](https://okeyagujiobi.github.io/)
- [LinkedIn Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)

---

[Project Overview](../README.md) | [Methodology](../docs/METHODOLOGY.md) | [Results](../docs/RESULTS.md) | [Research Considerations](../docs/LIMITATIONS.md) | [Data Availability](../docs/DATA_AVAILABILITY.md)
