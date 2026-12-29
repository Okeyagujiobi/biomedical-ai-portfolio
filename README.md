# Biomedical AI Research Portfolio

[![Biomedical AI - Automated Tests](https://github.com/Okeyagujiobi/biomedical-ai-portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/Okeyagujiobi/biomedical-ai-portfolio/actions/workflows/tests.yml)

### Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

**Machine Learning & Reinforcement Learning Research Engineer [Contract] | Electrical & Electronic Engineer | Biomedical AI & Medical Imaging**

## 👨‍💻 Research Overview

This portfolio documents my academic research, technical projects and continuing investigations into biomedical artificial intelligence, medical image analysis and machine learning model reliability.

I hold an MSc in Data Science and Artificial Intelligence (Distinction) from Edge Hill University, UK, and a BEng in Electrical and Electronic Engineering (Second Class Upper).

Currently contracted with Mercor as a Machine Learning and Reinforcement Learning Research Engineer, following an earlier engagement as a Senior Writer, I contribute to machine learning experimentation, technical reasoning benchmarks, large language model (LLM) evaluation and model reliability assessment.

Informed by my engineering background, over a decade of multidisciplinary engineering project leadership experience and practical exposure to UK healthcare environments, my research interests focus on developing reliable, interpretable and reproducible AI systems for healthcare and medical imaging applications.

## 🎓 Featured Academic Research

### [Early Detection of Breast Cancer Using Machine Learning](breast-cancer-early-detection-ml/README.md)

**MSc Dissertation — Edge Hill University, United Kingdom**

My MSc research investigated classical machine learning, deep learning and ensemble modelling for mammographic image classification in the context of breast cancer detection. The documented experiments used MIAS and INbreast; their distinct abnormality, BI-RADS and dataset-origin targets must not be interpreted as independently validated malignancy diagnosis.

- **Modelling Pipeline:** Medical image preprocessing, feature extraction, convolutional neural networks (CNNs), VGG16 transfer learning, classical machine learning algorithms (Random Forest, XGBoost, Support Vector Machine and Logistic Regression) and stacked ensemble models.

- **Evaluation Metrics:** Comparative assessment of predictive performance using Accuracy, Precision, Recall, F1-score and ROC-AUC.

- **Continuing Research Directions:** Extending beyond classification accuracy to investigate patient-level and group-aware cross-validation, data leakage prevention, probability calibration, model generalisation, uncertainty estimation and explainable AI (XAI) for reliable clinical decision support.

This research forms the foundation of my continuing interest in biomedical AI, medical image analysis and machine learning model reliability.

### Published research engineering extension

The public project contains six research notebooks, reusable Python modules, independent synthetic data generation and a group-aware evaluation framework.

- **[Group-aware stacked ensemble](breast-cancer-early-detection-ml/notebooks/04_stacked_ensemble.ipynb)** — nested out-of-fold development and held-out evaluation.
- **[Model evaluation](breast-cancer-early-detection-ml/notebooks/05_model_evaluation.ipynb)** — discrimination, probability error and group-bootstrap uncertainty estimates.
- **[Probability calibration](breast-cancer-early-detection-ml/notebooks/06_probability_calibration.ipynb)** — separate fitting, calibration and evaluation groups; comparison of sigmoid and isotonic methods.
- **[Automated tests](breast-cancer-early-detection-ml/tests/)** — 20 tests and 3 subtests passed without reported test warnings in the pinned Python 3.11 Linux CI environment (workflow #8; 29 December 2026). The dependency check reported no broken requirements.

The synthetic benchmarks use 480 observations from 160 simulated groups. They investigate methodology, not clinical diagnostic accuracy. See the [research results](breast-cancer-early-detection-ml/docs/RESULTS.md) and [limitations](breast-cancer-early-detection-ml/docs/LIMITATIONS.md) for interpretation.

## 📁 Research Project Roadmap

| Project | Research Focus | Status |
|---|---|---|
| Early Detection of Breast Cancer Using Machine Learning | Mammographic image classification and ensemble modelling | MSc research completed; public documentation and implementation extension published |
| Model Reliability & Probability Calibration | Calibration curves, Brier score and predictive confidence | Synthetic benchmark and calibration notebook published |
| Patient-Level Cross-Validation | Group-aware validation and data leakage prevention | Group-aware validation implemented and tested on synthetic data |
| Explainable AI for Medical Imaging | Model transparency and interpretation | Future research |
| AI-Supported Skill Acquisition | Applied AI and educational performance analysis | Conference research; public documentation pending |
| Vision Transformers for Medical Imaging | Transformer-based image analysis | Future research |
| Multimodal Biomedical AI | Integration of imaging and clinical information | Future research |

## 🔬 Research Interests

- Biomedical Artificial Intelligence & Clinical Decision Support Systems
- Medical Imaging & Computer Vision
- Vision Transformers & Multimodal Learning
- Machine Learning, Deep Learning & Reinforcement Learning
- Model Reliability, Probability Calibration & Uncertainty Quantification
- Explainable Artificial Intelligence (XAI) & Causal Inference in Healthcare
- Large Language Model (LLM) Evaluation

## 🛠️ Technical Skills, Tools & Methods

| Area | Tools & Methodologies |
|---|---|
| Programming & Data Analysis | Python, NumPy, Pandas |
| Machine Learning | Scikit-learn, Random Forest, XGBoost, Support Vector Machines, Logistic Regression, Ensemble Modelling |
| Deep Learning & Computer Vision | TensorFlow/Keras, CNNs, VGG16 Transfer Learning, Medical Image Preprocessing, Feature Extraction |
| Model Evaluation & Reliability | Group-Aware Cross-Validation, Probability Calibration, Calibration Curves, Brier Score, ROC-AUC |
| Development & Visualisation | Jupyter Notebook, Google Colab, Matplotlib, Seaborn, GitHub, GitHub Actions, pytest |
| Engineering & Leadership | Electrical and Electronic Systems, Multidisciplinary Project Management, Technical Coordination |

## 🏥 Healthcare Context & Responsible AI

Practical exposure to UK healthcare environments has shaped my interest in developing AI systems that account for:

- Patient safety and diagnostic uncertainty
- Clinical workflow requirements
- Model interpretability and reliability
- Data privacy and governance
- Research reproducibility
- Responsible implementation of artificial intelligence

> **Disclaimer:** The research presented in this portfolio is intended for academic and technical investigation. It does not constitute a clinically validated diagnostic system or a substitute for professional medical judgement.

## 🔒 Data Availability & Research Ethics

- This public repository does not distribute restricted medical imaging datasets, identifiable patient information or confidential clinical records.
- Access to original research datasets remains subject to the applicable dataset licences, institutional requirements and data-sharing conditions.
- Public demonstrations use artificial fixtures or independently generated synthetic data by default; authorised medical-data experiments remain local.
- Confidential commercial research, proprietary materials and client-owned deliverables are excluded from this portfolio.

## 📜 Academic & Professional Credentials

- **MSc Data Science and Artificial Intelligence (Distinction)** — Edge Hill University, United Kingdom
- **BEng Electrical and Electronic Engineering (Second Class Upper)** — Enugu State University of Science and Technology, Nigeria
- **COREN-Registered Electrical Engineer**
- **Professional Member, British Computer Society (MBCS)** — [Professional Membership Pin](https://bcs.digitalmembership.co.uk/resources/img/pin-professional.jpg)
- **Member, Nigerian Society of Engineers (MNSE)**
- **Microsoft Certified: Azure AI Fundamentals (AI-900)** — [Verify Credential](https://www.credly.com/badges/26f486cc-95ce-4ec7-ae1f-e027ae5a0a72/linked_in_profile)
- **BCS Level 5 Accredited Programme: Microsoft AI Fundamentals** — [Verify Digital Badge](https://www.bcs.org/validate-your-digital-badge/?credential=80c234fc-17be-4d55-9eff-1edcc9fd6128)

## 🤝 Research & Professional Collaboration

I welcome collaboration with researchers, engineers, academic institutions and industry teams working in biomedical AI, medical imaging, model reliability and intelligent engineering systems.

I am particularly interested in applied AI research, machine learning engineering, interdisciplinary research collaborations and doctoral (PhD) research opportunities.

## 🔗 Connect With Me

- **Location:** United Kingdom
- **Availability:** Open to opportunities across the UK, Canada and international remote teams
- **LinkedIn:** [Professional Profile](https://www.linkedin.com/in/okey-vitus-agujiobi-msc-beng-mbcs-mnse-a02160b2/)
- **Personal Website:** [Professional & Academic Portfolio](https://okeyagujiobi.github.io/)
- **GitHub:** [Technical & Research Portfolio](https://github.com/Okeyagujiobi)
- **Email:** [okey.agujiobi@yahoo.com](mailto:okey.agujiobi@yahoo.com)
