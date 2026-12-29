# Synthetic Research Data

**Biomedical AI & Machine Learning Reliability**  
**Author:** Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

The public repository includes an independently implemented [synthetic data generator](../../src/synthetic_data.py), not a clinical dataset. The default public experiments generate their inputs in memory; no CSV is required.

## Reproduce the modular calibration dataset

From the breast cancer project directory, after installing the dependencies:

```bash
python -m src.synthetic_data --groups 160 --samples-per-group 3 --features 12 --positive-fraction 0.35 --measurement-noise 0.35 --seed 42 --output data/synthetic/simulated_grouped_features.csv
```

The command creates 480 observations in 160 simulated groups with 12 abstract numerical features. The independently generated target is constant within each simulated group. The [calibration notebook](../../notebooks/06_probability_calibration.ipynb) generates the same configuration directly in memory; the separate notebook 04–05 reference protocol uses its own simulation.

## Data schema and use

- `sample_id`: unique simulated observation identifier.
- `group_id`: simulated grouping identifier.
- `feature_01` through `feature_12`: numerical features (the feature count is configurable).
- `target`: simulated binary outcome.

The generator supports configurable sample counts, class fraction, measurement variability and random seeds. Identifiers and targets are excluded from model inputs by `prepare_model_inputs`. The grouped experiments evaluate data separation, nested prediction coverage, probability reliability and calibration. The automated tests verify deterministic generation.

No original patient records, mammograms, restricted clinical annotations or confidential commercial data are used. The features are abstract statistical variables, not clinical measurements; simulated class fractions are not estimates of clinical prevalence. Results do not establish breast cancer diagnostic performance. Only independently generated and reviewed synthetic CSVs should ever be published here.

[Data directory](../README.md) | [Project overview](../../README.md) | [Data availability](../../docs/DATA_AVAILABILITY.md)
