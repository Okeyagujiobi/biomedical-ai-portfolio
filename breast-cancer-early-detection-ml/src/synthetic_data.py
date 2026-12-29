
"""
Independent Synthetic Research Data Generator

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Model Reliability and Probability Calibration

Description:
    Independently generated synthetic numerical observations
    with simulated patient groups, correlated features,
    controlled class imbalance and measurement variability.

    Supports group-aware validation, ensemble modelling,
    probability calibration and uncertainty experiments.

    No original patient records or medical images are used.

    Intended for methodological and technical research.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. SYNTHETIC DATA GENERATION
# ============================================================

def generate_synthetic_data(
    n_groups=400,
    samples_per_group=3,
    n_features=12,
    positive_fraction=0.35,
    measurement_noise=0.35,
    random_state=42
):
    """
    Generate an independent grouped synthetic dataset.

    Default configuration:
        Simulated patient groups: 400
        Observations per group: 3
        Total observations: 1,200
        Numerical features: 12
        Positive class proportion: 35%

    Parameters:
        n_groups:
            Number of independent simulated patient groups.

        samples_per_group:
            Number of observations associated with each group.

        n_features:
            Number of generated numerical features.

        positive_fraction:
            Requested proportion of positive groups.

        measurement_noise:
            Within-group measurement variability.

        random_state:
            Reproducible random seed.

    Returns:
        Pandas DataFrame containing group identifiers,
        sample identifiers, numerical features and targets.
    """

    # --------------------------------------------------------
    # VALIDATE GENERATION PARAMETERS
    # --------------------------------------------------------

    if (
        n_groups < 2
        or samples_per_group < 1
        or n_features < 2
    ):
        raise ValueError(
            "Require at least two groups, one sample "
            "per group and two numerical features."
        )

    if not 0 < positive_fraction < 1:
        raise ValueError(
            "positive_fraction must lie between zero and one."
        )

    if (
        not np.isfinite(measurement_noise)
        or measurement_noise < 0
    ):
        raise ValueError(
            "measurement_noise must be finite "
            "and non-negative."
        )

    n_positive = int(
        round(n_groups * positive_fraction)
    )

    if not 0 < n_positive < n_groups:
        raise ValueError(
            "The requested class distribution "
            "must contain both classes."
        )

    # --------------------------------------------------------
    # INITIALISE REPRODUCIBLE RANDOM GENERATOR
    # --------------------------------------------------------

    rng = np.random.default_rng(
        random_state
    )

    # --------------------------------------------------------
    # GENERATE LATENT GROUP CHARACTERISTICS
    # --------------------------------------------------------

    latent = rng.normal(
        size=(n_groups, 4)
    )

    # Introduce linear and nonlinear relationships
    # with independently generated uncertainty.

    latent_risk = (

        1.2 * latent[:, 0]

        - 0.8 * latent[:, 1]

        + 0.5 * latent[:, 2] * latent[:, 3]

        + rng.normal(
            scale=0.65,
            size=n_groups
        )
    )

    # --------------------------------------------------------
    # GENERATE GROUP-LEVEL CLASSIFICATION TARGETS
    # --------------------------------------------------------

    target = np.zeros(
        n_groups,
        dtype=int
    )

    target[
        np.argsort(latent_risk)[-n_positive:]
    ] = 1

    # --------------------------------------------------------
    # GENERATE CORRELATED NUMERICAL FEATURES
    # --------------------------------------------------------

    loadings = rng.normal(

        size=(4, n_features)

    ) / np.sqrt(4)

    group_features = latent @ loadings

    group_features += rng.normal(

        scale=0.25,

        size=group_features.shape
    )

    # --------------------------------------------------------
    # CREATE MULTIPLE OBSERVATIONS PER GROUP
    # --------------------------------------------------------

    groups = np.repeat(

        np.arange(n_groups),

        samples_per_group
    )

    measurement = rng.normal(

        scale=measurement_noise,

        size=(len(groups), n_features)
    )

    values = (

        group_features[groups]

        + measurement
    )

    # --------------------------------------------------------
    # CONSTRUCT STRUCTURED DATAFRAME
    # --------------------------------------------------------

    feature_names = [

        f"feature_{i:02d}"

        for i in range(1, n_features + 1)
    ]

    frame = pd.DataFrame(

        values,

        columns=feature_names
    )

    frame.insert(

        0,

        "sample_id",

        [
            f"S{i:06d}"
            for i in range(len(groups))
        ]
    )

    frame.insert(

        0,

        "group_id",

        [
            f"G{i:05d}"
            for i in groups
        ]
    )

    frame["target"] = target[groups]

    # Shuffle observations while preserving group identifiers.

    return frame.sample(

        frac=1,

        random_state=random_state

    ).reset_index(drop=True)


# ============================================================
# 2. PREPARE MACHINE LEARNING INPUTS
# ============================================================

def prepare_model_inputs(frame):
    """
    Separate numerical features, target labels and groups.

    Group identifiers and sample identifiers are deliberately
    excluded from the model input features.

    Returns:
        X:
            Numerical feature matrix.

        y:
            Binary classification target.

        groups:
            Group identifiers for patient-aware evaluation.
    """

    features = [

        column

        for column in frame.columns

        if column.startswith("feature_")
    ]

    if (
        not features
        or not {"target", "group_id"}.issubset(
            frame.columns
        )
    ):
        raise ValueError(
            "Missing feature columns, target "
            "or group identifier."
        )

    return (

        frame[features].to_numpy(
            dtype=float
        ),

        frame["target"].to_numpy(),

        frame["group_id"].to_numpy()
    )


# ============================================================
# 3. EXPORT SYNTHETIC DATASET
# ============================================================

def save_synthetic_csv(frame, output_path):
    """
    Export independently generated synthetic data.

    Existing files will not be overwritten automatically.
    """

    path = Path(output_path)

    if path.suffix.lower() != ".csv":
        raise ValueError(
            "Output must be a CSV file."
        )

    path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    return path


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================

def main():
    """
    Generate a synthetic dataset from the command line.
    """

    parser = argparse.ArgumentParser(

        description=(
            "Generate independent synthetic research data."
        )
    )

    parser.add_argument(
        "--groups",
        type=int,
        default=400
    )

    parser.add_argument(
        "--samples-per-group",
        type=int,
        default=3
    )

    parser.add_argument(
        "--features",
        type=int,
        default=12
    )

    parser.add_argument(
        "--positive-fraction",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--measurement-noise",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(

        "--output",

        type=Path,

        default=Path(
            "data/synthetic/simulated_grouped_features.csv"
        )
    )

    args = parser.parse_args()

    frame = generate_synthetic_data(

        n_groups=args.groups,

        samples_per_group=args.samples_per_group,

        n_features=args.features,

        positive_fraction=args.positive_fraction,

        measurement_noise=args.measurement_noise,

        random_state=args.seed
    )

    path = save_synthetic_csv(

        frame,

        args.output
    )

    print(
        f"Saved {len(frame)} synthetic observations to {path}"
    )

    print(
        f"Distinct groups: {frame['group_id'].nunique()}"
    )

    print(
        f"Positive proportion: {frame['target'].mean():.3f}"
    )


# ============================================================
# 5. SCRIPT EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
