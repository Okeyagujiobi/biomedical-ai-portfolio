
"""
Probability Calibration and Model Reliability Module

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Probability Calibration and Model Reliability

Description:
    Independent binary probability calibration framework
    incorporating sigmoid calibration, isotonic regression,
    Brier scores, Expected Calibration Error, log-loss,
    ROC-AUC and reliability diagrams.

    Group-aware partitioning maintains separation between
    model fitting, calibration and independent evaluation.

    Supports classical machine learning estimators and
    the group-aware stacked ensemble implementation.

    Intended for academic and technical research.
"""

import numpy as np
import pandas as pd

from scipy.special import logit

from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.validation import check_X_y

from .ensemble import GroupAwareStackingClassifier


# ============================================================
# 1. PROBABILITY VALIDATION
# ============================================================

def _validate_probabilities(y, p):
    """
    Validate binary outcomes and probability estimates.

    Requirements:
        - Matching one-dimensional arrays.
        - Non-empty observations.
        - Binary targets encoded as 0 and 1.
        - Finite probability values within [0, 1].
    """

    y = np.asarray(y)

    p = np.asarray(
        p,
        dtype=float
    )

    if (
        y.ndim != 1
        or p.ndim != 1
        or len(y) != len(p)
        or len(y) == 0
    ):
        raise ValueError(
            "Require matching non-empty "
            "one-dimensional arrays."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            "Targets must be encoded as 0 and 1."
        )

    if (
        not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError(
            "Probabilities must be finite "
            "and between zero and one."
        )

    return y.astype(int), p


# ============================================================
# 2. EXPECTED CALIBRATION ERROR
# ============================================================

def expected_calibration_error(
    y,
    probabilities,
    n_bins=10
):
    """
    Calculate binary Expected Calibration Error.

    ECE measures the weighted absolute difference
    between the mean predicted positive probability
    and observed positive fraction within probability bins.

    Returns:
        Expected Calibration Error.
    """

    y, p = _validate_probabilities(
        y,
        probabilities
    )

    if (
        not isinstance(n_bins, int)
        or n_bins < 1
    ):
        raise ValueError(
            "n_bins must be a positive integer."
        )

    indices = np.minimum(

        (p * n_bins).astype(int),

        n_bins - 1
    )

    ece = 0.0

    for i in range(n_bins):

        mask = indices == i

        if mask.any():

            bin_weight = mask.mean()

            observed = y[mask].mean()

            predicted = p[mask].mean()

            ece += (

                bin_weight

                * abs(observed - predicted)
            )

    return float(ece)


# ============================================================
# 3. LOG-ODDS TRANSFORMATION
# ============================================================

def _log_odds(p):
    """
    Convert probabilities to numerically stable log-odds.

    Clipping prevents infinite values when probabilities
    are exactly zero or one.
    """

    return logit(

        np.clip(p, 1e-6, 1 - 1e-6)

    ).reshape(-1, 1)


# ============================================================
# 4. POSITIVE CLASS PROBABILITY EXTRACTION
# ============================================================

def _positive_probability(
    estimator,
    X,
    classes
):
    """
    Extract positive-class probability estimates
    from a fitted binary classifier.
    """

    if not hasattr(
        estimator,
        "predict_proba"
    ):
        raise TypeError(
            "A probability-producing estimator is required."
        )

    if not np.array_equal(

        estimator.classes_,

        classes
    ):
        raise ValueError(
            "Unexpected estimator class order."
        )

    return estimator.predict_proba(X)[:, 1]


# ============================================================
# 5. PROBABILISTIC PERFORMANCE METRICS
# ============================================================

def _metrics(
    y,
    p,
    n_bins
):
    """
    Calculate complementary probability reliability
    and discrimination metrics.
    """

    y, p = _validate_probabilities(y, p)

    return {

        "brier_score": brier_score_loss(
            y,
            p
        ),

        "ece": expected_calibration_error(
            y,
            p,
            n_bins
        ),

        "log_loss": log_loss(
            y,
            p,
            labels=[0, 1]
        ),

        "roc_auc": (

            roc_auc_score(y, p)

            if len(np.unique(y)) == 2

            else np.nan
        ),
    }


# ============================================================
# 6. GROUP-AWARE CALIBRATION FRAMEWORK
# ============================================================

def evaluate_grouped_calibration(
    estimator,
    X,
    y,
    groups,
    n_splits=5,
    calibration_splits=3,
    n_bins=10,
    random_state=42
):
    """
    Compare baseline, sigmoid and isotonic probabilities
    using independent group-aware evaluation.

    Each outer evaluation iteration contains:

        1. Model development partition.
        2. Probability calibration partition.
        3. Independent evaluation partition.

    Group identifiers must remain separate across
    all three partitions.

    Returns:
        Positive-class identifier.
        Fold-level calibration metrics.
        Pooled out-of-fold evaluation metrics.
        Observation-level probability predictions.
    """

    X, y = check_X_y(X, y)

    groups = np.asarray(groups)

    classes = np.unique(y)

    # --------------------------------------------------------
    # VALIDATE INPUTS
    # --------------------------------------------------------

    if len(classes) != 2:

        raise ValueError(
            "This calibration framework supports "
            "binary classification."
        )

    if (
        groups.ndim != 1
        or len(groups) != len(y)
        or pd.isna(groups).any()
    ):
        raise ValueError(
            "Supply one non-missing group identifier "
            "per observation."
        )

    if (
        n_splits < 2
        or calibration_splits < 2
    ):
        raise ValueError(
            "At least two folds are required at each level."
        )

    if len(np.unique(groups)) < n_splits:
        raise ValueError(
            "Not enough outer evaluation groups."
        )

    binary = (
        y == classes[1]
    ).astype(int)

    # --------------------------------------------------------
    # INITIALISE OUTER EVALUATION
    # --------------------------------------------------------

    outer = StratifiedGroupKFold(

        n_splits=n_splits,

        shuffle=True,

        random_state=random_state
    )

    outputs = {

        name: np.full(
            len(y),
            np.nan
        )

        for name in (
            "baseline",
            "sigmoid",
            "isotonic"
        )
    }

    coverage = np.zeros(
        len(y),
        dtype=int
    )

    fold_ids = np.full(
        len(y),
        -1,
        dtype=int
    )

    fold_metrics = []

    # ========================================================
    # 7. OUTER EVALUATION LOOP
    # ========================================================

    for fold, (development, test) in enumerate(

        outer.split(X, y, groups),

        start=1

    ):

        # ----------------------------------------------------
        # CREATE INNER CALIBRATION PARTITION
        # ----------------------------------------------------

        if (
            len(np.unique(groups[development]))
            < calibration_splits
        ):
            raise ValueError(
                "Not enough groups for the calibration split."
            )

        inner = StratifiedGroupKFold(

            n_splits=calibration_splits,

            shuffle=True,

            random_state=random_state + fold
        )

        candidates = inner.split(

            X[development],

            y[development],

            groups[development]
        )

        train = None
        cal = None

        for train_local, cal_local in candidates:

            a = development[train_local]

            b = development[cal_local]

            # Both model fitting and calibration partitions
            # must contain both classification outcomes.

            if (
                len(np.unique(y[a])) == 2
                and len(np.unique(y[b])) == 2
            ):

                train = a
                cal = b

                break

        if train is None:

            raise ValueError(
                "No calibration partition "
                "containing both classes."
            )

        # ----------------------------------------------------
        # VERIFY THREE-WAY GROUP SEPARATION
        # ----------------------------------------------------

        group_sets = [

            set(groups[idx])

            for idx in (
                train,
                cal,
                test
            )
        ]

        if any(

            group_sets[i] & group_sets[j]

            for i, j in (
                (0, 1),
                (0, 2),
                (1, 2)
            )
        ):

            raise RuntimeError(
                "Group overlap across model, calibration "
                "or test partitions."
            )

        # ----------------------------------------------------
        # FIT THE BASE ESTIMATOR
        # ----------------------------------------------------

        learner = clone(estimator)

        if isinstance(
            learner,
            GroupAwareStackingClassifier
        ):

            learner.fit(

                X[train],

                y[train],

                groups=groups[train]
            )

        else:

            learner.fit(

                X[train],

                y[train]
            )

        # ----------------------------------------------------
        # GENERATE BASELINE PROBABILITIES
        # ----------------------------------------------------

        p_cal = _positive_probability(

            learner,

            X[cal],

            classes
        )

        p_test = _positive_probability(

            learner,

            X[test],

            classes
        )

        _validate_probabilities(
            binary[cal],
            p_cal
        )

        _validate_probabilities(
            binary[test],
            p_test
        )

        # ----------------------------------------------------
        # SIGMOID CALIBRATION
        # ----------------------------------------------------

        sigmoid = LogisticRegression(

            C=1e6,

            max_iter=1000
        )

        sigmoid.fit(

            _log_odds(p_cal),

            binary[cal]
        )

        # ----------------------------------------------------
        # ISOTONIC CALIBRATION
        # ----------------------------------------------------

        isotonic = IsotonicRegression(

            out_of_bounds="clip"
        )

        isotonic.fit(

            p_cal,

            binary[cal]
        )

        # ----------------------------------------------------
        # INDEPENDENT TEST PROBABILITIES
        # ----------------------------------------------------

        estimates = {

            "baseline": p_test,

            "sigmoid": sigmoid.predict_proba(
                _log_odds(p_test)
            )[:, 1],

            "isotonic": isotonic.predict(
                p_test
            ),
        }

        # ----------------------------------------------------
        # RECORD FOLD-LEVEL PERFORMANCE
        # ----------------------------------------------------

        for method, p in estimates.items():

            outputs[method][test] = p

            fold_metrics.append({

                "fold": fold,

                "method": method,

                **_metrics(
                    binary[test],
                    p,
                    n_bins
                )
            })

        fold_ids[test] = fold

        coverage[test] += 1

    # ========================================================
    # 8. VERIFY HELD-OUT EVALUATION COVERAGE
    # ========================================================

    if not np.all(coverage == 1):

        raise RuntimeError(
            "Incorrect outer prediction coverage."
        )

    # ========================================================
    # 9. AGGREGATE MODEL RELIABILITY RESULTS
    # ========================================================

    pooled = pd.DataFrame({

        name: _metrics(
            binary,
            p,
            n_bins
        )

        for name, p in outputs.items()

    }).T

    predictions = pd.DataFrame({

        "fold": fold_ids,

        "target": binary,

        **outputs
    })

    return {

        "positive_class": classes[1],

        "fold_metrics": pd.DataFrame(
            fold_metrics
        ),

        "pooled_metrics": pooled,

        "predictions": predictions,
    }


# ============================================================
# 10. RELIABILITY DIAGRAM VISUALISATION
# ============================================================

def plot_reliability_diagrams(
    result,
    n_bins=10
):
    """
    Plot reliability curves for baseline, sigmoid
    and isotonic probabilities.

    The diagonal represents perfect calibration.

    Returns:
        Matplotlib figure and axes.
    """

    import matplotlib.pyplot as plt

    data = result["predictions"]

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.plot(

        [0, 1],

        [0, 1],

        "--",

        color="gray",

        label="Perfect calibration"
    )

    configurations = (

        ("baseline", "#153B5B"),

        ("sigmoid", "#176B55"),

        ("isotonic", "#B7791F"),
    )

    for method, colour in configurations:

        observed, predicted = calibration_curve(

            data["target"],

            data[method],

            n_bins=n_bins,

            strategy="uniform"
        )

        ax.plot(

            predicted,

            observed,

            marker="o",

            color=colour,

            label=method.title()
        )

    ax.set(

        xlim=(0, 1),

        ylim=(0, 1),

        xlabel="Mean predicted probability",

        ylabel="Observed positive fraction",

        title="Grouped reliability comparison"
    )

    ax.legend()

    fig.tight_layout()

    return fig, ax
