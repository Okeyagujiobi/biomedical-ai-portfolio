
"""
Machine Learning Evaluation and Reliability Module

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Statistical Evaluation and Model Reliability

Description:
    Reusable classification metrics, group-aware cross-validation,
    out-of-fold predictions and probabilistic performance assessment
    for classical machine learning and stacked ensemble models.

    Extends the original MSc experimental evaluation framework
    through independent group-aware validation.

    Intended for academic and technical research.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import StratifiedGroupKFold

from sklearn.utils.validation import check_X_y

from .ensemble import GroupAwareStackingClassifier


# ============================================================
# 1. CLASSIFICATION PERFORMANCE METRICS
# ============================================================

def classification_metrics(
    y_true,
    y_pred,
    classes,
    probabilities=None,
    decision_scores=None
):
    """
    Calculate classification and probabilistic
    performance metrics.

    Supports binary and multiclass classification.

    Parameters:
        y_true:
            Observed classification labels.

        y_pred:
            Predicted classification labels.

        classes:
            Ordered class labels.

        probabilities:
            Optional class probability matrix.

        decision_scores:
            Optional binary decision-function scores.

    Returns:
        Dictionary containing evaluation metrics.

    Binary classification:
        The second entry in classes is treated as
        the positive class.

    Undefined or unavailable metrics are recorded as NaN.
    """

    classes = np.asarray(classes)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # --------------------------------------------------------
    # GENERAL CLASSIFICATION METRICS
    # --------------------------------------------------------

    result = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "f1_weighted": f1_score(
            y_true,
            y_pred,
            labels=classes,
            average="weighted",
            zero_division=0
        ),

        "roc_auc": np.nan,

        "brier_score": np.nan,
    }

    # --------------------------------------------------------
    # PROBABILITY VALIDATION
    # --------------------------------------------------------

    if probabilities is not None:

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        expected_shape = (
            len(y_true),
            len(classes)
        )

        if probabilities.shape != expected_shape:
            raise ValueError(
                "Probability matrix does not match "
                "samples and classes."
            )

        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.allclose(
                probabilities.sum(axis=1),
                1
            )
        ):
            raise ValueError(
                "Invalid class probabilities."
            )

    # --------------------------------------------------------
    # BINARY CLASSIFICATION METRICS
    # --------------------------------------------------------

    if len(classes) == 2:

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=classes
        ).ravel()

        result["sensitivity"] = (

            tp / (tp + fn)

            if tp + fn

            else np.nan
        )

        result["specificity"] = (

            tn / (tn + fp)

            if tn + fp

            else np.nan
        )

        binary = (
            y_true == classes[1]
        ).astype(int)

        # ROC-AUC may use probability estimates
        # or binary decision-function scores.

        scores = (

            probabilities[:, 1]

            if probabilities is not None

            else decision_scores
        )

        if (
            scores is not None
            and len(np.unique(binary)) == 2
        ):

            result["roc_auc"] = roc_auc_score(
                binary,
                scores
            )

        # Brier score requires valid probabilities.

        if probabilities is not None:

            result["brier_score"] = brier_score_loss(
                binary,
                probabilities[:, 1]
            )

    # --------------------------------------------------------
    # MULTICLASS ROC-AUC
    # --------------------------------------------------------

    elif (
        probabilities is not None
        and len(np.unique(y_true)) == len(classes)
    ):

        result["roc_auc"] = roc_auc_score(
            y_true,
            probabilities,
            labels=classes,
            multi_class="ovr",
            average="macro"
        )

    return result


# ============================================================
# 2. INDEPENDENT GROUP-AWARE CROSS-VALIDATION
# ============================================================

def evaluate_grouped_cv(
    estimator,
    X,
    y,
    groups,
    n_splits=5,
    random_state=42
):
    """
    Evaluate an unfitted estimator using group-aware
    stratified cross-validation.

    Supported estimators:
        - Classical machine learning classifiers.
        - Scikit-learn pipelines and estimators.
        - GroupAwareStackingClassifier.

    Parameters:
        estimator:
            Unfitted machine learning model.

        X:
            Numerical feature matrix.

        y:
            Classification target labels.

        groups:
            Patient or original-image group identifiers.

        n_splits:
            Number of outer evaluation folds.

        random_state:
            Reproducible cross-validation seed.

    Returns:
        Fold-level metrics, pooled out-of-fold metrics,
        confusion matrix, predictions and group assignments.
    """

    X, y = check_X_y(X, y)

    groups = np.asarray(groups)

    # --------------------------------------------------------
    # VALIDATE EXPERIMENTAL INPUTS
    # --------------------------------------------------------

    if (
        groups.ndim != 1
        or len(groups) != len(y)
        or pd.isna(groups).any()
    ):
        raise ValueError(
            "Supply one non-missing group per observation."
        )

    if (
        n_splits < 2
        or len(np.unique(groups)) < n_splits
    ):
        raise ValueError(
            "Insufficient distinct groups."
        )

    classes = np.unique(y)

    if len(classes) < 2:
        raise ValueError(
            "At least two classes are necessary."
        )

    # --------------------------------------------------------
    # INITIALISE OUTER VALIDATION
    # --------------------------------------------------------

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    predictions = np.empty_like(y)

    probability_oof = np.full(
        (len(y), len(classes)),
        np.nan
    )

    score_oof = np.full(
        len(y),
        np.nan
    )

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
    # 3. CROSS-VALIDATION LOOP
    # ========================================================

    for fold, (train, test) in enumerate(
        splitter.split(X, y, groups),
        start=1
    ):

        # ----------------------------------------------------
        # VERIFY PATIENT OR IMAGE GROUP SEPARATION
        # ----------------------------------------------------

        overlap = np.intersect1d(
            groups[train],
            groups[test]
        )

        if overlap.size:
            raise RuntimeError(
                "Group overlap detected."
            )

        if not np.array_equal(
            np.unique(y[train]),
            classes
        ):
            raise ValueError(
                "Training fold is missing a class. "
                "Revise the validation splits."
            )

        # ----------------------------------------------------
        # CLONE AND TRAIN A FRESH ESTIMATOR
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

        if not np.array_equal(
            learner.classes_,
            classes
        ):
            raise ValueError(
                "Estimator class order is inconsistent."
            )

        # ----------------------------------------------------
        # GENERATE HELD-OUT PREDICTIONS
        # ----------------------------------------------------

        predicted = learner.predict(
            X[test]
        )

        predictions[test] = predicted

        probs = None
        scores = None

        # ----------------------------------------------------
        # COLLECT CLASS PROBABILITIES
        # ----------------------------------------------------

        if hasattr(learner, "predict_proba"):

            probs = learner.predict_proba(
                X[test]
            )

            probability_oof[test] = probs

        # ----------------------------------------------------
        # COLLECT BINARY DECISION SCORES
        # ----------------------------------------------------

        elif (
            len(classes) == 2
            and hasattr(
                learner,
                "decision_function"
            )
        ):

            scores = learner.decision_function(
                X[test]
            )

            score_oof[test] = scores

        # ----------------------------------------------------
        # COMPUTE FOLD-LEVEL METRICS
        # ----------------------------------------------------

        metrics = classification_metrics(

            y[test],

            predicted,

            classes,

            probabilities=probs,

            decision_scores=scores
        )

        metrics["fold"] = fold

        metrics["test_observations"] = len(test)

        metrics["test_groups"] = len(
            np.unique(groups[test])
        )

        fold_metrics.append(metrics)

        fold_ids[test] = fold

        coverage[test] += 1

    # ========================================================
    # 4. VERIFY OUT-OF-FOLD COVERAGE
    # ========================================================

    if not np.all(coverage == 1):

        raise RuntimeError(
            "Each observation must receive exactly "
            "one held-out prediction."
        )

    # Confirm complete probability or score coverage.

    probs = (

        probability_oof

        if np.isfinite(probability_oof).all()

        else None
    )

    scores = (

        score_oof

        if np.isfinite(score_oof).all()

        else None
    )

    # ========================================================
    # 5. AGGREGATE EXPERIMENTAL RESULTS
    # ========================================================

    pooled_metrics = classification_metrics(

        y,

        predictions,

        classes,

        probabilities=probs,

        decision_scores=scores
    )

    return {

        "classes": classes,

        "positive_class": (
            classes[1]
            if len(classes) == 2
            else None
        ),

        "fold_metrics": pd.DataFrame(
            fold_metrics
        ).set_index("fold"),

        "pooled_metrics": pooled_metrics,

        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=classes
        ),

        "predictions": predictions,

        "probabilities": probs,

        "decision_scores": scores,

        "fold_ids": fold_ids,
    }
