
"""
Stacked Ensemble Learning Module

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Ensemble Learning and Model Reliability

Description:
    Group-aware stacked generalisation combining Random Forest,
    XGBoost and Support Vector Machines with a Logistic Regression
    meta-classifier.

    Builds upon the original MSc ensemble architecture through
    independently developed group-aware cross-validation,
    out-of-fold prediction generation and validation checks.

    Intended for academic and technical research.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import (
    check_X_y,
    check_array,
    check_is_fitted,
)


# ============================================================
# 1. BASE ESTIMATOR CONFIGURATION
# ============================================================

def build_base_estimators(random_state=42):
    """
    Construct the three base learners investigated in
    the original MSc stacked ensemble.

    Recorded historical parameters inform the initial
    configurations used in the extended implementation.

    The SVM supplies decision-function scores rather than
    internally calibrated probabilities, avoiding reliance
    on the deprecated SVC probability parameter.

    Returns:
        Tuple of named, unfitted base estimators.
    """

    from xgboost import XGBClassifier

    return (

        # ----------------------------------------------------
        # RANDOM FOREST
        # ----------------------------------------------------

        (
            "rf",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                random_state=random_state,
                n_jobs=1
            )
        ),

        # ----------------------------------------------------
        # XGBOOST
        # ----------------------------------------------------

        (
            "xgb",
            XGBClassifier(
                n_estimators=50,
                learning_rate=0.1,
                max_depth=3,
                random_state=random_state,
                n_jobs=1
            )
        ),

        # ----------------------------------------------------
        # SUPPORT VECTOR MACHINE
        # ----------------------------------------------------

        (
            "svm",
            make_pipeline(
                StandardScaler(),
                SVC(
                    C=0.1,
                    kernel="linear",
                    decision_function_shape="ovr",
                    random_state=random_state
                )
            )
        ),
    )


# ============================================================
# 2. META-FEATURE GENERATION
# ============================================================

def _meta_features(model, X, n_classes):
    """
    Extract base learner outputs for meta-classification.

    Supported outputs:
        - Predicted class probabilities.
        - Decision-function scores.

    The outputs are converted into a consistent
    two-dimensional numerical representation.

    Decision-function scores are not interpreted as
    calibrated probability estimates.
    """

    expected = np.arange(n_classes)

    if not np.array_equal(model.classes_, expected):
        raise ValueError(
            "A base learner has missing or misordered classes."
        )

    if hasattr(model, "predict_proba"):
        values = model.predict_proba(X)

    elif hasattr(model, "decision_function"):
        values = model.decision_function(X)

    else:
        raise TypeError(
            "Base learner must supply probabilities "
            "or decision scores."
        )

    values = np.asarray(values, dtype=float)

    if values.ndim == 1:
        values = values[:, None]

    if (
        values.ndim != 2
        or values.shape[0] != len(X)
    ):
        raise ValueError(
            "Invalid base learner output dimensions."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite base learner outputs."
        )

    return values


# ============================================================
# 3. GROUP-AWARE STACKED ENSEMBLE CLASSIFIER
# ============================================================

class GroupAwareStackingClassifier(
    ClassifierMixin,
    BaseEstimator
):
    """
    Stacked ensemble classifier using group-aware
    out-of-fold meta-feature generation.

    Parameters:
        base_estimators:
            Optional collection of named base learners.

        n_splits:
            Number of group-aware cross-validation folds.

        random_state:
            Experimental reproducibility seed.

        meta_C:
            Logistic Regression regularisation parameter.

    The model requires patient or original-image group
    identifiers during training.
    """

    def __init__(
        self,
        base_estimators=None,
        n_splits=5,
        random_state=42,
        meta_C=10.0
    ):

        self.base_estimators = base_estimators
        self.n_splits = n_splits
        self.random_state = random_state
        self.meta_C = meta_C

    # ========================================================
    # 4. ENSEMBLE TRAINING
    # ========================================================

    def fit(self, X, y, groups=None):
        """
        Train the stacked ensemble using group-aware
        out-of-fold predictions.

        Parameters:
            X:
                Numerical input feature matrix.

            y:
                Classification target labels.

            groups:
                Patient identifiers or original-image
                grouping identifiers.

        Returns:
            Fitted ensemble classifier.
        """

        X, y = check_X_y(X, y)

        # ----------------------------------------------------
        # VALIDATE GROUP IDENTIFIERS
        # ----------------------------------------------------

        if groups is None:
            raise ValueError(
                "Patient or original-image group "
                "identifiers are required."
            )

        groups = np.asarray(groups)

        if (
            groups.ndim != 1
            or len(groups) != len(y)
            or pd.isna(groups).any()
        ):
            raise ValueError(
                "Supply one non-missing group "
                "identifier per observation."
            )

        if (
            self.n_splits < 2
            or len(np.unique(groups)) < self.n_splits
        ):
            raise ValueError(
                "Insufficient distinct groups for "
                "the requested folds."
            )

        # ----------------------------------------------------
        # ENCODE CLASSIFICATION TARGETS
        # ----------------------------------------------------

        self.label_encoder_ = LabelEncoder()

        encoded = self.label_encoder_.fit_transform(y)

        self.classes_ = self.label_encoder_.classes_

        n_classes = len(self.classes_)

        if n_classes < 2:
            raise ValueError(
                "At least two target classes are required."
            )

        # ----------------------------------------------------
        # INITIALISE BASE ESTIMATORS
        # ----------------------------------------------------

        estimators = (
            build_base_estimators(self.random_state)
            if self.base_estimators is None
            else self.base_estimators
        )

        if not estimators:
            raise ValueError(
                "At least one base estimator is required."
            )

        # ----------------------------------------------------
        # GROUP-AWARE CROSS-VALIDATION
        # ----------------------------------------------------

        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        folds = list(
            splitter.split(X, encoded, groups)
        )

        coverage = np.zeros(
            len(y),
            dtype=int
        )

        self.fold_id_ = np.full(
            len(y),
            -1,
            dtype=int
        )

        # ----------------------------------------------------
        # VERIFY PARTITION INTEGRITY
        # ----------------------------------------------------

        for i, (train, valid) in enumerate(folds):

            overlap = np.intersect1d(
                groups[train],
                groups[valid]
            )

            if overlap.size:
                raise RuntimeError(
                    "Group overlap detected."
                )

            if not np.array_equal(
                np.unique(encoded[train]),
                np.arange(n_classes)
            ):
                raise ValueError(
                    "A training fold is missing a class. "
                    "Adjust the splits."
                )

            coverage[valid] += 1

            self.fold_id_[valid] = i

        if not np.all(coverage == 1):
            raise RuntimeError(
                "Each observation must have exactly "
                "one out-of-fold prediction."
            )

        # ----------------------------------------------------
        # GENERATE OUT-OF-FOLD META-FEATURES
        # ----------------------------------------------------

        oof_blocks = []

        for name, estimator in estimators:

            block = None

            for train, valid in folds:

                fitted = clone(estimator).fit(
                    X[train],
                    encoded[train]
                )

                values = _meta_features(
                    fitted,
                    X[valid],
                    n_classes
                )

                if block is None:
                    block = np.empty(
                        (len(y), values.shape[1])
                    )

                block[valid] = values

            oof_blocks.append(block)

        meta_X = np.hstack(oof_blocks)

        # ----------------------------------------------------
        # TRAIN LOGISTIC REGRESSION META-CLASSIFIER
        # ----------------------------------------------------

        self.meta_model_ = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=self.meta_C,
                max_iter=1000,
                random_state=self.random_state
            )
        ).fit(
            meta_X,
            encoded
        )

        # ----------------------------------------------------
        # REFIT BASE MODELS ON ALL DEVELOPMENT DATA
        # ----------------------------------------------------

        self.estimators_ = [

            (
                name,
                clone(estimator).fit(
                    X,
                    encoded
                )
            )

            for name, estimator in estimators
        ]

        self.n_features_in_ = X.shape[1]

        return self

    # ========================================================
    # 5. META-FEATURE TRANSFORMATION
    # ========================================================

    def _transform(self, X):
        """
        Generate meta-features using the fitted base learners.
        """

        check_is_fitted(
            self,
            ["estimators_", "meta_model_"]
        )

        X = check_array(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Unexpected number of input features."
            )

        return np.hstack([

            _meta_features(
                estimator,
                X,
                len(self.classes_)
            )

            for _, estimator in self.estimators_
        ])

    # ========================================================
    # 6. CLASSIFICATION PREDICTIONS
    # ========================================================

    def predict(self, X):
        """
        Predict classes using the trained stacked ensemble.

        Original target labels are restored through
        the fitted label encoder.
        """

        meta_X = self._transform(X)

        encoded = self.meta_model_.predict(meta_X)

        return self.label_encoder_.inverse_transform(
            encoded
        )

    # ========================================================
    # 7. PROBABILITY PREDICTIONS
    # ========================================================

    def predict_proba(self, X):
        """
        Return class probability estimates from the
        Logistic Regression meta-classifier.

        These probabilities are not assumed to be calibrated.

        Independent probability calibration and reliability
        assessment are required to establish the quality
        of the predicted probabilities.
        """

        meta_X = self._transform(X)

        return self.meta_model_.predict_proba(meta_X)
