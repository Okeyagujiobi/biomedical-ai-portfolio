
"""
Automated Data Leakage Prevention Tests

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Reproducibility and Model Reliability

Description:
    Automated verification of group separation, training-only
    feature standardisation, out-of-fold prediction integrity
    and nested stacked ensemble evaluation.

    All tests use independently generated synthetic data.

    Compatible with Python unittest and pytest.
"""

import unittest

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.synthetic_data import (
    generate_synthetic_data,
    prepare_model_inputs,
)

from src.evaluation import evaluate_grouped_cv

from src.ensemble import GroupAwareStackingClassifier


# ============================================================
# 1. INSTRUMENTED FEATURE SCALER
# ============================================================

class RecordingScaler(StandardScaler):
    """
    Record fitted feature means during cross-validation.

    Enables verification that feature standardisation
    is fitted exclusively on the training observations
    within each evaluation fold.
    """

    fitted_means = []

    def fit(
        self,
        X,
        y=None,
        sample_weight=None
    ):

        fitted = super().fit(

            X,

            y,

            sample_weight=sample_weight
        )

        type(self).fitted_means.append(
            self.mean_.copy()
        )

        return fitted


# ============================================================
# 2. AUTOMATED LEAKAGE PREVENTION TEST SUITE
# ============================================================

class LeakagePreventionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """
        Generate an independent synthetic testing dataset.

        Configuration:
            60 simulated patient groups.
            3 observations per group.
            180 total observations.
            6 numerical features.
        """

        cls.frame = generate_synthetic_data(

            n_groups=60,

            samples_per_group=3,

            n_features=6,

            positive_fraction=0.35,

            random_state=42
        )

        cls.X, cls.y, cls.groups = prepare_model_inputs(
            cls.frame
        )


    # ========================================================
    # TEST 1: SYNTHETIC DATA REPRODUCIBILITY
    # ========================================================

    def test_synthetic_reproducibility(self):
        """
        Verify that identical generation configurations
        produce identical synthetic datasets.
        """

        repeated = generate_synthetic_data(

            n_groups=60,

            samples_per_group=3,

            n_features=6,

            positive_fraction=0.35,

            random_state=42
        )

        pd.testing.assert_frame_equal(

            self.frame,

            repeated
        )


    # ========================================================
    # TEST 2: IDENTIFIER EXCLUSION
    # ========================================================

    def test_identifiers_excluded(self):
        """
        Verify that sample identifiers, group identifiers
        and target labels are excluded from input features.

        Also verify sample uniqueness and consistent
        classification targets within simulated groups.
        """

        names = [

            f"feature_{i:02d}"

            for i in range(1, 7)
        ]

        self.assertEqual(

            self.X.shape,

            (180, 6)
        )

        np.testing.assert_array_equal(

            self.X,

            self.frame[names].to_numpy()
        )

        self.assertTrue(
            self.frame.sample_id.is_unique
        )

        self.assertTrue(

            self.frame.groupby(
                "group_id"
            ).target.nunique().eq(1).all()
        )


    # ========================================================
    # TEST 3: OUTER GROUP SEPARATION
    # ========================================================

    def test_outer_group_separation(self):
        """
        Verify that observations belonging to an identical
        simulated patient group remain within the same
        outer evaluation fold.
        """

        model = make_pipeline(

            StandardScaler(),

            LogisticRegression(
                max_iter=500
            )
        )

        result = evaluate_grouped_cv(

            model,

            self.X,

            self.y,

            self.groups,

            n_splits=3
        )

        for group in np.unique(self.groups):

            group_folds = result["fold_ids"][
                self.groups == group
            ]

            self.assertEqual(

                len(np.unique(group_folds)),

                1
            )

        self.assertTrue(
            np.all(result["fold_ids"] > 0)
        )

        self.assertEqual(

            result["confusion_matrix"].sum(),

            len(self.y)
        )


    # ========================================================
    # TEST 4: TRAINING-ONLY FEATURE STANDARDISATION
    # ========================================================

    def test_scaler_fitted_only_on_training_folds(self):
        """
        Verify that the feature scaler uses only training
        data when calculating feature means.

        This test compares fitted scaler statistics with
        independently calculated training-fold statistics.
        """

        RecordingScaler.fitted_means.clear()

        estimator = make_pipeline(

            RecordingScaler(),

            LogisticRegression(
                max_iter=500
            )
        )

        result = evaluate_grouped_cv(

            estimator,

            self.X,

            self.y,

            self.groups,

            n_splits=3
        )

        self.assertEqual(

            len(RecordingScaler.fitted_means),

            3
        )

        for fold, actual_mean in enumerate(

            RecordingScaler.fitted_means,

            start=1

        ):

            train = (

                result["fold_ids"] != fold
            )

            expected_mean = self.X[
                train
            ].mean(axis=0)

            np.testing.assert_allclose(

                actual_mean,

                expected_mean
            )


    # ========================================================
    # TEST 5: MISSING GROUP IDENTIFIER REJECTION
    # ========================================================

    def test_missing_groups_rejected(self):
        """
        Verify that the group-aware ensemble rejects
        training requests without grouping information.
        """

        with self.assertRaises(ValueError):

            GroupAwareStackingClassifier().fit(

                self.X,

                self.y
            )


    # ========================================================
    # TEST 6: INVALID GROUP METADATA REJECTION
    # ========================================================

    def test_invalid_group_metadata_rejected(self):
        """
        Verify that missing group values are rejected
        before cross-validation is performed.
        """

        invalid_groups = self.groups.astype(
            object
        ).copy()

        invalid_groups[0] = None

        with self.assertRaises(ValueError):

            evaluate_grouped_cv(

                LogisticRegression(),

                self.X,

                self.y,

                invalid_groups,

                n_splits=3
            )


    # ========================================================
    # LIGHTWEIGHT ENSEMBLE CONFIGURATION FOR TESTING
    # ========================================================

    def make_ensemble(self):
        """
        Construct a lightweight stacked ensemble for
        automated software testing.

        Random Forest and SVM are used to verify the
        stacking mechanism without requiring XGBoost
        or computationally intensive training.
        """

        return GroupAwareStackingClassifier(

            base_estimators=(

                (
                    "rf",

                    RandomForestClassifier(

                        n_estimators=8,

                        random_state=42
                    )
                ),

                (
                    "svm",

                    make_pipeline(

                        StandardScaler(),

                        SVC(
                            probability=False
                        )
                    )
                )
            ),

            n_splits=3,

            random_state=42
        )


    # ========================================================
    # TEST 7: INNER STACKING GROUP SEPARATION
    # ========================================================

    def test_inner_stacking_group_separation(self):
        """
        Verify that group-aware stacking retains each
        simulated patient group within a single inner
        out-of-fold validation partition.
        """

        model = self.make_ensemble().fit(

            self.X,

            self.y,

            groups=self.groups
        )

        self.assertTrue(
            np.all(model.fold_id_ >= 0)
        )

        for group in np.unique(self.groups):

            group_folds = model.fold_id_[
                self.groups == group
            ]

            self.assertEqual(

                len(np.unique(group_folds)),

                1
            )


    # ========================================================
    # TEST 8: NESTED ENSEMBLE PROBABILITY INTEGRITY
    # ========================================================

    def test_nested_ensemble_out_of_fold_probabilities(self):
        """
        Verify that nested group-aware evaluation produces
        complete and valid held-out probability estimates.

        Checks:
            - Correct prediction dimensions.
            - Finite probability values.
            - Probabilities between zero and one.
            - Class probabilities summing to one.
            - Complete evaluation coverage.
        """

        result = evaluate_grouped_cv(

            self.make_ensemble(),

            self.X,

            self.y,

            self.groups,

            n_splits=3
        )

        probabilities = result["probabilities"]

        self.assertEqual(

            probabilities.shape,

            (len(self.y), 2)
        )

        self.assertTrue(

            np.isfinite(probabilities).all()
        )

        self.assertTrue(

            np.all(

                (probabilities >= 0)

                & (probabilities <= 1)
            )
        )

        np.testing.assert_allclose(

            probabilities.sum(axis=1),

            1.0
        )

        self.assertEqual(

            result["confusion_matrix"].sum(),

            len(self.y)
        )

        self.assertTrue(

            np.all(result["fold_ids"] > 0)
        )


# ============================================================
# 3. TEST EXECUTION
# ============================================================

if __name__ == "__main__":

    unittest.main()
