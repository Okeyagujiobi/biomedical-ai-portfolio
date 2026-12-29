
"""
Automated Probability Calibration and Reliability Tests

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Probability Calibration and Model Reliability

Description:
    Automated verification of calibration metrics,
    probability integrity, three-way group separation
    and reliability diagram generation.

    All experiments use independently generated synthetic data.

    Compatible with Python unittest and pytest.
"""

import unittest

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.calibration import (
    expected_calibration_error,
    evaluate_grouped_calibration,
    plot_reliability_diagrams,
)

from src.synthetic_data import (
    generate_synthetic_data,
    prepare_model_inputs,
)


# ============================================================
# 1. INSTRUMENTED CLASSIFIER FOR PARTITION AUDITING
# ============================================================

class RecordingClassifier(LogisticRegression):
    """
    Test-only classifier for auditing group separation.

    The final input column contains an artificial
    group marker used exclusively for test auditing.

    This marker is removed before model fitting
    and probability prediction.
    """

    events = []

    def fit(
        self,
        X,
        y,
        sample_weight=None
    ):

        type(self).events.append(

            (
                "fit",

                set(X[:, -1])
            )
        )

        return super().fit(

            X[:, :-1],

            y,

            sample_weight=sample_weight
        )

    def predict_proba(self, X):

        type(self).events.append(

            (
                "predict",

                set(X[:, -1])
            )
        )

        return super().predict_proba(

            X[:, :-1]
        )


# ============================================================
# 2. CALIBRATION TEST SUITE
# ============================================================

class CalibrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """
        Generate an independent synthetic dataset.

        Configuration:
            80 simulated patient groups.
            2 observations per group.
            160 total observations.
            6 numerical features.
        """

        frame = generate_synthetic_data(

            n_groups=80,

            samples_per_group=2,

            n_features=6,

            random_state=42
        )

        cls.X, cls.y, cls.groups = prepare_model_inputs(
            frame
        )

        cls.result = evaluate_grouped_calibration(

            RandomForestClassifier(

                n_estimators=12,

                random_state=42
            ),

            cls.X,

            cls.y,

            cls.groups,

            n_splits=4,

            calibration_splits=3
        )


    # ========================================================
    # TEST 1: PERFECT CALIBRATION
    # ========================================================

    def test_ece_perfect(self):
        """
        Verify that perfectly aligned binary outcomes
        and probability estimates produce zero ECE.
        """

        result = expected_calibration_error(

            [0, 1],

            [0, 1]
        )

        self.assertAlmostEqual(

            result,

            0.0
        )


    # ========================================================
    # TEST 2: MAXIMUM CALIBRATION ERROR
    # ========================================================

    def test_ece_maximum_error(self):
        """
        Verify the ECE calculation when predictions
        are completely confident and incorrect.
        """

        result = expected_calibration_error(

            [0, 1],

            [1, 0]
        )

        self.assertAlmostEqual(

            result,

            1.0
        )


    # ========================================================
    # TEST 3: PROBABILITY BIN BOUNDARY
    # ========================================================

    def test_ece_exact_boundary(self):
        """
        Verify that probability values of exactly one
        are included in the final calibration bin.
        """

        result = expected_calibration_error(

            [0, 1],

            [1, 1]
        )

        self.assertAlmostEqual(

            result,

            0.5
        )


    # ========================================================
    # TEST 4: INVALID PROBABILITY REJECTION
    # ========================================================

    def test_invalid_probabilities(self):
        """
        Verify rejection of probability estimates
        outside the valid interval and non-finite values.
        """

        invalid_values = (

            [-0.1, 1],

            [0, 1.1],

            [np.nan, 0.5]
        )

        for p in invalid_values:

            with self.subTest(p=p):

                with self.assertRaises(ValueError):

                    expected_calibration_error(

                        [0, 1],

                        p
                    )


    # ========================================================
    # TEST 5: INVALID CALIBRATION BIN CONFIGURATION
    # ========================================================

    def test_invalid_bins(self):
        """
        Verify rejection of invalid calibration
        histogram configurations.
        """

        with self.assertRaises(ValueError):

            expected_calibration_error(

                [0, 1],

                [0.2, 0.8],

                n_bins=0
            )


    # ========================================================
    # TEST 6: THREE-WAY GROUP SEPARATION
    # ========================================================

    def test_three_way_group_separation(self):
        """
        Verify that model fitting, probability calibration
        and independent evaluation use disjoint groups.

        The audit-only classifier records the group
        markers received by each operation.
        """

        RecordingClassifier.events.clear()

        _, group_codes = np.unique(

            self.groups,

            return_inverse=True
        )

        audit_X = np.column_stack((

            self.X,

            group_codes
        ))

        result = evaluate_grouped_calibration(

            RecordingClassifier(

                max_iter=1000
            ),

            audit_X,

            self.y,

            self.groups,

            n_splits=4,

            calibration_splits=3
        )

        events = RecordingClassifier.events

        self.assertEqual(

            len(events),

            12
        )

        for start in range(
            0,
            len(events),
            3
        ):

            fitting, calibration, testing = events[
                start:start + 3
            ]

            self.assertEqual(

                [
                    fitting[0],
                    calibration[0],
                    testing[0]
                ],

                [
                    "fit",
                    "predict",
                    "predict"
                ]
            )

            self.assertFalse(

                fitting[1] & calibration[1]
            )

            self.assertFalse(

                fitting[1] & testing[1]
            )

            self.assertFalse(

                calibration[1] & testing[1]
            )

        self.assertEqual(

            len(result["predictions"]),

            len(self.y)
        )


    # ========================================================
    # TEST 7: COMPLETE PROBABILITY PREDICTIONS
    # ========================================================

    def test_complete_probability_predictions(self):
        """
        Verify that all calibration methods produce
        complete, finite and valid probability estimates.
        """

        predictions = self.result["predictions"]

        self.assertEqual(

            len(predictions),

            len(self.y)
        )

        self.assertTrue(

            (predictions["fold"] > 0).all()
        )

        values = predictions[

            [
                "baseline",
                "sigmoid",
                "isotonic"
            ]

        ].to_numpy()

        self.assertTrue(

            np.isfinite(values).all()
        )

        self.assertTrue(

            np.all(

                (values >= 0)

                & (values <= 1)
            )
        )


    # ========================================================
    # TEST 8: GROUP ASSIGNMENT CONSISTENCY
    # ========================================================

    def test_group_fold_consistency(self):
        """
        Verify that all observations belonging to
        the same simulated patient group are evaluated
        within the same outer fold.
        """

        folds = self.result[
            "predictions"
        ]["fold"].to_numpy()

        for group in np.unique(self.groups):

            group_folds = folds[
                self.groups == group
            ]

            self.assertEqual(

                len(np.unique(group_folds)),

                1
            )


    # ========================================================
    # TEST 9: RELIABILITY METRIC VALIDATION
    # ========================================================

    def test_metrics_valid(self):
        """
        Verify that all three calibration methods
        produce valid probabilistic performance metrics.
        """

        metrics = self.result["pooled_metrics"]

        self.assertEqual(

            set(metrics.index),

            {
                "baseline",
                "sigmoid",
                "isotonic"
            }
        )

        self.assertTrue(

            np.isfinite(metrics.to_numpy()).all()
        )

        for metric in (

            "brier_score",

            "ece",

            "roc_auc"
        ):

            self.assertTrue(

                metrics[metric].between(
                    0,
                    1
                ).all()
            )

        self.assertTrue(

            (metrics["log_loss"] >= 0).all()
        )


    # ========================================================
    # TEST 10: NON-PROBABILITY ESTIMATOR REJECTION
    # ========================================================

    def test_non_probability_model_rejected(self):
        """
        Verify that an estimator without probability
        prediction support is rejected.
        """

        with self.assertRaises(TypeError):

            evaluate_grouped_calibration(

                SVC(
                    probability=False
                ),

                self.X,

                self.y,

                self.groups,

                n_splits=4,

                calibration_splits=3
            )


    # ========================================================
    # TEST 11: MULTICLASS INPUT REJECTION
    # ========================================================

    def test_multiclass_rejected(self):
        """
        Verify that the binary calibration framework
        rejects unsupported multiclass target inputs.
        """

        labels = np.arange(
            len(self.y)
        ) % 3

        with self.assertRaises(ValueError):

            evaluate_grouped_calibration(

                LogisticRegression(),

                self.X,

                labels,

                self.groups,

                n_splits=4,

                calibration_splits=3
            )


    # ========================================================
    # TEST 12: RELIABILITY DIAGRAM GENERATION
    # ========================================================

    def test_plot_reliability(self):
        """
        Verify that the reliability diagram contains
        the three calibration curves and reference line.

        Uses a non-interactive backend to support
        automated testing environments.
        """

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        fig, ax = plot_reliability_diagrams(
            self.result
        )

        try:

            self.assertEqual(

                len(ax.lines),

                4
            )

            self.assertEqual(

                ax.get_xlim(),

                (0.0, 1.0)
            )

        finally:

            plt.close(fig)


# ============================================================
# 3. TEST EXECUTION
# ============================================================

if __name__ == "__main__":

    unittest.main()
