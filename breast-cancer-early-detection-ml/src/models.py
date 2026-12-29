
"""
Machine Learning and Deep Learning Model Module

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Medical Imaging and Machine Learning Reliability

Description:
    Reusable classical machine learning and convolutional neural
    network configurations for mammographic image classification.

    Extends the original MSc model development framework through
    reproducible estimator configurations and pipeline-based
    feature standardisation.

    Intended for academic and technical research.
"""

from numbers import Integral

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 1. EXPERIMENTAL CONFIGURATION
# ============================================================

DEFAULT_RANDOM_STATE = 42


# ============================================================
# 2. FEATURE STANDARDISATION PIPELINE
# ============================================================

def _scaled(estimator):
    """
    Combine feature standardisation and classification.

    StandardScaler is fitted within the estimator pipeline,
    allowing scaling to remain inside each training fold
    when the pipeline is used correctly during cross-validation.

    Suitable for:
        - Support Vector Machines
        - K-Nearest Neighbours
        - Logistic Regression
    """

    return make_pipeline(
        StandardScaler(),
        estimator
    )


# ============================================================
# 3. CLASSICAL MACHINE LEARNING MODEL FACTORY
# ============================================================

def build_classical_models(
    random_state=DEFAULT_RANDOM_STATE,
    include_xgboost=True
):
    """
    Construct reusable classical machine learning classifiers.

    Models:
        1. Random Forest
        2. K-Nearest Neighbours
        3. Support Vector Machine
        4. Decision Tree
        5. Gaussian Naive Bayes
        6. Logistic Regression
        7. XGBoost

    Parameters:
        random_state:
            Seed for reproducible model configurations.

        include_xgboost:
            Include XGBoost in the model collection.
            Requires the xgboost package when True.

    Returns:
        Dictionary of unfitted model instances.

    Notes:
        These configurations provide independent research
        baselines rather than exact reproductions of every
        historical experimental configuration.

        The SVM supplies decision-function scores rather
        than internally calibrated probabilities.

        Probability calibration, where required, should
        use an appropriate independent or group-aware
        validation procedure.
    """

    models = {

        # ----------------------------------------------------
        # RANDOM FOREST
        # ----------------------------------------------------

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1
        ),

        # ----------------------------------------------------
        # K-NEAREST NEIGHBOURS
        # ----------------------------------------------------

        "KNN": _scaled(
            KNeighborsClassifier(
                n_neighbors=5
            )
        ),

        # ----------------------------------------------------
        # SUPPORT VECTOR MACHINE
        # ----------------------------------------------------

        "SVM": _scaled(
            SVC(
                C=1.0,
                kernel="rbf",
                random_state=random_state
            )
        ),

        # ----------------------------------------------------
        # DECISION TREE
        # ----------------------------------------------------

        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state
        ),

        # ----------------------------------------------------
        # GAUSSIAN NAIVE BAYES
        # ----------------------------------------------------

        "Gaussian Naive Bayes": GaussianNB(),

        # ----------------------------------------------------
        # LOGISTIC REGRESSION
        # ----------------------------------------------------

        "Logistic Regression": _scaled(
            LogisticRegression(
                max_iter=1000,
                random_state=random_state
            )
        ),
    }

    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    if include_xgboost:

        try:
            from xgboost import XGBClassifier

        except ImportError as exc:
            raise ImportError(
                "XGBoost is required when include_xgboost=True. "
                "Install xgboost or set include_xgboost=False."
            ) from exc

        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=random_state,
            n_jobs=1
        )

    return models


# ============================================================
# 4. CUSTOM CONVOLUTIONAL NEURAL NETWORK
# ============================================================

def build_cnn(
    input_shape=(64, 64, 1),
    num_classes=7,
    learning_rate=0.001,
    random_state=DEFAULT_RANDOM_STATE
):
    """
    Construct a convolutional neural network based on the
    optimised MIAS CNN architecture investigated in the
    original MSc implementation.

    Architecture:
        Conv2D: 32 filters
        Max pooling and dropout

        Conv2D: 64 filters
        Max pooling and dropout

        Conv2D: 128 filters
        Max pooling and dropout

        Flatten
        Dense: 128 units
        Dropout: 0.50
        Softmax classification output

    Parameters:
        input_shape:
            Image dimensions as (height, width, channels).

        num_classes:
            Number of classification categories.

        learning_rate:
            Initial Adam optimiser learning rate.

        random_state:
            Seed for model initialisation.

    Returns:
        Compiled TensorFlow/Keras model.

    Label format:
        Integer class labels from 0 to num_classes - 1.

    Notes:
        The default seven-class configuration reflects
        the historical research architecture.

        For binary classification, set num_classes=2.

        Random seeds support reproducibility but do not
        guarantee identical results across all hardware
        and software environments.
    """

    from tensorflow import keras

    # --------------------------------------------------------
    # VALIDATE INPUT CONFIGURATION
    # --------------------------------------------------------

    if (
        not isinstance(input_shape, (tuple, list))
        or len(input_shape) != 3
        or not all(
            isinstance(dim, Integral)
            and not isinstance(dim, bool)
            and dim > 0
            for dim in input_shape
        )
        or input_shape[-1] != 1
        or min(input_shape[:2]) < 22
    ):
        raise ValueError(
            "Expected grayscale input in the form "
            "(height, width, 1), with integer height "
            "and width of at least 22 pixels."
        )

    if (
        not isinstance(num_classes, Integral)
        or isinstance(num_classes, bool)
        or num_classes < 2
    ):
        raise ValueError(
            "num_classes must be an integer of at least 2."
        )

    keras.utils.set_random_seed(
        random_state
    )

    # --------------------------------------------------------
    # CONSTRUCT THE NEURAL NETWORK
    # --------------------------------------------------------

    model = keras.Sequential([

        keras.Input(
            shape=input_shape
        ),

        # Convolutional block 1

        keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu"
        ),

        keras.layers.MaxPooling2D(
            (2, 2)
        ),

        keras.layers.Dropout(
            0.25
        ),

        # Convolutional block 2

        keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu"
        ),

        keras.layers.MaxPooling2D(
            (2, 2)
        ),

        keras.layers.Dropout(
            0.25
        ),

        # Convolutional block 3

        keras.layers.Conv2D(
            128,
            (3, 3),
            activation="relu"
        ),

        keras.layers.MaxPooling2D(
            (2, 2)
        ),

        keras.layers.Dropout(
            0.25
        ),

        # Fully connected classification layers

        keras.layers.Flatten(),

        keras.layers.Dense(
            128,
            activation="relu"
        ),

        keras.layers.Dropout(
            0.50
        ),

        keras.layers.Dense(
            num_classes,
            activation="softmax"
        ),

    ], name="mammography_cnn")

    # --------------------------------------------------------
    # COMPILE THE NEURAL NETWORK
    # --------------------------------------------------------

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    return model


# ============================================================
# 5. CNN TRAINING CALLBACKS
# ============================================================

def build_cnn_callbacks():
    """
    Construct training callbacks for CNN optimisation.

    Early stopping:
        Monitors validation loss and restores the best weights.

    Learning-rate adjustment:
        Reduces the learning rate when validation loss
        stops improving.

    Notes:
        Validation data must be separate from the independent
        testing partition.

        Where multiple observations originate from the same
        patient or original image, training, validation and
        testing partitions should maintain group independence.
    """

    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ReduceLROnPlateau
    )

    return [

        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=5,
            min_lr=1e-6
        )
    ]
