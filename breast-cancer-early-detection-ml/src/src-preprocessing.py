
"""
Medical Image Preprocessing Module

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Medical Imaging and Machine Learning Reliability

Description:
    Reusable image loading, validation, normalisation and
    preprocessing functions for MIAS and INbreast mammographic
    imaging experiments.

    This module extends the original MSc implementation and supports
    classical machine learning, convolutional neural networks and
    VGG16 transfer learning.

    Intended for academic and technical research.
"""

from pathlib import Path

import numpy as np
from PIL import Image


# ============================================================
# 1. IMAGE VALIDATION
# ============================================================

def validate_image(image):
    """
    Validate a grayscale image and return a float32 array.

    Requirements:
        - Two-dimensional image.
        - Non-empty pixel array.
        - Finite numerical values.
    """
    values = np.asarray(image, dtype=np.float32)

    if values.ndim != 2 or values.size == 0:
        raise ValueError(
            "Expected a non-empty, two-dimensional image."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Image contains non-finite values."
        )

    return values


# ============================================================
# 2. MIAS PGM IMAGE LOADING
# ============================================================

def load_pgm(path):
    """
    Load a grayscale MIAS PGM image while preserving
    its original intensity range.
    """
    path = Path(path)

    if path.suffix.lower() != ".pgm":
        raise ValueError("Expected a .pgm image.")

    with Image.open(path) as image:
        return validate_image(np.asarray(image))


# ============================================================
# 3. INBREAST DICOM IMAGE LOADING
# ============================================================

def load_dicom(path):
    """
    Load a single-frame grayscale DICOM image.

    Supports:
        - MONOCHROME1
        - MONOCHROME2
        - Modality LUT and intensity transformation

    Requires pydicom and an appropriate pixel decoder
    for the supplied DICOM transfer syntax.
    """
    import pydicom
    from pydicom.pixels import apply_modality_lut

    dataset = pydicom.dcmread(str(path))

    photometric = str(
        dataset.get("PhotometricInterpretation", "")
    )

    if photometric not in {"MONOCHROME1", "MONOCHROME2"}:
        raise ValueError(
            "Only monochrome DICOM images are supported."
        )

    raw_pixels = dataset.pixel_array

    validate_image(raw_pixels)

    pixels = validate_image(
        apply_modality_lut(raw_pixels, dataset)
    )

    if photometric == "MONOCHROME1":
        pixels = pixels.max() - pixels + pixels.min()

    return validate_image(pixels)


# ============================================================
# 4. PIXEL INTENSITY NORMALISATION
# ============================================================

def normalise_image(image):
    """
    Apply per-image min-max intensity normalisation.

    Output intensity range:
        0.0 to 1.0
    """
    values = validate_image(image)

    lower = float(values.min())
    upper = float(values.max())

    if upper == lower:
        raise ValueError(
            "Constant-intensity image cannot be normalised."
        )

    normalised = (
        (values.astype(np.float64) - lower)
        / (upper - lower)
    )

    return normalised.astype(np.float32)


# ============================================================
# 5. CONFIGURABLE IMAGE RESIZING
# ============================================================

def resize_image(image, size=(64, 64)):
    """
    Resize a grayscale image using bilinear interpolation.

    Parameters:
        image: Two-dimensional numerical image.
        size: Target dimensions as (height, width).
    """
    height, width = size

    if (
        not isinstance(height, int)
        or not isinstance(width, int)
        or min(height, width) <= 0
    ):
        raise ValueError(
            "Image dimensions must be positive integers."
        )

    values = validate_image(image)

    resized = Image.fromarray(values).resize(
        (width, height),
        resample=Image.Resampling.BILINEAR
    )

    return validate_image(np.asarray(resized))


# ============================================================
# 6. CLASSICAL MACHINE LEARNING FEATURES
# ============================================================

def prepare_classical_features(image, size=(64, 64)):
    """
    Prepare flattened image features for classical ML.

    Default output:
        4,096-dimensional feature vector.

    Suitable for:
        - Random Forest
        - XGBoost
        - Support Vector Machines
        - K-Nearest Neighbours
        - Logistic Regression
    """
    normalised = normalise_image(image)

    resized = resize_image(normalised, size)

    return resized.reshape(-1)


# ============================================================
# 7. CONVOLUTIONAL NEURAL NETWORK PREPROCESSING
# ============================================================

def prepare_cnn_image(image, size=(64, 64)):
    """
    Prepare a normalised grayscale image for a CNN.

    Default output shape:
        (64, 64, 1)

    Alternative INbreast configuration:
        (224, 224, 1)
    """
    normalised = normalise_image(image)

    resized = resize_image(normalised, size)

    return resized[..., np.newaxis]


# ============================================================
# 8. VGG16 TRANSFER LEARNING PREPROCESSING
# ============================================================

def prepare_vgg16_image(image):
    """
    Prepare a grayscale mammogram for pretrained VGG16.

    Processing stages:
        1. Intensity normalisation.
        2. Resizing to 224 x 224 pixels.
        3. Conversion to three identical channels.
        4. Restoration to the 0-255 intensity range.
        5. Application of VGG16-specific preprocessing.

    Output shape:
        (224, 224, 3)
    """
    from tensorflow.keras.applications.vgg16 import (
        preprocess_input
    )

    normalised = normalise_image(image)

    grayscale = resize_image(
        normalised,
        size=(224, 224)
    )

    rgb = np.repeat(
        grayscale[..., np.newaxis],
        repeats=3,
        axis=-1
    )

    return preprocess_input(
        (rgb * 255.0).astype(np.float32)
    )
