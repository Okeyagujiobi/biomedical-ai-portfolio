
"""
Medical Image Feature Extraction Module

Project:
    Early Detection of Breast Cancer Using Machine Learning

Author:
    Okey Vitus Agujiobi, MSc, BEng, MBCS, MNSE

Institution:
    Edge Hill University, United Kingdom

Research Focus:
    Biomedical AI, Medical Imaging and Machine Learning Reliability

Description:
    Classical intensity descriptors, texture analysis,
    spatial gradient features and deep convolutional
    feature extraction for mammographic image analysis.

    Extends the original MSc VGG16 implementation through
    independently developed classical feature extraction methods.

    Intended for academic and technical research.
"""

import numpy as np

from .preprocessing import (
    normalise_image,
    resize_image,
    prepare_vgg16_image,
)


# ============================================================
# 1. TEXTURE IMAGE PREPARATION
# ============================================================

def prepare_texture_image(image, size=(128, 128)):
    """
    Prepare a fixed-size grayscale image for texture analysis.

    Output:
        Quantised 8-bit grayscale image.
    """
    scaled = resize_image(
        normalise_image(image),
        size
    )

    return np.rint(
        np.clip(scaled, 0, 1) * 255
    ).astype(np.uint8)


# ============================================================
# 2. STATISTICAL INTENSITY FEATURE EXTRACTION
# ============================================================

def extract_intensity_features(image):
    """
    Calculate first-order statistical intensity descriptors.

    These features characterise the distribution of
    normalised pixel intensities within an image.

    Output:
        Dictionary containing nine intensity features.
    """
    values = normalise_image(image).ravel()

    p10, p25, p75, p90 = np.percentile(
        values, [10, 25, 75, 90]
    )

    counts = np.histogram(
        values,
        bins=32,
        range=(0, 1)
    )[0]

    probabilities = (
        counts[counts > 0] / values.size
    )

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return {
        "intensity_mean": float(np.mean(values)),
        "intensity_std": float(np.std(values)),
        "intensity_median": float(np.median(values)),
        "intensity_p10": float(p10),
        "intensity_p25": float(p25),
        "intensity_p75": float(p75),
        "intensity_p90": float(p90),
        "intensity_iqr": float(p75 - p25),
        "intensity_entropy": float(entropy),
    }


# ============================================================
# 3. GLCM TEXTURE FEATURE EXTRACTION
# ============================================================

def extract_glcm_features(image):
    """
    Extract Grey-Level Co-occurrence Matrix features.

    The co-occurrence matrix characterises relationships
    between neighbouring grayscale intensities.

    Configuration:
        Grey levels: 32
        Distances: 1, 2 and 4 pixels
        Angles: 0, 45, 90 and 135 degrees

    Output:
        Twelve aggregated texture descriptors.
    """
    from skimage.feature import graycomatrix, graycoprops

    gray = prepare_texture_image(image)

    quantised = (
        gray.astype(np.uint16) // 8
    ).astype(np.uint8)

    matrix = graycomatrix(
        quantised,
        distances=[1, 2, 4],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=32,
        symmetric=True,
        normed=True,
    )

    features = {}

    properties = (
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
    )

    for prop in properties:

        values = graycoprops(matrix, prop)

        features[
            f"glcm_{prop.lower()}_mean"
        ] = float(np.mean(values))

        features[
            f"glcm_{prop.lower()}_std"
        ] = float(np.std(values))

    return features


# ============================================================
# 4. LOCAL BINARY PATTERN FEATURE EXTRACTION
# ============================================================

def extract_lbp_features(image):
    """
    Extract uniform Local Binary Pattern features.

    LBP investigates local relationships between a
    central pixel and neighbouring pixel intensities.

    Configuration:
        Sampling points: 8
        Radius: 1
        Method: Uniform

    Output:
        Ten normalised histogram features.
    """
    from skimage.feature import local_binary_pattern

    gray = prepare_texture_image(image)

    points, radius = 8, 1

    lbp = local_binary_pattern(
        gray,
        points,
        radius,
        method="uniform"
    )

    histogram = np.bincount(
        lbp.astype(np.int64).ravel(),
        minlength=points + 2
    ).astype(float)

    histogram /= histogram.sum()

    return {
        f"lbp_{i:02d}": float(value)
        for i, value in enumerate(histogram)
    }


# ============================================================
# 5. HISTOGRAM OF ORIENTED GRADIENTS
# ============================================================

def extract_hog_features(image):
    """
    Extract Histogram of Oriented Gradients features.

    HOG characterises local edge and gradient
    orientation distributions.

    Configuration:
        Image dimensions: 128 x 128
        Orientations: 9
        Pixels per cell: 16 x 16
        Cells per block: 2 x 2
        Block normalisation: L2-Hys

    Output:
        Fixed-length spatial gradient descriptor.
    """
    from skimage.feature import hog

    gray = prepare_texture_image(image)

    vector = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
        channel_axis=None,
    )

    return {
        f"hog_{i:04d}": float(value)
        for i, value in enumerate(vector)
    }


# ============================================================
# 6. COMBINED CLASSICAL FEATURE EXTRACTION
# ============================================================

def extract_classical_features(image):
    """
    Combine complementary intensity and texture features.

    Feature groups:
        - Statistical intensity descriptors
        - Grey-Level Co-occurrence Matrix
        - Local Binary Patterns
        - Histogram of Oriented Gradients

    Returns:
        Dictionary containing named numerical features.
    """
    features = {}

    extractors = (
        extract_intensity_features,
        extract_glcm_features,
        extract_lbp_features,
        extract_hog_features,
    )

    for extractor in extractors:
        features.update(extractor(image))

    return features


# ============================================================
# 7. VGG16 FEATURE EXTRACTOR INITIALISATION
# ============================================================

def build_vgg16_extractor(pooling=None):
    """
    Initialise an ImageNet-pretrained VGG16 feature extractor.

    Parameters:
        pooling:
            None - Retain the spatial convolutional feature map.
            avg  - Apply global average pooling.
            max  - Apply global maximum pooling.

    Expected feature dimensions:
        None: 25,088 after flattening.
        avg:  512.
        max:  512.

    The pretrained convolutional layers are frozen.

    Initialisation may require downloading ImageNet weights.
    """
    from tensorflow.keras.applications import VGG16

    if pooling not in (None, "avg", "max"):
        raise ValueError(
            "pooling must be None, 'avg' or 'max'."
        )

    model = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
        pooling=pooling,
    )

    model.trainable = False

    return model


# ============================================================
# 8. DEEP CONVOLUTIONAL FEATURE EXTRACTION
# ============================================================

def extract_vgg16_features(image, model):
    """
    Extract deep visual features using an existing VGG16 model.

    The default unpooled architecture corresponds to the
    25,088-dimensional representation investigated in the
    original MSc implementation.

    Returns:
        One-dimensional float32 feature vector.
    """
    prepared_image = prepare_vgg16_image(image)

    batch = np.expand_dims(
        prepared_image,
        axis=0
    )

    values = model.predict(
        batch,
        verbose=0
    )

    vector = np.asarray(
        values,
        dtype=np.float32
    ).reshape(-1)

    if not np.isfinite(vector).all():
        raise ValueError(
            "VGG16 returned non-finite features."
        )

    return vector
