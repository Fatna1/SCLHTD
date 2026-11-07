import numpy as np
from scipy.io import loadmat, savemat
from pathlib import Path


def recursive_filter_horizontal(image, domain_derivative, sigma):
    """
    One-dimensional domain-transform recursive filter.

    Direct translation of the horizontal recursive filtering
    procedure in Gastal and Oliveira (2011).
    """

    a = np.exp(-np.sqrt(2.0) / sigma)

    filtered = image.copy()

    # Feedback weights
    weights = a ** domain_derivative

    height, width = filtered.shape[:2]

    # Left -> Right
    for i in range(1, width):
        weight = weights[:, i]

        if filtered.ndim == 3:
            weight = weight[:, None]

        filtered[:, i, ...] += (
            weight *
            (filtered[:, i - 1, ...] - filtered[:, i, ...])
        )

    # Right -> Left
    for i in range(width - 2, -1, -1):
        weight = weights[:, i + 1]

        if filtered.ndim == 3:
            weight = weight[:, None]

        filtered[:, i, ...] += (
            weight *
            (filtered[:, i + 1, ...] - filtered[:, i, ...])
        )

    return filtered


def RF(image, sigma_s, sigma_r, num_iterations=3,
       joint_image=None):
    """
    Domain Transform Recursive Edge-Preserving Filter.

    Parameters
    ----------
    image : ndarray
        Detection map to filter.

    sigma_s : float
        Spatial standard deviation.

    sigma_r : float
        Range standard deviation.

    num_iterations : int
        Number of iterations.

    joint_image : ndarray
        Guidance image (first three PCA components).

    Returns
    -------
    filtered : ndarray
        Edge-filtered detection map.
    """

    # MATLAB double(img)
    I = np.asarray(image, dtype=np.float64).copy()

    if joint_image is not None:
        J = np.asarray(joint_image, dtype=np.float64)
    else:
        J = I.copy()

    # Check dimensions
    if I.shape[:2] != J.shape[:2]:
        raise ValueError(
            "Detection image and guidance image "
            "must have equal height and width."
        )

    if I.ndim != 2:
        raise ValueError("Detection map must be a 2D array.")

    if J.ndim == 2:
        J = J[:, :, None]

    if J.ndim != 3:
        raise ValueError("Guidance image must be 2D or 3D.")

    height, width, num_channels = J.shape

    # -------------------------------------------------
    # 1. Compute horizontal and vertical derivatives
    # -------------------------------------------------

    dIcdx = np.diff(J, axis=1)
    dIcdy = np.diff(J, axis=0)

    dIdx = np.zeros((height, width), dtype=np.float64)
    dIdy = np.zeros((height, width), dtype=np.float64)

    # L1 norm of neighboring guidance pixels
    for c in range(num_channels):
        dIdx[:, 1:] += np.abs(dIcdx[:, :, c])
        dIdy[1:, :] += np.abs(dIcdy[:, :, c])

    # Domain transform derivatives
    dHdx = 1.0 + (sigma_s / sigma_r) * dIdx
    dVdy = 1.0 + (sigma_s / sigma_r) * dIdy

    # Transpose vertical derivative
    dVdy = dVdy.T

    # -------------------------------------------------
    # 2. Recursive filtering
    # -------------------------------------------------

    N = num_iterations
    filtered = I.copy()

    sigma_H = sigma_s

    for i in range(N):

        # Iteration-specific spatial standard deviation
        sigma_H_i = (
            sigma_H
            * np.sqrt(3.0)
            * 2.0 ** (N - (i + 1))
            / np.sqrt(4.0 ** N - 1.0)
        )

        # Horizontal filtering
        filtered = recursive_filter_horizontal(
            filtered,
            dHdx,
            sigma_H_i
        )

        # Vertical filtering through transposition
        filtered = filtered.T

        filtered = recursive_filter_horizontal(
            filtered,
            dVdy,
            sigma_H_i
        )

        filtered = filtered.T

    return filtered


# Original detection output
detection_path = "result/Sandiego2.mat"

# PCA guidance image
pca_path = "data/Sandiego2/firstpca.mat"

# Separate filtered output
output_path = ("result/Sandiego2_filtered.mat"
)

detection_data = loadmat(detection_path)
detect = detection_data["detect"]

print("Detection shape:", detect.shape)

print("Loading PCA guidance image...")

pca_data = loadmat(pca_path)
firstpca = pca_data["firstpca"]

print("PCA shape:", firstpca.shape)

# Original MATLAB parameters
sigma_s = 5
sigma_r = 2
num_iterations = 3

print("Applying RF edge filtering...")

result = RF(
    image=detect,
    sigma_s=sigma_s,
    sigma_r=sigma_r,
    num_iterations=num_iterations,
    joint_image=firstpca
)

# Save without overwriting original detection output
savemat(
    output_path,
    {"result": result}
)

print("--------------------------------")
print("Edge filtering completed.")
print("Filtered shape:", result.shape)
print("Output:", output_path)
print("Minimum:", np.min(result))
print("Maximum:", np.max(result))
print("--------------------------------")
