
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from pathlib import Path
from sklearn.metrics import roc_curve, auc

# 1. PROJECT PATH

PROJECT_DIR = Path(__file__).resolve().parents[1]

detection_path = "./result/Sandiego2.mat"

groundtruth_path = "data/Sandiego2/groundtruth.mat"

output_path = "./result/Sandiego2_2D_ROC.png"


# 2. LOAD DETECTION MAP

print("Loading detection map...")

detection_data = loadmat(detection_path)

detect = np.asarray(
    detection_data["detect"],
    dtype=np.float64
)

print("Detection shape:", detect.shape)

# 3. LOAD GROUND TRUTH

print("Loading ground truth...")

gt_data = loadmat(groundtruth_path)

print(
    "Available ground truth variables:",
    [k for k in gt_data.keys() if not k.startswith("__")]
)

if "gt" in gt_data:
    groundtruth = gt_data["gt"]
elif "groundtruth" in gt_data:
    groundtruth = gt_data["groundtruth"]
else:
    raise KeyError("Ground truth variable not found.")

groundtruth = np.squeeze(groundtruth)

print("Ground truth shape:", groundtruth.shape)

# 4. CHECK DIMENSION

if detect.shape != groundtruth.shape:
    raise ValueError(
        "Detection map and ground truth dimensions differ."
    )

# 5. PREPARE DAT

# Binary ground truth:
# Target = 1
# Background = 0

labels = (groundtruth > 0).astype(np.uint8)

# Flatten detection map and labels
scores = detect.ravel()
labels = labels.ravel()

if not np.all(np.isfinite(scores)):
    raise ValueError("Detection map contains NaN or Inf.")

if np.unique(labels).size != 2:
    raise ValueError("Ground truth must contain both classes.")

print("Target pixels:", np.sum(labels == 1))
print("Background pixels:", np.sum(labels == 0))

# 6. CALCULATE ROC AND AU

print("Calculating ROC curve...")

fpr, tpr, thresholds = roc_curve(
    labels,
    scores,
    pos_label=1
)

roc_auc = auc(fpr, tpr)

print("--------------------------------")
print("ROC evaluation")
print("AUC:", roc_auc)
print("Number of thresholds:", len(thresholds))
print("--------------------------------")

# 7. PLOT 2D RO

fig, ax = plt.subplots(figsize=(8, 6))

# SCLHTD ROC curve
ax.plot(
    fpr,
    tpr,
    color="red",
    linewidth=2,
    label=f"SCLHTD (AUC = {roc_auc:.4f})"
)

# Reference diagonal
ax.plot(
    [1e-5, 1],
    [0, 1],
    color="gray",
    linestyle="--",
    linewidth=1
)

# Logarithmic PF axis
ax.set_xscale("log")

ax.set_xlim(1e-5, 1)
ax.set_ylim(0, 1)

# Axis labels matching the paper
ax.set_xlabel(r"$P_F$", fontsize=14)
ax.set_ylabel(r"$P_D$", fontsize=14)

ax.set_title(
    "ROC Curve - Sandiego2",
    fontsize=14
)

ax.legend(loc="lower right", fontsize=10)

ax.grid(
    True,
    which="both",
    linestyle="-",
    linewidth=0.5,
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    output_path,
    dpi=600,
    bbox_inches="tight"
)

plt.show()


print("2D ROC completed successfully")
print("Dataset: Sandiego2")
print("Method: SCLHTD")
print("Detection: Edge-filtered result")
print(f"AUC: {roc_auc:.6f}")
print("Output:", output_path)

