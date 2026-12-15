"""
How to use this file:
  1. Run this script RIGHT NOW before changing anything!
     Look at the confusion matrices: notice how "Ball" and "Cookie" get
     confused because both are round and reddish-brown!
  2. Complete the 3 tiny TODOs below (only ~6 lines of code total!).
  3. Watch the confusion matrices clean up and answer the 3 short questions.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from utility import generate_dataset, plot_results, plot_comparison

# ===========================================================================
# STEP 1: DATASET (PROVIDED - DO NOT EDIT)
# ===========================================================================
# 3 classes (40 images each):
#   - Ball   : Round, red/dark-red, smooth
#   - Cookie : Round, brown, bumpy chocolate chips (high texture roughness!)
#   - Star   : Spiky 5-point star, yellow, strong directional edges

CLASS_NAMES = ["Ball", "Cookie", "Star"]
SAMPLES_PER_CLASS = 10

images, labels = generate_dataset()

y = np.array(labels)


# ===========================================================================
# STEP 2: EXTRACT FEATURES (SHAPE, COLOUR, TEXTURE, HOG)
# ===========================================================================
features = []

for img in images:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)

    # 1) SHAPE: Roundness (provided)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True) + 1e-6
    roundness = (4.0 * np.pi * area) / (perimeter**2)

    # 2) COLOUR: Redness (provided)
    mean_bgr = cv2.mean(img, mask=mask)
    redness = mean_bgr[2] - mean_bgr[0]

    # -----------------------------------------------------------------------
    # TODO 1 (1 line): Measure TEXTURE (Roughness) inside the object mask!
    # Replace `0.0` with the standard deviation of `gray[mask > 0]`:
    #   roughness = float(np.std(gray[mask > 0]))
    # -----------------------------------------------------------------------
    roughness = 0.0  # <-- EDIT THIS LINE

    # 4) HOG: 8-bin edge direction histogram (provided)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog_hist, _ = np.histogram(ang % 180.0, bins=8, range=(0.0, 180.0), weights=mag)
    hog_hist = hog_hist / (np.sum(hog_hist) + 1e-6)

    features.append([roundness, redness, roughness] + hog_hist.tolist())

X = np.array(features, dtype=np.float32)


# ===========================================================================
# STEP 3: TRAIN / TEST SPLIT & FEATURE SCALING
# ===========================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# TODO 2 (3 lines): Scale features with StandardScaler!
# Right now features are NOT scaled, so Redness (0..200) dominates Roundness (0..1).
# Replace the two lines below with:
#   scaler = StandardScaler()
#   X_train_scaled = scaler.fit_transform(X_train)
#   X_test_scaled = scaler.transform(X_test)
# ---------------------------------------------------------------------------
X_train_scaled = X_train  # <-- EDIT THIS
X_test_scaled = X_test  # <-- EDIT THIS


# ===========================================================================
# STEP 4: TRAIN & COMPARE MODELS
# ===========================================================================
# 1) Nearest Neighbour (provided)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)
pred_knn = knn.predict(X_test_scaled)

# 2) K-Means Clustering (provided - unsupervised grouping without labels)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
train_groups = kmeans.fit_predict(X_train_scaled)
test_groups = kmeans.predict(X_test_scaled)
group_to_class = [
    int(np.bincount(y_train[train_groups == g]).argmax()) for g in range(3)
]
pred_kmeans = np.array([group_to_class[g] for g in test_groups])

# ---------------------------------------------------------------------------
# TODO 3 (3 lines): Train a Linear SVM classifier!
# Replace the placeholder `pred_svm` with:
#   svm = SVC(kernel="linear", random_state=42)
#   svm.fit(X_train_scaled, y_train)
#   pred_svm = svm.predict(X_test_scaled)
# ---------------------------------------------------------------------------
pred_svm = np.zeros_like(y_test)  # <-- EDIT THESE LINES

acc_knn = accuracy_score(y_test, pred_knn) * 100
acc_kmeans = accuracy_score(y_test, pred_kmeans) * 100
acc_svm = accuracy_score(y_test, pred_svm) * 100

print("\n=== TEST SET ACCURACY ===")
print(f"1. Nearest Neighbour (k=3) : {acc_knn:.1f}%")
print(f"2. K-Means (Unsupervised)  : {acc_kmeans:.1f}%")
print(f"3. Linear SVM              : {acc_svm:.1f}%")


# ===========================================================================
# STEP 5: PLOT CONFUSION MATRICES (PROVIDED)
# ===========================================================================
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
results = [
    (f"k-NN (Acc: {acc_knn:.1f}%)", pred_knn),
    (f"K-Means (Acc: {acc_kmeans:.1f}%)", pred_kmeans),
    (f"Linear SVM (Acc: {acc_svm:.1f}%)", pred_svm),
]

for col, (title, preds) in enumerate(results):
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=axes[col], colorbar=False, cmap="Blues")
    axes[col].set_title(title, fontweight="bold")

plt.tight_layout()
plt.show()


# ===========================================================================
# CHECK YOUR UNDERSTANDING (DISCUSS OR WRITE ANSWERS AS COMMENTS)
# ===========================================================================
# Q1: Before completing TODO 1 (when roughness = 0), which two classes were
#     confused in the confusion matrix, and why?
#
# Q2: Why did accuracy improve after completing TODO 2 (StandardScaler)?
#
# Q3: Why does K-Means sometimes score lower than k-NN and Linear SVM even
#     when given the exact same features? (Hint: Does K-Means see `y_train`?)
