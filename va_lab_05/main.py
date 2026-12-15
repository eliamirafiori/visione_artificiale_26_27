import cv2
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from utility import generate_dataset, plot_results, plot_comparison

# ===========================================================================
# STEP 1: CREATE 300 SIMPLE OBJECT IMAGES (3 CLASSES)
# ===========================================================================
CLASS_NAMES = ["Ball", "Cookie", "Star"]
SAMPLES_PER_CLASS = 10

images, labels = generate_dataset()

y = np.array(labels)


# ===========================================================================
# STEP 2: TURN EACH IMAGE INTO 11 HUMAN-UNDERSTANDABLE FEATURES
# ===========================================================================
features = []

for img in images:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)

    # 1) SHAPE: Roundness (1.0 = perfect circle, < 0.6 = star)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True) + 1e-6
    roundness = (4.0 * np.pi * area) / (perimeter**2)

    # 2) COLOUR: Average (Red - Blue) inside the object
    mean_bgr = cv2.mean(img, mask=mask)
    redness = mean_bgr[2] - mean_bgr[0]

    # 3) TEXTURE: Brightness variation inside the object (smooth vs. bumpy)
    roughness = float(np.std(gray[mask > 0]))

    # 4) HOG: 8-bin edge direction histogram (0 to 180 degrees)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog_hist, _ = np.histogram(ang % 180.0, bins=8, range=(0.0, 180.0), weights=mag)
    hog_hist = hog_hist / (np.sum(hog_hist) + 1e-6)

    features.append([roundness, redness, roughness] + hog_hist.tolist())

X = np.array(features, dtype=np.float32)

print("=== SAMPLE FEATURE VALUES (1 EXAMPLE PER CLASS) ===")
print(f"{'Class':<8} | {'Roundness':>9} | {'Redness':>8} | {'Roughness':>9}")
print("-" * 44)
for c_id, name in enumerate(CLASS_NAMES):
    idx = c_id * SAMPLES_PER_CLASS
    print(f"{name:<8} | {X[idx, 0]:9.2f} | {X[idx, 1]:8.1f} | {X[idx, 2]:9.1f}")


# ===========================================================================
# STEP 3: SPLIT DATA (TRAIN vs TEST) & SCALE FEATURES
# ===========================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ===========================================================================
# STEP 4: TRAIN 3 CLASSICAL MODELS
# ===========================================================================
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)
pred_knn = knn.predict(X_test_scaled)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
train_groups = kmeans.fit_predict(X_train_scaled)
test_groups = kmeans.predict(X_test_scaled)
group_to_class = [
    int(np.bincount(y_train[train_groups == g]).argmax()) for g in range(3)
]
pred_kmeans = np.array([group_to_class[g] for g in test_groups])

svm = SVC(kernel="linear", random_state=42)
svm.fit(X_train_scaled, y_train)
pred_svm = svm.predict(X_test_scaled)

acc_knn = accuracy_score(y_test, pred_knn) * 100
acc_kmeans = accuracy_score(y_test, pred_kmeans) * 100
acc_svm = accuracy_score(y_test, pred_svm) * 100

print("\n=== TEST ACCURACY ===")
print(f"1. Nearest Neighbour (k=3) : {acc_knn:.1f}%")
print(f"2. K-Means (Unsupervised)  : {acc_kmeans:.1f}%")
print(f"3. Linear SVM              : {acc_svm:.1f}%")


# ===========================================================================
# STEP 5: VISUALIZE FEATURES & CONFUSION MATRICES
# ===========================================================================
plot_results(
    images, X, y, y_test, acc_knn, pred_knn, acc_kmeans, pred_kmeans, acc_svm, pred_svm
)

plot_comparison(
    X_train_scaled,
    X_test_scaled,
    knn,
    group_to_class,
    kmeans,
    svm,
    y_train,
    y_test,
    pred_knn,
    pred_kmeans,
    pred_svm,
)
