import cv2
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

CLASS_NAMES = ["Ball", "Cookie", "Star"]
SAMPLES_PER_CLASS = 100
IMG_SIZE = 64


def generate_dataset(): 
    rng = np.random.default_rng(42)

    images = []
    labels = []

    for class_id, name in enumerate(CLASS_NAMES):
        for _ in range(SAMPLES_PER_CLASS):
            img = np.full((IMG_SIZE, IMG_SIZE, 3), 235, dtype=np.uint8)
            cx = 32 + int(rng.integers(-3, 4))
            cy = 32 + int(rng.integers(-3, 4))

            if name == "Ball":
                red_shade = int(rng.integers(180, 240))
                cv2.circle(img, (cx, cy), 20, (40, 45, red_shade), -1)

            elif name == "Cookie":
                cv2.circle(img, (cx, cy), 20, (70, 120, 165), -1)
                for _ in range(10):
                    dx = int(rng.integers(-11, 12))
                    dy = int(rng.integers(-11, 12))
                    cv2.circle(img, (cx + dx, cy + dy), 2, (25, 35, 55), -1)

            elif name == "Star":
                start_angle = float(rng.uniform(0, 2 * np.pi))
                points = []
                for i in range(10):
                    radius = 24 if i % 2 == 0 else 10
                    angle = start_angle + i * (np.pi / 5)
                    points.append(
                        [
                            int(cx + radius * np.cos(angle)),
                            int(cy + radius * np.sin(angle)),
                        ]
                    )
                cv2.fillPoly(img, [np.array(points, dtype=np.int32)], (40, 210, 240))

            noise = rng.integers(-6, 7, size=(IMG_SIZE, IMG_SIZE, 3))
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            images.append(img)
            labels.append(class_id)

    return images, labels


def plot_results(
    images, X, y, y_test, acc_knn, pred_knn, acc_kmeans, pred_kmeans, acc_svm, pred_svm
):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    sample_strip = np.hstack([images[i * SAMPLES_PER_CLASS] for i in range(3)])
    axes[0, 0].imshow(cv2.cvtColor(sample_strip, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("1. Dataset: Ball | Cookie | Star", fontweight="bold")
    axes[0, 0].axis("off")

    colors_plot = ["crimson", "saddlebrown", "goldenrod"]
    for c_id, name in enumerate(CLASS_NAMES):
        axes[0, 1].scatter(
            X[y == c_id, 0],
            X[y == c_id, 2],
            label=name,
            color=colors_plot[c_id],
            alpha=0.8,
            s=45,
        )
    axes[0, 1].set_title("2. Feature Space: Shape vs. Texture", fontweight="bold")
    axes[0, 1].set_xlabel("Shape: Roundness (1.0 = Circle)")
    axes[0, 1].set_ylabel("Texture: Roughness (Std)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    angles_deg = np.arange(0, 180, 22.5)
    for c_id, name in enumerate(CLASS_NAMES):
        axes[0, 2].plot(
            angles_deg,
            X[y == c_id, 3:].mean(axis=0),
            marker="o",
            label=name,
            color=colors_plot[c_id],
        )
    axes[0, 2].set_title("3. HOG: Edge Orientation Profile", fontweight="bold")
    axes[0, 2].set_xlabel("Edge Angle (Degrees)")
    axes[0, 2].set_ylabel("Normalized Strength")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    results = [
        (f"k-NN (Acc: {acc_knn:.1f}%)", pred_knn),
        (f"K-Means (Acc: {acc_kmeans:.1f}%)", pred_kmeans),
        (f"Linear SVM (Acc: {acc_svm:.1f}%)", pred_svm),
    ]
    for col, (title, preds) in enumerate(results):
        cm = confusion_matrix(y_test, preds)
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(
            ax=axes[1, col], colorbar=False, cmap="Blues"
        )
        axes[1, col].set_title(title, fontweight="bold")

    plt.tight_layout()
    plt.show()


def plot_comparison(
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
):
    pca = PCA(n_components=2, random_state=42)
    X_train_2d = pca.fit_transform(X_train_scaled)
    X_test_2d = pca.transform(X_test_scaled)

    x_min, x_max = X_train_2d[:, 0].min() - 0.8, X_train_2d[:, 0].max() + 0.8
    y_min, y_max = X_train_2d[:, 1].min() - 0.8, X_train_2d[:, 1].max() + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))
    grid_11d = pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])

    Z_knn = knn.predict(grid_11d).reshape(xx.shape)
    Z_kmeans = np.array([group_to_class[g] for g in kmeans.predict(grid_11d)]).reshape(
        xx.shape
    )
    Z_svm = svm.predict(grid_11d).reshape(xx.shape)

    bg_cmap = ListedColormap(["#ffcccc", "#e6ccb3", "#fff5b3"])
    dot_colors = ["crimson", "saddlebrown", "goldenrod"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    models = [
        ("1. k-Nearest Neighbours (k=3)", Z_knn, pred_knn),
        ("2. K-Means Clustering (K=3)", Z_kmeans, pred_kmeans),
        ("3. Linear SVM (Straight Lines)", Z_svm, pred_svm),
    ]

    for idx, (title, Z_grid, preds) in enumerate(models):
        ax = axes[idx]
        ax.contourf(
            xx, yy, Z_grid, levels=[-0.5, 0.5, 1.5, 2.5], cmap=bg_cmap, alpha=0.65
        )
        ax.contour(
            xx,
            yy,
            Z_grid,
            levels=[0.5, 1.5],
            colors="dimgray",
            linewidths=1.0,
            linestyles="--",
        )

        # 90 training images (small circles)
        for c_id, name in enumerate(CLASS_NAMES):
            ax.scatter(
                X_train_2d[y_train == c_id, 0],
                X_train_2d[y_train == c_id, 1],
                color=dot_colors[c_id],
                label=f"{name} (train)" if idx == 0 else None,
                s=32,
                alpha=0.75,
            )

        # 30 test images (larger stars)
        for c_id, name in enumerate(CLASS_NAMES):
            idx_c = y_test == c_id
            ax.scatter(
                X_test_2d[idx_c, 0],
                X_test_2d[idx_c, 1],
                color=dot_colors[c_id],
                edgecolors="black",
                linewidths=1.0,
                marker="*",
                s=130,
                label="Test Image" if (idx == 0 and c_id == 0) else None,
            )

        # Circle any misclassified test image in red
        wrong = preds != y_test
        if np.any(wrong):
            ax.scatter(
                X_test_2d[wrong, 0],
                X_test_2d[wrong, 1],
                facecolors="none",
                edgecolors="red",
                linewidths=2.2,
                s=230,
                label="Misclassified",
            )

        # Show K-Means cluster centers
        if "K-Means" in title:
            centers_2d = pca.transform(kmeans.cluster_centers_)
            ax.scatter(
                centers_2d[:, 0],
                centers_2d[:, 1],
                marker="X",
                s=180,
                color="black",
                edgecolors="white",
                linewidths=1.2,
                label="K-Means Center",
            )

        acc = accuracy_score(y_test, preds) * 100
        ax.set_title(f"{title}\nTest Accuracy: {acc:.1f}%", fontweight="bold")
        ax.set_xlabel("Feature Summary Axis 1 (PCA)")
        if idx == 0:
            ax.set_ylabel("Feature Summary Axis 2 (PCA)")
        ax.grid(True, alpha=0.25)

    fig.legend(loc="upper center", ncol=6, frameon=True, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show()
