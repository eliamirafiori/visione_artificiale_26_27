"""
Laboratorio 4: Benchmark di Segmentazione

Dipendenze:
    pip install numpy opencv-python matplotlib
"""

import time
import cv2
import matplotlib.pyplot as plt
import numpy as np

# ===========================================================================
# 1. CREAZIONE DELLA SCENA BENCHMARK E DELLA GROUND TRUTH
# ===========================================================================
# Obiettivo del benchmark: segmentare i 3 dischi arancioni (target) su un
# nastro trasportatore con illuminazione non uniforme e oggetti distrattori.

altezza, larghezza = 400, 600
rng = np.random.default_rng(42)

# Sfondo con forte gradiente di illuminazione da sinistra (scuro) a destra (chiaro)
gradiente_x = np.linspace(30, 185, larghezza, dtype=np.float32)
sfondo = np.tile(gradiente_x, (altezza, 1))
immagine = np.stack([sfondo * 0.95, sfondo * 1.00, sfondo * 0.90], axis=-1).astype(
    np.uint8
)

# Aggiungiamo leggero rumore del sensore
rumore = rng.integers(-6, 7, size=(altezza, larghezza, 3))
immagine = np.clip(immagine.astype(np.int16) + rumore, 0, 255).astype(np.uint8)

# Maschera Ground Truth binaria (0 = sfondo/distrattori, 255 = oggetti target)
gt_mask = np.zeros((altezza, larghezza), dtype=np.uint8)

# Target 1 e Target 2: due dischi arancioni che si toccano a sinistra (test per Watershed)
cv2.circle(immagine, (140, 210), 50, (30, 145, 240), -1)
cv2.circle(immagine, (225, 210), 50, (30, 145, 240), -1)
cv2.circle(gt_mask, (140, 210), 50, 255, -1)
cv2.circle(gt_mask, (225, 210), 50, 255, -1)

# Target 3: disco arancione parzialmente in ombra al centro-destra (test per Otsu/K-Means)
cv2.circle(immagine, (375, 245), 48, (18, 82, 138), -1)
cv2.circle(gt_mask, (375, 245), 48, 255, -1)

# Distrattore: oggetto blu brillante in alto a destra (non è un target -> GT = 0)
cv2.circle(immagine, (490, 95), 42, (235, 165, 30), -1)

# Leggera sfocatura ottica per rendere i bordi realistici
immagine = cv2.GaussianBlur(immagine, (3, 3), 0.8)
gt_bool = gt_mask > 0

print("[INFO] Scena benchmark creata (400x600) con 3 oggetti target e 1 distrattore.")


# ===========================================================================
# 2. METODO 1: SOGLIATURA GLOBALE DI OTSU
# ===========================================================================
t0 = time.perf_counter()
gray = cv2.cvtColor(immagine, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
soglia_otsu, mask_otsu = cv2.threshold(
    blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)
tempo_otsu = (time.perf_counter() - t0) * 1000.0


# ===========================================================================
# 3. METODO 2: SOGLIATURA ADATTIVA GAUSSIANA (ADAPTIVE THRESHOLDING)
# ===========================================================================
t0 = time.perf_counter()
mask_adaptive = cv2.adaptiveThreshold(
    blurred,
    maxValue=255,
    adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    thresholdType=cv2.THRESH_BINARY,
    blockSize=35,
    C=-6,
)
# Pulizia morfologica minima dei micro-puntini di rumore
kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
mask_adaptive = cv2.morphologyEx(mask_adaptive, cv2.MORPH_OPEN, kernel_3)
tempo_adaptive = (time.perf_counter() - t0) * 1000.0


# ===========================================================================
# 4. METODO 3: SEGMENTAZIONE NEL DOMINIO COLORE HSV
# ===========================================================================
t0 = time.perf_counter()
hsv = cv2.cvtColor(immagine, cv2.COLOR_BGR2HSV)
# In OpenCV Hue va da 0 a 179: l'arancione sta tra 8 e 25 (sia illuminato sia in ombra)
lower_arancione = np.array([8, 110, 70], dtype=np.uint8)
upper_arancione = np.array([25, 255, 255], dtype=np.uint8)
mask_hsv = cv2.inRange(hsv, lower_arancione, upper_arancione)

kernel_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, kernel_5)
mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_CLOSE, kernel_5)
tempo_hsv = (time.perf_counter() - t0) * 1000.0


# ===========================================================================
# 5. METODO 4: CLUSTERING K-MEANS NELLO SPAZIO COLORE BGR (K = 4)
# ===========================================================================
t0 = time.perf_counter()
pixel_bgr = immagine.reshape((-1, 3)).astype(np.float32)
criteri = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
K = 4
_, labels_km, centri_km = cv2.kmeans(
    data=pixel_bgr,
    K=K,
    bestLabels=None,
    criteria=criteri,
    attempts=5,
    flags=cv2.KMEANS_PP_CENTERS,
)

# Immagine quantizzata nei K colori dominanti
img_kmeans = np.uint8(centri_km)[labels_km.flatten()].reshape(immagine.shape)
labels_2d = labels_km.reshape((altezza, larghezza))

# Selezioniamo automaticamente il cluster con colore più vicino all'arancione target
target_bgr = np.array([30, 145, 240], dtype=np.float32)
distanze_centri = np.linalg.norm(centri_km - target_bgr, axis=1)
cluster_target = int(np.argmin(distanze_centri))
mask_kmeans = np.where(labels_2d == cluster_target, 255, 0).astype(np.uint8)
mask_kmeans = cv2.morphologyEx(mask_kmeans, cv2.MORPH_OPEN, kernel_5)
tempo_kmeans = (time.perf_counter() - t0) * 1000.0


# ===========================================================================
# 6. METODO 5: MARKER-CONTROLLED WATERSHED (SEPARAZIONE ISTANZE)
# ===========================================================================
t0 = time.perf_counter()
# Partiamo dalla maschera HSV pulita per separare i due dischi adiacenti
sure_bg = cv2.dilate(mask_hsv, kernel_5, iterations=3)

# La Distance Transform misura la distanza di ogni pixel dal bordo più vicino:
# i picchi locali corrispondono ai centri dei 3 dischi!
dist_transform = cv2.distanceTransform(mask_hsv, cv2.DIST_L2, maskSize=5)
_, sure_fg = cv2.threshold(dist_transform, 0.70 * dist_transform.max(), 255, 0)
sure_fg = np.uint8(sure_fg)

# Regione incerta attorno ai bordi dove Watershed traccerà lo spartiacque
unknown = cv2.subtract(sure_bg, sure_fg)

# Etichettiamo i nuclei interni (0 = incerto, 1 = sfondo, 2+ = singole istanze)
num_comp, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0

markers = cv2.watershed(immagine.copy(), markers)
# Tutti i pixel con marker >= 2 appartengono agli oggetti segmentati (-1 è il bordo)
mask_watershed = np.where(markers >= 2, 255, 0).astype(np.uint8)
istanze_watershed = max(0, num_comp - 1)
tempo_watershed = (time.perf_counter() - t0) * 1000.0

# Visualizzazione a colori delle istanze trovate da Watershed
vis_watershed = immagine.copy()
colori_istanze = [(60, 220, 90), (240, 180, 40), (220, 70, 220), (60, 220, 240)]
for obj_id in range(2, num_comp + 1):
    col = colori_istanze[(obj_id - 2) % len(colori_istanze)]
    vis_watershed[markers == obj_id] = (
        0.45 * vis_watershed[markers == obj_id] + 0.55 * np.array(col)
    ).astype(np.uint8)
vis_watershed[markers == -1] = (0, 0, 255)  # Linea di spartiacque in rosso


# ===========================================================================
# 7. CALCOLO QUANTITATIVO DI IoU, PRECISION, RECALL E CONTEGGIO ISTANZE
# ===========================================================================
# Formule:
#   TP = pixel predetti 1 e GT 1   | FP = pixel predetti 1 ma GT 0
#   FN = pixel predetti 0 ma GT 1
#   IoU       = TP / (TP + FP + FN)
#   Precision = TP / (TP + FP)   -> quanto sono affidabili i pixel predetti
#   Recall    = TP / (TP + FN)   -> quanta parte dell'oggetto reale è trovata

risultati = []
metodi = [
    ("1. Otsu Globale", mask_otsu, tempo_otsu, None),
    ("2. Adaptive Gauss.", mask_adaptive, tempo_adaptive, None),
    ("3. Colore HSV", mask_hsv, tempo_hsv, None),
    ("4. K-Means (K=4)", mask_kmeans, tempo_kmeans, None),
    ("5. Watershed", mask_watershed, tempo_watershed, istanze_watershed),
]

print("\n" + "=" * 82)
print(
    f"{'Metodo':<20} | {'IoU':>6} | {'Prec.':>6} | {'Recall':>6} | {'Istanze':>7} | {'Tempo':>8}"
)
print("-" * 82)

for nome, maschera_pred, tempo_ms, n_ist_override in metodi:
    pred_bool = maschera_pred > 0

    tp = int(np.sum(pred_bool & gt_bool))
    fp = int(np.sum(pred_bool & (~gt_bool)))
    fn = int(np.sum((~pred_bool) & gt_bool))

    iou = tp / (tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    # Contiamo le componenti connesse rilevate (escludendo micro-rumore < 50 px)
    if n_ist_override is not None:
        n_istanze = n_ist_override
    else:
        num_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(maschera_pred)
        n_istanze = sum(
            1 for lbl in range(1, num_cc) if stats_cc[lbl, cv2.CC_STAT_AREA] >= 50
        )

    risultati.append((nome, maschera_pred, iou, precision, recall, n_istanze))
    print(
        f"{nome:<20} | {iou:6.3f} | {precision:6.3f} | {recall:6.3f} | "
        f"{n_istanze:>4d}/3  | {tempo_ms:6.1f} ms"
    )

print("=" * 82)


# ===========================================================================
# 8. VISUALIZZAZIONE COMPARATIVA E MAPPE DI ERRORE (FAILURE ANALYSIS)
# ===========================================================================
# Codice colori delle mappe di errore (riga inferiore):
#   - Verde  = True Positive  (TP: oggetto correttamente segmentato)
#   - Rosso  = False Positive (FP: sfondo o distrattore scambiato per target)
#   - Blu    = False Negative (FN: parte dell'oggetto reale persa)

fig, axes = plt.subplots(2, 6, figsize=(17, 6.2))

# Colonna 0: Input e Ground Truth
axes[0, 0].imshow(cv2.cvtColor(immagine, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Input (Gradiente + Ombra)", fontsize=9, fontweight="bold")
axes[0, 0].axis("off")

axes[1, 0].imshow(gt_mask, cmap="gray")
axes[1, 0].set_title("Ground Truth (3 Target)", fontsize=9, fontweight="bold")
axes[1, 0].axis("off")

# Colonne 1..5: Maschera predetta (sopra) e Mappa Errori TP/FP/FN (sotto)
for col_idx, (nome, maschera_pred, iou, prec, rec, n_ist) in enumerate(
    risultati, start=1
):
    if nome == "5. Watershed":
        axes[0, col_idx].imshow(cv2.cvtColor(vis_watershed, cv2.COLOR_BGR2RGB))
    elif nome == "4. K-Means (K=4)":
        axes[0, col_idx].imshow(cv2.cvtColor(img_kmeans, cv2.COLOR_BGR2RGB))
    else:
        axes[0, col_idx].imshow(maschera_pred, cmap="gray")

    axes[0, col_idx].set_title(
        f"{nome}\nIstanze: {n_ist}/3", fontsize=9, fontweight="bold"
    )
    axes[0, col_idx].axis("off")

    # Costruiamo la mappa RGB degli errori: Verde=TP, Rosso=FP, Blu=FN
    pred_bool = maschera_pred > 0
    mappa_errori = np.zeros((altezza, larghezza, 3), dtype=np.uint8)
    mappa_errori[pred_bool & gt_bool] = [40, 210, 80]  # TP -> Verde
    mappa_errori[pred_bool & (~gt_bool)] = [235, 55, 55]  # FP -> Rosso
    mappa_errori[(~pred_bool) & gt_bool] = [65, 130, 245]  # FN -> Blu

    axes[1, col_idx].imshow(mappa_errori)
    axes[1, col_idx].set_title(
        f"IoU={iou:.2f} | P={prec:.2f} | R={rec:.2f}", fontsize=8.5
    )
    axes[1, col_idx].axis("off")

plt.suptitle(
    "Benchmark Segmentazione | Error Map: Verde=TP, Rosso=FP (Falsi Positivi), Blu=FN (Falsi Negativi)",
    fontsize=11,
    fontweight="bold",
)
plt.tight_layout()
plt.show()
