# Benchmark di Segmentazione

Laboratorio sui metodi classici di segmentazione, alle metriche quantitative per valutarli e all'analisi dei loro errori (**Failure Analysis**).

## 1. Che cos'è la Segmentazione?

Segmentare un'immagine significa **dividere i pixel in gruppi** (regioni) per separare gli oggetti di interesse (**Foreground**, valore `255` o `1`) dallo sfondo (**Background**, valore `0`).

A differenza del Deep Learning, i metodi classici non "sanno" cosa sia un oggetto: raggruppano i pixel basandosi solo su proprietà visive semplici come la **luminosità**, il **colore** o la **forma**.

## 2. I 5 Metodi del Benchmark

### 1. Threshold Globale di Otsu (`cv2.threshold`)

* **Come funziona:** trasforma l'immagine in scala di grigi e cerca **un unico numero** (la soglia $T$) che divida meglio i pixel scuri da quelli chiari analizzando l'istogramma.

$$
\text{Maschera}(x, y) = \begin{cases} 255 & \text{se } I(x, y) > T \\ 0 & \text{altrimenti} \end{cases}
$$

* **Quando funziona:** quando lo sfondo è uniforme e l'oggetto ha un contrasto netto (es. bianco su nero).

* **Quando fallisce:** se la luce cambia da un lato all'altro dell'immagine (**gradiente di illuminazione**), una soglia unica include lo sfondo troppo illuminato e perde gli oggetti in ombra.

### 2. Threshold Adattiva Locale (`cv2.adaptiveThreshold`)

* **Come funziona:** invece di usare una soglia uguale per tutta l'immagine, calcola una soglia diversa per ogni pixel guardando solo i suoi vicini dentro una piccola finestra (es. $35 \times 35$ pixel).

* **Quando funziona:** risolve il problema della luce non uniforme e delle ombre sullo sfondo.

* **Quando fallisce:** se un oggetto è molto più grande della finestra locale, il centro dell'oggetto sembra uniforme e viene svuotato, lasciando visibili solo i bordi (**"effetto anello"**).

### 3. Segmentazione nello Spazio Colore HSV (`cv2.inRange`)

* **Come funziona:** nello spazio **RGB/BGR**, colore e luminosità sono mescolati insieme. Convertendo l'immagine in **HSV**, separiamo tre informazioni:

  * **H (Hue - Tinta):** il colore puro (es. rosso, arancione, blu).

  * **S (Saturation - Saturazione):** quanto il colore è vivido o sbiadito.

  * **V (Value - Luminosità):** quanto il pixel è chiaro o scuro.

* **Quando funziona:** filtrando soprattutto sulla tinta **H**, riusciamo a trovare un oggetto arancione anche se è parzialmente in ombra, ignorando oggetti di altri colori (come un distrattore blu).

* **Quando fallisce:** se due oggetti dello stesso colore si toccano, la maschera li fonde in un'unica macchia.

### 4. Clustering K-Means (`cv2.kmeans`)

* **Come funziona:** è un algoritmo **non supervisionato** (non richiede soglie manuali). Raggruppa tutti i pixel dell'immagine in **$K$ gruppi (cluster)** in base alla vicinanza dei loro colori.

* **Quando funziona:** trova automaticamente i colori principali dell'immagine senza conoscere a priori i valori di soglia.

* **Quando fallisce:** nello spazio BGR, lo stesso oggetto illuminato e lo stesso oggetto in ombra hanno valori numerici molto distanti, quindi K-Means li separa in due cluster diversi.

### 5. Marker-Controlled Watershed (`cv2.watershed`)

* **Come funziona:** serve a **separare oggetti che si toccano** (es. due dischi adiacenti).

  1. Si calcola la **Distance Transform**, che misura quanto ogni pixel bianco è lontano dal bordo più vicino: i punti più lontani dai bordi sono i **centri** dei singoli oggetti (*marcatori*).

  2. Si immagina l'immagine come una mappa topografica e si "allaga" partendo dai centri: dove due pozze d'acqua si incontrano, l'algoritmo traccia una diga (**linea di spartiacque**) che divide le due istanze.

* **Quando funziona:** conta e separa correttamente istanze adiacenti della stessa classe.

## 3. Come Misurare la Qualità: IoU, Precision e Recall

Per confrontare i metodi in modo oggettivo confrontiamo la maschera predetta con la **Ground Truth** (la maschera ideale perfetta), dividendo i pixel in tre categorie:

* **TP (True Positive):** pixel dell'oggetto trovati correttamente.

* **FP (False Positive):** pixel di sfondo/distrattori scambiati per oggetto (errore di *sovra-segmentazione*).

* **FN (False Negative):** pixel dell'oggetto reale che l'algoritmo ha perso (errore di *sotto-segmentazione*).

Da questi tre conteggi ricaviamo le metriche principali (tutte comprese tra $0$ e $1$, dove $1$ è perfetto):

$$
\text{Precision} = \frac{TP}{TP + FP} \qquad \text{Recall} = \frac{TP}{TP + FN} \qquad \text{IoU} = \frac{TP}{TP + FP + FN}
$$

* **Precision:** risponde a *"Dei pixel che hai colorato, quanti appartengono davvero all'oggetto?"* (penalizza i falsi positivi).

* **Recall:** risponde a *"Di tutto l'oggetto reale, quanta parte sei riuscito a trovare?"* (penalizza i falsi negativi).

* **IoU (Intersection over Union):** è il rapporto tra l'area di sovrapposizione e l'area totale unita. È la metrica standard perché penalizza contemporaneamente sia i falsi positivi sia i falsi negativi.

## 4. Tabella Riassuntiva (Failure Analysis)

| Metodo                    | Punto di Forza (Dove funziona)                                       | Punto Debole (Dove Fallisce)                                           |
| ------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| **Otsu Globale**          | Velocissimo e preciso con luce uniforme e alto contrasto.            | Fallisce con gradienti di luce, ombre e distrattori luminosi.          |
| **Adaptive Thresholding** | Ignora le variazioni lente di illuminazione sullo sfondo.            | Svuota l'interno degli oggetti grandi rispetto alla finestra locale.   |
| **Colore HSV**            | Robusto alle ombre grazie alla separazione tra tinta (H) e luce (V). | Richiede di conoscere il colore e non separa oggetti che si toccano.   |
| **K-Means**               | Automatico, non richiede di impostare soglie a mano.                 | Sensibile alle variazioni di luminosità se usato in BGR.               |
| **Watershed**             | Separa e conta istanze adiacenti della stessa classe.                | Richiede una buona maschera iniziale e una soglia corretta sui picchi. |
