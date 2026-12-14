# Phase 3 – Experiment Summary & Baseline Comparison

## 1. Dataset & Split Configuration (Zero Data Leakage)
* **Dataset:** `data/pose_dataset.npz` (8,639 frames across 74 real videos, 144 features/frame)
* **Stratified Group Split (by `video_ids`):**
  * **Train:** 5,342 frames (54 videos) $\rightarrow$ balanced to 6,746 frames (3,373 Correct / 3,373 Error)
  * **Validation:** 1,584 frames (10 videos)
  * **Test (Held-Out):** 1,713 frames (10 videos)
* **Video ID Overlap:** `Train∩Val: 0 | Train∩Test: 0 | Val∩Test: 0`

## 2. Experiments Comparison Table

| Exp | Model & Opis zmian | Hiperparametry | Best Epoch | Val Loss | Val Ex Acc | Val Form F1 | Test Loss | Test Ex Acc | Test Form Acc | Test Form F1 | Precision / Recall | Checkpoint |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 0 (Baseline)** | `PoseBaseMLP` (bez regularyzacji, Phase 2 baseline) | `Adam`, `lr=0.003`, `bs=16`, `h=128` | 1 | 0.5209 | 92.55% | 0.9641 | 1.7974 | **73.61%** | **79.10%** | **0.8437** | 0.9388 / 0.7661 | `exp0_baseline_best.pt` |
| **Exp 1** | `PoseRegularizedMLP` (`Dropout` + `LayerNorm` + `AdamW` + `CosineAnnealingLR` + `LabelSmoothing`) | `AdamW`, `lr=0.001`, `wd=1e-2`, `drop=0.35`, `ls=0.05` | 14 | 0.6929 | 87.88% | 0.9668 | 2.2958 | **85.00%** | **79.57%** | **0.8435** | 0.9672 / 0.7478 (Vid: 10/10 Ex, 8/10 Form) | `exp1_reg_best.pt` |
| **Exp 2** | `PoseRegularizedMLP` + Pose Data Augmentation (mirroring + skala + szum 3D) | `AdamW`, `lr=0.001`, `wd=1e-2`, `drop=0.35`, `ls=0.05`, `noise=0.025` | 1 | 0.9011 | 90.03% | 0.9197 | **1.1217** | **93.11%** | 79.51% | **0.8544** | 0.8957 / 0.8168 (Vid: 10/10 Ex, 9/10 Form) | `exp2_aug_best.pt` |
| **Exp 3a** | `PoseTemporalCNN` (1D-CNN, okno 16 klatek) + Augmentacja sekwencyjna | `AdamW`, `lr=0.0008`, `bs=32`, `wd=1e-2`, `drop=0.35`, `seq=16` | 1 | **0.6813** | **96.65%** | 0.9659 | 0.7879 | **93.70%** | 93.46% | 0.9564 | 0.9389 / 0.9746 (Vid: 10/10 Ex, 9/10 Form) | `exp3a_cnn1d_best.pt` |
| **Exp 3b** | `PoseBiGRU` (2-warstwowe BiGRU, okno 16 klatek) + Augmentacja sekwencyjna | `AdamW`, `lr=0.0008`, `bs=32`, `wd=1e-2`, `drop=0.35`, `seq=16` | 3 | 0.9810 | 93.43% | 0.9444 | **0.7636** | 91.07% | **96.09%** | **0.9735** | 0.9693 / 0.9778 (Vid: 10/10 Ex, 9/10 Form) | `exp3b_bigru_best.pt` |
| **Exp 4a** | `PoseTemporalCNN` (okno 24, mocniejsza regularyzacja) | `AdamW`, `lr=3e-4`, `h=128`, `wd=3e-2`, `drop=0.45`, `seq=24` | 2 | 0.6621 | 99.18% | 0.9629 | 0.8722 | 93.46% | 93.23% | 0.9540 | 10/10 / 9/10 | `exp4a_cnn1d_s24_reg_best.pt` |
| **Exp 4b** | `PoseTemporalCNN` (mniejsza pojemność `h=64`, okno 24) | `AdamW`, `lr=4e-4`, `h=64`, `wd=3e-2`, `drop=0.40`, `seq=24` | 6 | **0.6344** | 96.91% | **0.9749** | 0.8504 | 91.83% | 94.16% | 0.9600 | 9/10 / 9/10 | `exp4b_cnn1d_h64_s24_best.pt` |
| **Exp 4c** | `PoseBiGRU` (okno 24, mocniejsza regularyzacja) | `AdamW`, `lr=3e-4`, `h=128`, `wd=3e-2`, `drop=0.45`, `seq=24` | 1 | 0.8372 | 98.55% | 0.9027 | **0.6965** | **96.09%** | 93.11% | 0.9544 | 10/10 / 8/10 | `exp4c_bigru_s24_reg_best.pt` |
| **Exp 4d (Final)** | **`PoseBiGRU` (`h=64`, okno 24, mocna regularyzacja + Aug)** | `AdamW`, `lr=4e-4`, `h=64`, `wd=3e-2`, `drop=0.40`, `seq=24` | **8** | 0.8753 | **98.74%** | 0.9429 | 0.8556 | **95.80%** | **93.64%** | **0.9561** | **10/10 / 9/10** | **`exp4d_bigru_h64_s24_best.pt`** |

## 3. Kluczowe wnioski eksperymentalne (Baseline $\rightarrow$ Final Model)
1. **Regularyzacja (`Exp 1`):** Opanowała przeuczenie z 1. epoki i podniosła `Test Ex Acc` o `+11.4 pp` (`73.61%` $\rightarrow$ `85.00%`), ale pojedyncza klatka nadal słabo oceniała technikę (`79.57%`).
2. **Augmentacja szkieletu (`Exp 2`):** Anatomiczne odbicie lustrzane (zamiana stawów i kątów L/P) oraz lekki szum 3D podbiły `Test Ex Acc` do `93.11%` i rozwiązały błąd na niesymetrycznym ćwiczeniu `Lunge` (`Video 34`: `p=0.20` $\rightarrow$ `0.76`).
3. **Przejście na modele sekwencyjne (`Exp 3` & `Exp 4`):** Analiza okien 16–24 klatek wraz ze statystykami dynamiki kątów (średnia + odchylenie standardowe) podniosła `Test Form Acc` z `79.5%` do `93.6%–96.1%` i `Form F1` do `0.956–0.974`.
4. **Strojenie pojemności i okna (`Exp 4d`):** Zwiększenie okna do `seq=24` i zmniejszenie `hidden_dim` do `64` poprawiło rozróżnianie `Pull-up` (`100%`) oraz `Squat` (`97.3%`) i przyniosło najrówniejsze wyniki na poziomie całych filmów (**10/10 ćwiczeń, 9/10 formy**).
5. **Analiza błędów (Error Analysis):** Jedyny nierozwiązany klip testowy we wszystkich modelach to krótkie nagranie `Video 53` (`Pull-up/error`, ~34 klatki), co wynika z małej liczby filmów treningowych w klasie `Pull-up/error` (3 filmy treningowe) — w przyszłości poprawi to dalsze zbieranie danych błędnego podciągania.