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
| **Exp 4** | Strojenie hiperparametrów (najlepsza architektura z Exp 1–3) | do uzupełnienia z HParams | - | - | - | - | - | - | - | - | - | `exp4_tuned_best.pt` |

## 3. Diagnoza Baseline'u (Exp 0)
* **Silne przeuczenie (Overfitting):** Najniższy `Val Loss` (`0.5209`) osiągnięto już w **1. epoce**. Do 80. epoki `Train Loss` spadł do `0.0001` (`100%` trafności na zbiorze treningowym), podczas gdy `Val Loss` wzrósł ponad pięciokrotnie do `2.8510`, a `Val Ex Acc` spadło z `92.55%` do `85.29%`.
* **Luka generalizacji (`Val` vs `Test`):** Wysoka skuteczność na walidacji (`92.55%` Ex Acc) spada na zbiorze testowym (`73.61%` Ex Acc), co potwierdza konieczność dodania regularyzacji (`Dropout`, `Weight Decay`), augmentacji punktów szkieletu oraz przetestowania architektury sekwencyjnej.