# ML & Spectral Validation Report — Tomato Optical Sorting v2.0

## 1. Raw Telemetry & Streaming Feature Engineering

All features are computed in strict **O(1) memory per lane** using Welford's online algorithm over 17-column semicolon-delimited optical slices (`validity_flag == 0` peel gatekeeper). Out of **365** transits (2647 slices), **74** belt-background transits were discarded, yielding **291** clean fruits (231 Day 1 + 60 Day 2).

### Why `v2_invariant_spectral` Replaces Raw ADC Intensities

Campaign Day 2 exhibited ~50% lower absolute ADC reflectance (`red_mean` and `ir1_mean`) and shorter transit lengths than Day 1. Training on raw ADC intensities (`v1_legacy_18` + `rf_35_d6`) degraded `Day 1 -> Day 2` generalization to **89.19%**. Switching to the 18 illumination/gain-invariant spectral features (`r_chromaticity`, `g_chromaticity`, `rg_ndvi`, `nir_vis_ndvi`, equatorial peak-`IR2` signature, HSI `hue`/`sat`, `valid_slice_ratio`) with `et_35_d7` raises `Day 1 -> Day 2` cross-campaign accuracy to **100.00%** (mean **98.02%**).

![Domain Shift Invariance](assets/01_domain_shift_invariance.png)

---

## 2. Stratified Cross-Validation & Confusion Analysis

Validation uses 5-fold `StratifiedKFold(shuffle=True, random_state=42)` in **FP32 (`np.float32`)** precision matching the PLC C runtime:

- **v1 Legacy Baseline (`v1_legacy_18` + `rf_35_d6`)**: Accuracy **73.88%**, Macro-F1 **68.50%**, Ripeness MAE **9.69%**.
- **v2 Champion (`v2_invariant_spectral` + `et_35_d7`)**:
  - Standard 5-Class Accuracy: **78.73%** (Macro-F1 **73.16%**)
  - Adjacent ±1 Stage Accuracy: **98.88%** | Quadratic Weighted Kappa: **0.953**
  - Continuous Ripeness MAE: **8.38%** (RMSE **11.28%**)
  - Cherry 3-Cultivar Accuracy: **100.00%** (Macro-F1 **100.00%**)

![Confusion Matrices](assets/02_confusion_matrices.png)

---

## 3. Full 15-Configuration Ablation & Pareto Benchmark

| Feature Set | Model | Std Acc | Macro-F1 | Rip MAE | Day1→Day2 | Day2→D1 | Cherry Acc | Flash ROM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2_invariant_spectral` | `et_35_d7` | 78.73% | 73.16% | 8.38% | 100.0% | 96.0% | 100.0% | 57.5 KB |
| `v2_invariant_spectral` | `et_50_d7` | 77.98% | 72.17% | 8.42% | 100.0% | 96.0% | 100.0% | 82.9 KB |
| `v1_legacy_18` | `et_50_d7` | 76.49% | 70.85% | 9.86% | 100.0% | 96.0% | 100.0% | 81.3 KB |
| `v2_full_hybrid` | `rf_35_d6` | 75.75% | 70.87% | 8.98% | 100.0% | 96.0% | 100.0% | 34.1 KB |
| `v1_legacy_18` | `et_35_d7` | 75.75% | 70.09% | 9.80% | 100.0% | 96.0% | 100.0% | 57.4 KB |
| `v2_invariant_spectral` | `rf_50_d7_leaf2` | 75.37% | 71.43% | 8.30% | 100.0% | 96.0% | 100.0% | 48.2 KB |
| `v2_full_hybrid` | `et_35_d7` | 75.00% | 68.99% | 9.06% | 100.0% | 96.0% | 100.0% | 57.6 KB |
| `v2_full_hybrid` | `et_50_d7` | 74.63% | 68.28% | 9.08% | 100.0% | 96.0% | 100.0% | 83.6 KB |
| `v1_legacy_18` | `rf_35_d6` | 73.88% | 68.50% | 9.69% | 89.2% | 96.0% | 100.0% | 33.1 KB |
| `v1_legacy_18` | `rf_50_d7_leaf2` | 73.13% | 69.07% | 9.49% | 97.3% | 96.0% | 100.0% | 50.8 KB |
| `v2_invariant_spectral` | `dt_d6` | 73.13% | 68.88% | 7.52% | 100.0% | 39.7% | 100.0% | 1.0 KB |
| `v2_invariant_spectral` | `rf_35_d6` | 73.13% | 68.67% | 8.57% | 100.0% | 96.0% | 100.0% | 33.9 KB |
| `v2_full_hybrid` | `rf_50_d7_leaf2` | 73.13% | 68.06% | 8.94% | 100.0% | 96.0% | 100.0% | 49.0 KB |
| `v2_full_hybrid` | `dt_d6` | 72.39% | 66.58% | 7.71% | 100.0% | 96.0% | 87.0% | 1.0 KB |
| `v1_legacy_18` | `dt_d6` | 69.40% | 64.27% | 8.00% | 100.0% | 57.1% | 100.0% | 1.1 KB |

![Ablation and Pareto Frontier](assets/04_ablation_and_pareto_frontier.png)

---

## 4. Top Discriminative Features (Standard Model)

| Rank | Feature | Importance |
| :---: | :--- | :---: |
| 1 | `hue_mean` | 12.94% |
| 2 | `peak_hue` | 11.49% |
| 3 | `peak_rg_ndvi` | 9.78% |
| 4 | `rg_ndvi_mean` | 8.86% |
| 5 | `g_chromaticity_mean` | 8.11% |
| 6 | `red_green_ratio` | 7.75% |
| 7 | `r_chromaticity_mean` | 7.58% |
| 8 | `valid_slice_ratio` | 5.17% |

![Spectral Feature Importance](assets/05_spectral_feature_importance.png)
