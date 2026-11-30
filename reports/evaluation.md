# Ensemble evaluation (Phase 5)

All combiners, calibrators and thresholds were fitted on **validation only**. Validation numbers are out-of-fold (5 folds grouped by domain). Test and external were scored once with the frozen result. Intervals are 95% bootstrap intervals over domains. Nothing in `artifacts/` was changed.

## 1. Data checks

**Problems: none.**

- Rows: {'val': 62622, 'test': 168774, 'external': 74264}; phishing share: {'val': 0.2948, 'test': 0.3075, 'external': 0.5287}
- Models in export: logreg_char, lightgbm, char_cnn. Random Forest predictions: no; original `random_forest.joblib`: no
- Row alignment against training metrics: {'logreg_char': 'ok', 'lightgbm': 'ok', 'char_cnn': 'ok'}
- Domain overlap train/val/test (from Colab): {'train&val': 0, 'train&test': 0, 'val&test': 0, 'external&train': 1188, 'external&val': 178, 'external&test': 363}
- Domain overlap here: {'val&test': 0, 'external&val': 178, 'external&test': 363}; identical URLs: {'val&test': 0, 'external&val': 0, 'external&test': 0}
- External rows whose domain is also in train: 20087
- Re-fitting the app's recipe (3-model soft vote, threshold tuned on all of val) gives threshold 0.36 (app: 0.36): reproduced

## 2. Selection (validation only)

Fixed before looking at test or external: take the highest out-of-fold validation F1. Any strategy within 0.002 F1 of it counts as a tie, and among ties the simplest wins (fewer models first; then hard < soft < calibrated < stacking; then a fixed threshold over a tuned one). A strategy that needs a model whose file the app doesn't have (Random Forest) can be best, but isn't recommended until that file is recovered.

- Best validation F1: **three/stack_0.5**
- Best per configuration: {'three': 'three/stack_0.5'}
- Within 0.002 of the best: three/soft_tuned, three/platt_tuned, three/isotonic_tuned, three/stack_0.5, three/stack_tuned
- **Recommended by the rule: three/soft_tuned**

This is a recommendation for review. `artifacts/ensemble.json` is unchanged.

## 3a. 3-model configuration (logreg_char, lightgbm, char_cnn)

### Validation (out-of-fold): the selection basis

| strategy | thr | F1 | F1 95% CI | ΔF1 vs baseline 95% CI | precision | recall | FPR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Hard vote (≥2 of 3) | 0.500 | 0.8699 | [0.8547, 0.8825] | [-0.0183, -0.0094] | 0.9654 | 0.7915 | 0.0118 | 0.9258 | 0.8858 |
| Soft vote, threshold 0.5 | 0.500 | 0.8748 | [0.8581, 0.8885] | [-0.0122, -0.0052] | 0.9715 | 0.7956 | 0.0098 | 0.9722 | 0.9541 |
| Soft vote, threshold tuned on val | 0.360 | 0.8834 | [0.8683, 0.8980] | baseline | 0.9313 | 0.8402 | 0.0259 | 0.9722 | 0.9541 |
| Calibrated soft vote (Platt), 0.5 | 0.500 | 0.8805 | [0.8639, 0.8949] | [-0.0056, -0.0004] | 0.9593 | 0.8136 | 0.0144 | 0.9722 | 0.9542 |
| Calibrated soft vote (Platt), tuned | 0.410 | 0.8834 | [0.8677, 0.8981] | [-0.0009, 0.0009] | 0.9292 | 0.8419 | 0.0268 | 0.9722 | 0.9542 |
| Calibrated soft vote (isotonic), tuned | 0.400 | 0.8835 | [0.8680, 0.8979] | [-0.0010, 0.0012] | 0.9249 | 0.8457 | 0.0287 | 0.9721 | 0.9539 |
| Stacking (logistic regression), 0.5 | 0.500 | 0.8841 | [0.8684, 0.8986] | [-0.0007, 0.0020] | 0.9376 | 0.8363 | 0.0232 | 0.9738 | 0.9559 |
| Stacking (logistic regression), tuned | 0.440 | 0.8836 | [0.8681, 0.8983] | [-0.0011, 0.0014] | 0.9258 | 0.8451 | 0.0283 | 0.9738 | 0.9559 |

### Internal test (unseen domains, same sources)

| strategy | thr | F1 | F1 95% CI | ΔF1 vs baseline 95% CI | precision | recall | FPR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Hard vote (≥2 of 3) | 0.500 | 0.8995 | [0.8621, 0.9255] | [-0.0315, -0.0047] | 0.9730 | 0.8363 | 0.0103 | 0.9447 | 0.9139 |
| Soft vote, threshold 0.5 | 0.500 | 0.9002 | [0.8657, 0.9238] | [-0.0288, -0.0035] | 0.9777 | 0.8341 | 0.0084 | 0.9810 | 0.9686 |
| Soft vote, threshold tuned on val | 0.360 | 0.9137 | [0.8817, 0.9365] | baseline | 0.9416 | 0.8875 | 0.0245 | 0.9810 | 0.9686 |
| Calibrated soft vote (Platt), 0.5 | 0.500 | 0.9095 | [0.8783, 0.9325] | [-0.0130, 0.0018] | 0.9678 | 0.8578 | 0.0127 | 0.9809 | 0.9683 |
| Calibrated soft vote (Platt), tuned | 0.410 | 0.9140 | [0.8818, 0.9367] | [-0.0005, 0.0010] | 0.9417 | 0.8879 | 0.0244 | 0.9809 | 0.9683 |
| Calibrated soft vote (isotonic), tuned | 0.400 | 0.9138 | [0.8819, 0.9367] | [-0.0010, 0.0010] | 0.9385 | 0.8904 | 0.0259 | 0.9809 | 0.9681 |
| Stacking (logistic regression), 0.5 | 0.500 | 0.9135 | [0.8821, 0.9361] | [-0.0044, 0.0031] | 0.9508 | 0.8790 | 0.0202 | 0.9829 | 0.9706 |
| Stacking (logistic regression), tuned | 0.440 | 0.9135 | [0.8812, 0.9365] | [-0.0024, 0.0017] | 0.9385 | 0.8899 | 0.0259 | 0.9829 | 0.9706 |
| App today: soft vote, threshold 0.36 (saved) | 0.360 | 0.9137 | [0.8817, 0.9365] | [0.0000, 0.0000] | 0.9416 | 0.8875 | 0.0245 | 0.9810 | 0.9686 |

### External test (different dataset, never trained on)

| strategy | thr | F1 | F1 95% CI | ΔF1 vs baseline 95% CI | precision | recall | FPR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Hard vote (≥2 of 3) | 0.500 | 0.6920 | [0.6498, 0.7329] | [-0.0433, -0.0296] | 0.8206 | 0.5983 | 0.1468 | 0.7682 | 0.7662 |
| Soft vote, threshold 0.5 | 0.500 | 0.6965 | [0.6536, 0.7364] | [-0.0395, -0.0246] | 0.8289 | 0.6006 | 0.1390 | 0.8659 | 0.8765 |
| Soft vote, threshold tuned on val | 0.360 | 0.7280 | [0.6847, 0.7665] | baseline | 0.8014 | 0.6670 | 0.1855 | 0.8659 | 0.8765 |
| Calibrated soft vote (Platt), 0.5 | 0.500 | 0.7081 | [0.6654, 0.7475] | [-0.0250, -0.0152] | 0.8183 | 0.6240 | 0.1555 | 0.8640 | 0.8756 |
| Calibrated soft vote (Platt), tuned | 0.410 | 0.7287 | [0.6853, 0.7670] | [-0.0000, 0.0014] | 0.8027 | 0.6672 | 0.1840 | 0.8640 | 0.8756 |
| Calibrated soft vote (isotonic), tuned | 0.400 | 0.7318 | [0.6887, 0.7703] | [0.0028, 0.0048] | 0.8020 | 0.6729 | 0.1864 | 0.8652 | 0.8758 |
| Stacking (logistic regression), 0.5 | 0.500 | 0.7314 | [0.6882, 0.7694] | [-0.0014, 0.0083] | 0.8234 | 0.6579 | 0.1583 | 0.8855 | 0.8839 |
| Stacking (logistic regression), tuned | 0.440 | 0.7404 | [0.6971, 0.7780] | [0.0087, 0.0164] | 0.8189 | 0.6756 | 0.1676 | 0.8855 | 0.8839 |
| App today: soft vote, threshold 0.36 (saved) | 0.360 | 0.7280 | [0.6847, 0.7665] | [0.0000, 0.0000] | 0.8014 | 0.6670 | 0.1855 | 0.8659 | 0.8765 |

### Calibration of the scores (lower is better)

| strategy | val Brier | val ECE | test Brier | test ECE | external Brier | external ECE |
|---|---|---|---|---|---|---|
| Soft vote, threshold 0.5 | 0.0550 | 0.0403 | 0.0489 | 0.0530 | 0.1880 | 0.1494 |
| Soft vote, threshold tuned on val | 0.0550 | 0.0403 | 0.0489 | 0.0530 | 0.1880 | 0.1494 |
| Calibrated soft vote (Platt), 0.5 | 0.0533 | 0.0373 | 0.0468 | 0.0492 | 0.1828 | 0.1406 |
| Calibrated soft vote (Platt), tuned | 0.0533 | 0.0373 | 0.0468 | 0.0492 | 0.1828 | 0.1406 |
| Calibrated soft vote (isotonic), tuned | 0.0533 | 0.0359 | 0.0468 | 0.0481 | 0.1840 | 0.1425 |
| Stacking (logistic regression), 0.5 | 0.0494 | 0.0040 | 0.0403 | 0.0078 | 0.1913 | 0.1807 |
| Stacking (logistic regression), tuned | 0.0494 | 0.0040 | 0.0403 | 0.0078 | 0.1913 | 0.1807 |

## 4. Fitted on validation

- `three/hard_majority`: threshold 0.5 (per fold [0.5, 0.5, 0.5, 0.5, 0.5])
- `three/soft_0.5`: threshold 0.5 (per fold [0.5, 0.5, 0.5, 0.5, 0.5])
- `three/soft_tuned`: threshold 0.36 (per fold [0.4, 0.37, 0.36, 0.37, 0.36])
- `three/platt_0.5`: threshold 0.5 (per fold [0.5, 0.5, 0.5, 0.5, 0.5]); {'slope': [1.2195, 1.0749, 0.9995], 'intercept': [0.5493, 0.1567, 0.2033]}
- `three/platt_tuned`: threshold 0.41 (per fold [0.43, 0.43, 0.38, 0.43, 0.41]); {'slope': [1.2195, 1.0749, 0.9995], 'intercept': [0.5493, 0.1567, 0.2033]}
- `three/isotonic_tuned`: threshold 0.4 (per fold [0.42, 0.41, 0.38, 0.4, 0.41])
- `three/stack_0.5`: threshold 0.5 (per fold [0.5, 0.5, 0.5, 0.5, 0.5]); {'weights': [0.5719, 0.4892, 0.4145], 'intercept': 0.8935}
- `three/stack_tuned`: threshold 0.44 (per fold [0.49, 0.43, 0.41, 0.46, 0.49]); {'weights': [0.5719, 0.4892, 0.4145], 'intercept': 0.8935}

## 5. Allowlist overlap

The allowlist is the top 10,000 Tranco domains, and the legit rows of train/val/test include the top 20,000 Tranco domains (source 'tranco'), labelled legit because they are on Tranco. On those rows the allowlist can only be 'right', by construction. Allowlist-enhanced numbers are therefore also shown without the tranco rows, and the models' own numbers on the rows the allowlist doesn't cover.

| split | source | rows | allowlisted | of which legit | of which phishing |
|---|---|---|---|---|---|
| val | phiusiil | 21,088 | 275 | 264 | 11 |
| val | site_urls | 39,859 | 2,995 | 2,989 | 6 |
| val | tranco | 1,675 | 851 | 851 | 0 |
| test | phiusiil | 56,744 | 620 | 555 | 65 |
| test | site_urls | 108,651 | 36,671 | 36,605 | 66 |
| test | tranco | 3,379 | 1,625 | 1,625 | 0 |
| external | malicious_urls | 74,264 | 16,771 | 16,538 | 233 |

### test: F1 · false-positive rate, with and without the allowlist

| strategy | models only | +allowlist | models only, no tranco rows | +allowlist, no tranco rows | models only, rows not allowlisted | false alarms removed | phishing hidden |
|---|---|---|---|---|---|---|---|
| three/app_current | 0.9137 · 0.0245 | 0.9177 · 0.0196 | 0.9168 · 0.0222 | 0.9194 · 0.0185 | 0.9189 · 0.0293 | 572 | 114 |
| three/soft_tuned | 0.9137 · 0.0245 | 0.9177 · 0.0196 | 0.9168 · 0.0222 | 0.9194 · 0.0185 | 0.9189 · 0.0293 | 572 | 114 |
| three/stack_0.5 | 0.9135 · 0.0202 | 0.9159 · 0.0168 | 0.9164 · 0.0180 | 0.9175 · 0.0158 | 0.9171 · 0.0252 | 396 | 112 |

### external: F1 · false-positive rate, with and without the allowlist

| strategy | models only | +allowlist | models only, no tranco rows | +allowlist, no tranco rows | models only, rows not allowlisted | false alarms removed | phishing hidden |
|---|---|---|---|---|---|---|---|
| three/app_current | 0.7280 · 0.1855 | 0.7551 · 0.1037 | 0.7280 · 0.1855 | 0.7551 · 0.1037 | 0.7576 · 0.1967 | 2861 | 173 |
| three/soft_tuned | 0.7280 · 0.1855 | 0.7551 · 0.1037 | 0.7280 · 0.1855 | 0.7551 · 0.1037 | 0.7576 · 0.1967 | 2861 | 173 |
| three/stack_0.5 | 0.7314 · 0.1583 | 0.7522 · 0.0950 | 0.7314 · 0.1583 | 0.7522 · 0.0950 | 0.7547 · 0.1801 | 2214 | 160 |

## 6. Caveats

- LightGBM stopped adding trees, and the CNN kept its best epoch, by validation ROC-AUC, so their val probabilities are slightly optimistic; stacking may lean a little on them.
- Val numbers are out-of-fold (5 domain-grouped folds); test/external use one combiner fitted on all of val.
- The app's look-alike / mixed-alphabet rules and allowlist_extra.txt are not part of these numbers (as in training); they only add flags or a few brand domains on top.
- The shared-platform exceptions to the allowlist were chosen by looking at the datasets; whether test rows were part of that can't be checked from the export.
