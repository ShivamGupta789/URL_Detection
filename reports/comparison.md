# Model comparison

Rows: train 557,426, val 62,622, test 168,774, external 74,264. Final = average of logreg_char, lightgbm, char_cnn; threshold 0.36 (best F1 on val). Allowlist: 9,865 well-known domains.

## Internal test (same sources as training, unseen domains)

| model | threshold | accuracy | precision | recall | f1 | roc_auc | train_seconds |
|---|---|---|---|---|---|---|---|
| logreg_char | 0.5 | 0.903 | 0.9329 | 0.7376 | 0.8238 | 0.9639 | 120.7 |
| lightgbm | 0.5 | 0.9108 | 0.9379 | 0.7604 | 0.8398 | 0.9504 | 62.1 |
| random_forest | 0.5 | 0.9003 | 0.9444 | 0.718 | 0.8157 | 0.9462 | 214.5 |
| char_cnn | 0.5 | 0.9431 | 0.9549 | 0.8555 | 0.9025 | 0.9779 | 174.1 |
| soft_vote_all | 0.5 | 0.9364 | 0.9791 | 0.8105 | 0.8869 | 0.9797 |  |
| stacking_all | 0.5 | 0.9487 | 0.9484 | 0.8812 | 0.9136 | 0.9808 |  |
| final | 0.36 | 0.9485 | 0.9416 | 0.8875 | 0.9137 | 0.9811 |  |
| final+allowlist | 0.36 | 0.9512 | 0.9526 | 0.8853 | 0.9177 | 0.9827 |  |

## External test (Malicious URLs dataset, never trained on)

| model | threshold | accuracy | precision | recall | f1 | roc_auc | train_seconds |
|---|---|---|---|---|---|---|---|
| logreg_char | 0.5 | 0.7196 | 0.8228 | 0.5987 | 0.6931 | 0.8247 | 120.7 |
| lightgbm | 0.5 | 0.7148 | 0.8449 | 0.5641 | 0.6765 | 0.8953 | 62.1 |
| random_forest | 0.5 | 0.7148 | 0.8696 | 0.542 | 0.6678 | 0.8267 | 214.5 |
| char_cnn | 0.5 | 0.7067 | 0.7915 | 0.6046 | 0.6856 | 0.8589 | 174.1 |
| soft_vote_all | 0.5 | 0.7245 | 0.8419 | 0.5897 | 0.6936 | 0.8625 |  |
| stacking_all | 0.5 | 0.7369 | 0.8083 | 0.6586 | 0.7259 | 0.8638 |  |
| final | 0.36 | 0.7365 | 0.8014 | 0.667 | 0.728 | 0.8659 |  |
| final+allowlist | 0.36 | 0.7727 | 0.8775 | 0.6626 | 0.7551 | 0.9178 |  |

## Sanity check (hand-picked URLs correct, out of 22)

- logreg_char: 19/22
- lightgbm: 21/22
- random_forest: 21/22
- char_cnn: 18/22
- soft_vote_all: 21/22
- stacking_all: 21/22
- final: 20/22
- final+allowlist: 22/22

## Stacking weights (all models)

{'logreg_char': 4.397, 'lightgbm': 3.999, 'random_forest': -1.028, 'char_cnn': 2.839}
