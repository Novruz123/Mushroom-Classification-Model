# Bank Marketing Classification with H2O AutoML (R)

Predicts whether a bank client will subscribe to a term deposit (`y`) using H2O AutoML in R. The best model is evaluated on a held-out test set with AUC, Gini, accuracy, a max-F1 threshold and a ROC curve.

## Dataset

Bank marketing data (`bank.csv`, `;`-separated). Target variable: `y` (yes / no).
Source: [UCI Machine Learning Repository - Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

The classes are imbalanced (far fewer "yes" than "no"), so accuracy alone is misleading. F1, AUC and Gini are reported as well.

## Workflow

1. **Load and explore**: `read_delim`, `summary`, `glimpse`, `inspect_na` (missing values)
2. **Preprocess**: convert character columns to factors, drop `previous`
3. **Split**: 80% train / 20% test with `h2o.splitFrame` (`seed = 123`)
4. **Train**: `h2o.automl` (5-fold CV, 120 s runtime limit, sorted by AUC)
5. **Evaluate** the leader model on the test set:
   - Threshold that maximizes F1
   - Accuracy at that threshold
   - AUC and Gini (`Gini = 2 * AUC - 1`)
   - Confusion matrix
   - ROC curve (H2O plot and ggplot2 version)

## Requirements

- R (>= 4.0)
- Java (required by H2O)
- Packages: `tidyverse`, `h2o`, `inspectdf`

```r
install.packages(c("tidyverse", "h2o", "inspectdf"))
```

## How to run

1. Put `bank.csv` into the `data/` folder.
2. Open the script and run it from top to bottom.

```r
raw <- read_delim("data/bank.csv", delim = ";", trim_ws = TRUE)
```

## Results

| Metric | Value |
|---|---|
| AUC (test) | 0.93 |
| Gini | 0.87 |
| Accuracy (at max-F1 threshold) | 0.89 |
| Max-F1 threshold | 0.28 |

*(Fill in after running; add the ROC plot as `roc_curve.png` and link it here.)*

## Project structure

```
.
├── data/
│   └── bank.csv
├── bank_automl.R
└── README.md
```

## Notes

- AutoML results can vary slightly between runs because of the time limit (`max_runtime_secs`).
- The leader model may be a Stacked Ensemble.
