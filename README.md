# KNN Classifier Analysis

A compact, reproducible benchmark of **k-Nearest Neighbors (KNN)** on three scikit-learn datasets (Iris, Wine, Breast Cancer), comparing a **custom NumPy KNN** implementation against **scikit-learn’s** baseline across distance metrics, neighbor counts, train/test splits, and basic performance/efficiency metrics.

---

## Contents

- `MyKNNClassifier.py` — custom, brute-force KNN (Euclidean/Manhattan), majority vote with deterministic tie-break.  
- `SklearnKNN.py` — thin wrapper around `sklearn.neighbors.KNeighborsClassifier` for apples-to-apples runs.  
- `knn_experiment.py` — `ExperimentRunner` that standardizes features, stratifies splits, sweeps hyperparameters, logs metrics, and exports results as CSVs/ZIP.  
- `report.pdf` — full write-up with figures and statistical analysis.

---

## Evaluation Protocol

For each dataset ∈ {**iris**, **wine**, **breast_cancer**}:

- Train fractions: **0.5, 0.7, 0.9** (stratified `train_test_split`, `random_state=42`).  
- k ∈ **{1, 3, 5, 7}**; metrics ∈ **{euclidean, manhattan}**; impl ∈ **{custom, sklearn}**.  
- Features standardized via `StandardScaler` fit on train only; applied to train & test.  
- Logged per run: **accuracy**, **macro-precision**, **macro-recall**, **macro-F1**, **train_time_sec**, **pred_time_sec**, **memory_bytes** (RAM footprint of stored training arrays).

---

## Quick Start

### 1) Environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install numpy pandas scikit-learn
```

(If you want to regenerate the paper’s figures or carry out further analysis, install your preferred plotting stack; the benchmark itself is pure Python/NumPy/scikit-learn.)

### 2) Run the sweep

```bash
python knn_experiment.py
```

- By default, this runs the full grid above on all three datasets, standardizes features, and writes **per-dataset CSVs** plus an **archive ZIP** into a `results/` folder (see top of `knn_experiment.py`).

> Tip: If the script exposes CLI flags in your version, you can override datasets, k, metrics, train fractions, and output path; otherwise, edit the constants near the top of `knn_experiment.py`.

### 3) Inspect outputs

Each per-dataset CSV has one row per configuration with columns like:

```
dataset, train_size, k, metric, implementation,
accuracy, precision_macro, recall_macro, f1_macro,
train_time_sec, pred_time_sec, memory_bytes
```

A combined CSV/ZIP is provided for downstream analysis/plotting.

---

## Custom KNN details (`MyKNNClassifier`)

- **Fit**: store `(X_train, y_train)`; O(1) training.  
- **Predict**: brute-force pairwise distances; `np.argpartition` for top-k; then `np.argsort` on the k-slice to recover order; `np.bincount` vote; ties → smallest original label. Complexity ~ O(n_test·n_train·d).  
- **Distances**:  
  - Euclidean via norm–dot-product identity with numerical guard before `sqrt`.  
  - Manhattan via broadcasting + reduction.  
- **Validation**: shape/dtype checks; `k ≥ 1`; metric ∈ {euclidean, manhattan}; `predict` after `fit`; method chaining.

---

## Expected Headline Findings (to verify on your machine)

- **Wine**: **Manhattan** > Euclidean in accuracy (mild but consistent); larger train sizes help.  
- **Breast Cancer**: accuracy improves with **larger k**; Euclidean with **k=7** was best in the reported runs.  
- **Iris**: best at **k=1** (often Manhattan), mild drop as k increases; metric differences mostly small.  
- **Timing**: microseconds–milliseconds at this scale; scikit-learn sometimes marginally faster; absolute differences are negligible here.

Aggregate accuracies observed in the accompanying report (mean across the grid): **wine ~0.970**, **breast_cancer ~0.959**, **iris ~0.929**. Your exact numbers can vary slightly with platform/BLAS.

---

## Reproducing the Paper (`report.pdf`)

The PDF contains exploratory plots (accuracy vs. k/metric, per-metric distributions, timing by implementation) and simple statistical models:

- Two-sample tests: Manhattan tends to outperform on Wine; not significant on Iris/Breast Cancer at α=0.05.  
- Linear models of accuracy vs. k, train size, metric, implementation show dataset-specific effects (e.g., positive coefficient for k on Breast Cancer; positive for train size + Manhattan on Wine).  
- Training/prediction time models: implementation dominates (scikit-learn has a small edge).

Use the emitted CSVs to regenerate figures or extend the analysis.

---

## Extending the Project

- Add **KD-Tree/Ball-Tree** or **FAISS/Annoy** backends for larger `n_train`; compare exact vs. approximate neighbors.  
- Add **distance-weighted voting** (e.g., 1/(d+ε)).  
- Add **cross-validation** over k/metric and **stratified K-fold** to reduce variance.  
- Include **regression** mode (mean of neighbors).  
- Benchmark on **bigger, higher-dimensional** datasets and profile memory/time curves.

---

## References

- Cover, T., & Hart, P. (1967). *Nearest neighbor pattern classification*. **IEEE Transactions on Information Theory, 13(1)**, 21–27.  
- Musser, D. R. (1997). *Introspective Sorting and Selection Algorithms*. **Software: Practice and Experience, 27(8)**, 983–993.  
- scikit-learn documentation: `KNeighborsClassifier` and dataset loaders.  
- NumPy documentation: `np.argpartition`, `np.argsort`, `np.bincount`.

---

## Citation

If you use this code or replicate the study, please cite the accompanying report:

> Sorstkins, A. (2025). *KNN Classifier Analysis*. (August 28, 2025).

---

## License

Choose an OSI-approved license (e.g., **MIT** or **BSD-3-Clause**) and place it in `LICENSE`. If this is for academic submission only, include a note about permissible use/distribution.

---

## Contact

For questions or extensions, open an issue or reach out to the author noted in `report.pdf`.
