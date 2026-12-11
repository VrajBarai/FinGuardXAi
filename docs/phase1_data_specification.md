# Phase 1: Data Specification & Partitioning Protocol

## 1. Dataset Schema
The European Cardholders Credit Card Fraud Detection benchmark contains 284,807 transactions recorded over two days in September 2013.

### Features
- `Time` (Float64): Number of seconds elapsed between this transaction and the first transaction in the dataset.
- `V1` to `V28` (Float64): 28 principal components obtained via PCA to protect confidentiality and user identity.
- `Amount` (Float64): Transaction amount in Euros.
- `Class` (Int64): Ground truth label (`0` = Legitimate, `1` = Fraudulent).

---

## 2. Integrity Verification Criteria
The non-destructive verification script checks:
1. **File Presence:** Path `data/raw/creditcard.csv` must exist.
2. **Matrix Dimensions:** Exactly `284,807` rows and `31` columns.
3. **Exact Column Names:** Case-sensitive list matching `['Time', 'V1', ..., 'V28', 'Amount', 'Class']`.
4. **Data Types:** All features numeric (`float64` / `int64`).
5. **Missing Values:** Zero `null`, `NaN`, or infinite values.
6. **Class Distribution:**
   - Class 0: `284,315` instances (99.827%)
   - Class 1: `492` instances (0.173%)
7. **Duplicate Rows:** Checked and logged (reported non-destructively; genuine duplicates are preserved unless deliberately pruned in future phases).

---

## 3. Partitioning Protocol (Stratified 70/15/15)
To ensure strict leakage prevention:
- **Random Seed:** Deterministic seed `42`.
- **Stratification:** Performed on the `Class` target label to preserve the 0.1727% minority fraud prevalence across all sets.
- **Ratios:**
  - Training Set: 70% (~199,365 transactions, ~344 fraud cases)
  - Validation Set: 15% (~42,721 transactions, ~74 fraud cases)
  - Test Set: 15% (~42,721 transactions, ~74 fraud cases)
- **Zero Index Overlap:** Disjoint index verification ensures no transaction appears in more than one partition.
- **Serialization:** Saved to `data/processed/train.csv`, `data/processed/val.csv`, and `data/processed/test.csv`, accompanied by `data/processed/split_metadata.json`.
