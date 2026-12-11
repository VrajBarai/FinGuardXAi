# FinGuard-XAI Dataset Setup Instructions

## Dataset Source
The project uses the standard benchmark dataset:
**Credit Card Fraud Detection** (Machine Learning Group - Université Libre de Bruxelles / ULB).

- **Kaggle URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Filename:** `creditcard.csv`

---

## Instructions for Manual Download

1. Download `creditcard.csv` from Kaggle using the link above (or extract `creditcard.csv` from `archive.zip` if downloaded as an archive).
2. Place the uncompressed CSV file at:
   ```
   FinGuardXAi/
   └── data/
       └── raw/
           └── creditcard.csv
   ```
3. Verify the file placement using the verification script:
   ```powershell
   & "C:\Users\Lenovo\Desktop\FinGuardXAi\.venv\Scripts\python.exe" ml-service/scripts/verify_dataset.py
   ```

---

## Expected Dataset Specification

| Property | Expected Value |
| :--- | :--- |
| **Filename** | `creditcard.csv` |
| **Row Count** | `284,807` transactions |
| **Column Count** | `31` columns |
| **Features** | `Time`, `V1` through `V28`, `Amount`, `Class` |
| **Target Variable** | `Class` (Binary: `0` = Legitimate, `1` = Fraudulent) |
| **Legitimate Transactions (Class 0)** | `284,315` (99.827%) |
| **Fraudulent Transactions (Class 1)** | `492` (0.173%) |
| **Missing Values** | `0` (clean complete matrix) |

---

## Directory Roles
- `data/raw/`: Contains the immutable raw `creditcard.csv` as downloaded. Do not manually edit or overwrite this file.
- `data/processed/`: Contains the generated stratified train, validation, and test splits (`train.csv`, `val.csv`, `test.csv`) along with partition metadata.
