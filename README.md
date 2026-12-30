# Cybersecurity Log Pattern Detection (Linear Algebra Pipeline)

An end-to-end **Linear Algebra pipeline** in Python that models user authentication logs as a feature matrix, analyzes latent structure using RREF, rank, eigenvalues, and Gram-Schmidt orthogonalization, flags anomalous users via orthogonal projection distance, models session behavior with least squares regression, and visualizes risk scores.

> **Course Context:** Linear Algebra and its Applications (LAA) Project — Semester 4

## Pipeline Overview

1. **Matrix Representation** — Loads `logs.csv` into an `m × 3` NumPy matrix `[LoginAttempts, FailedLogins, TimeSpent]`.
2. **RREF** — Custom Gauss-Jordan elimination with partial pivoting to identify pivot (independent) features.
3. **Rank** — Computes `np.linalg.matrix_rank(A)` to measure the dimension of row/column spaces.
4. **Eigenvalues of AᵀA** — Uses `np.linalg.eigvalsh(A.T @ A)` to find dominant variance directions (guaranteed real and sorted).
5. **Gram-Schmidt Orthogonalization** — Transforms correlated feature columns into an orthogonal basis.
6. **Orthogonal Projection Anomaly Detection** — Projects each user vector onto normal (`[2, 0, 15]`) and admin (`[5, 1, 20]`) reference profiles and flags users whose minimum projection residual exceeds the threshold.
7. **Least Squares Regression** — Fits `TimeSpent ~ LoginAttempts + FailedLogins + 1` using `np.linalg.lstsq` and reports coefficients, predictions, and RMSE.
8. **Visualization** — Bar chart of per-user risk scores with the anomaly threshold line (automatically skipped in non-interactive `Agg` backends).

## Project Structure

```text
.
├── Log_Detection.py                                                   # 8-step linear algebra pipeline
├── logs.csv                                                           # Sample user login logs
├── 📄 Cybersecurity Log Pattern Detection Using a Linear Algebra Pipeline.docx
├── requirements.txt
├── LICENSE
└── README.md
```

## Input Format (`logs.csv`)

```csv
User,IP,LoginAttempts,FailedLogins,TimeSpent
U1,192.168.1.1,3,0,10
U2,192.168.1.2,10,8,2
...
```

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline

```bash
python Log_Detection.py
```

When prompted, enter an anomaly threshold (or press Enter to use the default `8`). `logs.csv` is resolved relative to `Log_Detection.py`, so the script works from any working directory.

## Sample Output (threshold = `8`)

```text
FINAL RESULTS
  U1 -> Normal (Risk Score: 0.7)
  U2 -> Suspicious (Risk Score: 12.06)
  U3 -> Normal (Risk Score: 0.0)
  U4 -> Suspicious (Risk Score: 9.09)
  U5 -> Normal (Risk Score: 1.65)
  U6 -> Normal (Risk Score: 3.19)
```

## License

MIT License — see [LICENSE](LICENSE).
