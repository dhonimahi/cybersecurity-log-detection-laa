"""Cybersecurity Log Pattern & Anomaly Detection using a Linear Algebra Pipeline."""

import csv
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = BASE_DIR / "logs.csv"


def load_logs(csv_path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Load user activity logs from CSV into a numerical feature matrix."""
    users: list[str] = []
    ips: list[str] = []
    rows: list[list[float]] = []

    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            users.append(row["User"])
            ips.append(row["IP"])
            rows.append([
                float(row["LoginAttempts"]),
                float(row["FailedLogins"]),
                float(row["TimeSpent"]),
            ])

    return users, ips, np.array(rows, dtype=float)


def rref(matrix: np.ndarray) -> np.ndarray:
    """Compute the Row Reduced Echelon Form (RREF) of a matrix."""
    A = matrix.copy().astype(float)
    rows, cols = A.shape
    r = 0

    for c in range(cols):
        if r >= rows:
            break

        pivot = np.argmax(np.abs(A[r:, c])) + r
        if abs(A[pivot, c]) < 1e-10:
            continue

        A[[r, pivot]] = A[[pivot, r]]
        A[r] = A[r] / A[r, c]

        for i in range(rows):
            if i != r:
                A[i] -= A[i, c] * A[r]

        r += 1

    return np.round(A, 3)


def gram_schmidt(vectors: np.ndarray) -> np.ndarray:
    """Convert a set of vectors into an orthogonal basis using Gram-Schmidt."""
    basis: list[np.ndarray] = []
    for v in vectors:
        u_curr = v.copy().astype(float)
        for u in basis:
            u_curr -= (np.dot(u_curr, u) / np.dot(u, u)) * u
        if np.linalg.norm(u_curr) > 1e-10:
            basis.append(u_curr)
    return np.array(basis)


def projection(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Project vector u onto vector v."""
    return (np.dot(u, v) / np.dot(v, v)) * v


def prompt_threshold(default: float = 8.0) -> float:
    """Read anomaly threshold from stdin with a safe default."""
    try:
        raw = input(f"\nEnter anomaly threshold (default {default:g}): ").strip()
    except EOFError:
        return default
    if not raw:
        return default
    return float(raw)


def main() -> None:
    # Step 1: Load CSV data into matrix A
    users, ips, A = load_logs(DEFAULT_LOG_PATH)
    print("\nSTEP 1: MATRIX REPRESENTATION (LOG DATA)")
    print(A)
    print("Interpretation: Each row is a user; columns are [LoginAttempts, FailedLogins, TimeSpent].")

    # Step 2: RREF
    print("\nSTEP 2: RREF")
    print(rref(A))
    print("Interpretation: Pivot columns identify independent behavior features.")

    # Step 3: Rank
    rank = int(np.linalg.matrix_rank(A))
    print(f"\nSTEP 3: Rank = {rank}")
    print("Interpretation: Rank measures the dimension of the row/column space.")

    # Step 4: Eigenvalues of A^T A (symmetric PSD -> use eigh for real values)
    ATA = A.T @ A
    eigenvalues = np.sort(np.linalg.eigvalsh(ATA))[::-1]
    print("\nSTEP 4: Eigenvalues =", np.round(eigenvalues, 3))
    print("Interpretation: Larger eigenvalues indicate dominant variance directions.")

    # Step 5: Gram-Schmidt orthogonalization on feature columns
    orthogonal_basis = gram_schmidt(A.T)
    print("\nSTEP 5: Orthogonal Basis")
    print(np.round(orthogonal_basis, 3))
    print("Interpretation: Converts correlated features into orthogonal directions.")

    # Step 6: Projection-based anomaly detection
    normal_user = np.array([2.0, 0.0, 15.0])
    admin_user = np.array([5.0, 1.0, 20.0])
    threshold = prompt_threshold(8.0)

    print(f"\nSTEP 6: PROJECTION ANALYSIS (threshold = {threshold:g})")
    results: list[tuple[str, str, float]] = []
    distances: list[float] = []

    for i, user in enumerate(A):
        dist_user = float(np.linalg.norm(user - projection(user, normal_user)))
        dist_admin = float(np.linalg.norm(user - projection(user, admin_user)))
        distance = min(dist_user, dist_admin)
        distances.append(distance)
        risk = round(distance, 2)

        reasons: list[str] = []
        if user[1] > 5:
            reasons.append("High failed logins")
        if user[2] < 5:
            reasons.append("Low session time")
        if user[0] > 8:
            reasons.append("Too many login attempts")

        status = "Suspicious" if distance > threshold else "Normal"
        results.append((users[i], status, risk))

        print(f"\nUser: {users[i]} ({ips[i]})")
        print("  Data      :", user)
        print("  Risk Score:", risk)
        print("  Status    :", status)
        print("  Reason    :", ", ".join(reasons) if reasons else "Normal behavior")

    # Step 7: Least Squares regression (predict TimeSpent from LoginAttempts & FailedLogins + intercept)
    X = np.column_stack([A[:, :2], np.ones(len(A))])
    y = A[:, 2]
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    preds = X @ coeffs
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))

    print("\nSTEP 7: LEAST SQUARES REGRESSION (TimeSpent ~ LoginAttempts + FailedLogins + 1)")
    print("  Coefficients [login_w, failed_w, intercept]:", np.round(coeffs, 3))
    print("  Actual   :", np.round(y, 2))
    print("  Predicted:", np.round(preds, 2))
    print(f"  RMSE     : {rmse:.3f}")

    # Step 8: Visualization (skip blocking plt.show in headless environments)
    plt.figure(figsize=(8, 4.5))
    colors = ["#ef4444" if s == "Suspicious" else "#3b82f6" for _, s, _ in results]
    plt.bar(users, distances, color=colors)
    plt.axhline(threshold, color="#f59e0b", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold:g})")
    plt.xlabel("Users")
    plt.ylabel("Risk Score (Projection Distance)")
    plt.title("Cybersecurity Log Risk Analysis")
    plt.legend()
    plt.tight_layout()

    if matplotlib.get_backend().lower() != "agg":
        plt.show()

    # Summary
    print("\nFINAL RESULTS")
    for user_id, status, risk in results:
        print(f"  {user_id} -> {status} (Risk Score: {risk})")


if __name__ == "__main__":
    main()
