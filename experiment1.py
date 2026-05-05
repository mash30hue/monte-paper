import numpy as np
import matplotlib.pyplot as plt


# ======================================
# PARAMETERS
# ======================================
S0 = 100.0
K = 100.0
r = 0.05
T = 1.0

kappa = 2.0
theta_v = 0.04
sigma_v = 0.30
rho = -0.70
v0 = 0.04

N = 50000
M = 252
dt = T / M

MAX_ORDER = 3

np.random.seed(42)


# ======================================
# CORRELATED NORMALS
# ======================================
def correlated_normals(n):
    z1 = np.random.randn(n)
    z2 = np.random.randn(n)

    w1 = z1
    w2 = rho * z1 + np.sqrt(1 - rho**2) * z2

    return w1, w2


# ======================================
# HESTON SIMULATOR
# ======================================
def simulate_heston():
    S = np.full(N, S0)
    v = np.full(N, v0)

    X_sum = np.zeros(N)

    for _ in range(M):

        z1, z2 = correlated_normals(N)

        v = np.maximum(
            v
            + kappa * (theta_v - v) * dt
            + sigma_v * np.sqrt(np.maximum(v, 0)) * np.sqrt(dt) * z2,
            1e-10
        )

        S = S * np.exp(
            (r - 0.5 * v) * dt
            + np.sqrt(v * dt) * z1
        )

        X_sum += np.log(S)

    U = X_sum / M

    return S, U


# ======================================
# GRAM-SCHMIDT BASIS
# ======================================
def gram_schmidt(vectors):
    ortho = []

    for v in vectors:
        w = v.copy()

        for u in ortho:
            w = w - np.mean(w * u) * u

        std = np.std(w)

        if std > 1e-12:
            w = w / std

        ortho.append(w)

    return ortho


# ======================================
# SIMULATE
# ======================================
S_T, U = simulate_heston()

Y = np.exp(-r * T) * np.maximum(S_T - K, 0)

var_plain = np.var(Y)


# ======================================
# IMPORTANCE SAMPLING
# ======================================
theta_star = 0.20

X_T = np.log(S_T)

# Approximate cumulant correction
Lambda_theta = np.log(
    np.mean(np.exp(theta_star * X_T))
)

weights = np.exp(
    -theta_star * X_T + Lambda_theta
)

Y_theta = Y * weights

var_ais = np.var(Y_theta)


# ======================================
# BASIS CONSTRUCTION
# ======================================
U_centered = (
    U - np.mean(U)
) / np.std(U)

basis_raw = []

for k in range(1, MAX_ORDER + 1):
    basis_raw.append(U_centered ** k)

basis = gram_schmidt(basis_raw)


# ======================================
# SPECTRAL CORRECTIONS
# ======================================
variances = [var_plain, var_ais]
labels = ["Plain MC", "AIS"]

current = Y_theta.copy()

for idx, phi in enumerate(basis):

    beta = np.mean(current * phi)

    current = current - beta * phi

    var_z = np.var(current)

    variances.append(var_z)

    labels.append(f"AIS + Z{idx+1}")


# ======================================
# RESULTS
# ======================================
print("\n==============================")
print("Variance Hierarchy")
print("==============================")

for label, var in zip(labels, variances):
    print(f"{label}: {var:.6f}")

print("\nEfficiency Ratios")

for label, var in zip(labels, variances):
    print(f"{label}: {var_plain / var:.4f}x")


# ======================================
# PLOT
# ======================================
plt.figure(figsize=(10, 6))

plt.bar(labels, variances)

plt.ylabel("Variance")
plt.title("Experiment 1: Variance Hierarchy")

plt.grid(True)

plt.tight_layout()

plt.savefig("variance_hierarchy.png")

print("\nPlot saved: variance_hierarchy.png")
