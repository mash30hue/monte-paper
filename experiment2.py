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
MAX_ORDER = 6

dt = T / M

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
# HESTON SIMULATION
# ======================================
def simulate_heston(n):

    S = np.full(n, S0)
    v = np.full(n, v0)

    X_sum = np.zeros(n)

    for _ in range(M):

        z1, z2 = correlated_normals(n)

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
# GRAM-SCHMIDT
# ======================================
def gram_schmidt(vectors):

    orthonormal = []

    for v in vectors:

        w = v.copy()

        for u in orthonormal:
            projection = np.mean(w * u)
            w = w - projection * u

        norm = np.sqrt(np.mean(w**2))

        if norm > 1e-12:
            w = w / norm

        orthonormal.append(w)

    return orthonormal


# ======================================
# SIMULATION
# ======================================
S_T, U = simulate_heston(N)

Y = np.exp(-r * T) * np.maximum(
    S_T - K,
    0
)

# Importance sampling (proper normalization)
theta_star = 0.20

X_T = np.log(S_T)

Lambda_theta = np.log(
    np.mean(np.exp(theta_star * X_T))
)

weights = np.exp(
    -theta_star * X_T + Lambda_theta
)

Y_theta = Y * weights


# ======================================
# BUILD EMPIRICAL ORTHOGONAL BASIS
# ======================================
U_std = (
    U - np.mean(U)
) / np.std(U)

raw_basis = []

for k in range(1, MAX_ORDER + 1):
    raw_basis.append(U_std ** k)

basis = gram_schmidt(raw_basis)


# ======================================
# COMPUTE COEFFICIENTS
# ======================================
coefficients = []
energies = []

for k, phi in enumerate(basis):

    beta = np.mean(
        Y_theta * phi
    )

    energy = beta ** 2

    coefficients.append(beta)
    energies.append(energy)

    print(
        f"Mode {k+1}: "
        f"beta={beta:.6f}, "
        f"energy={energy:.6f}"
    )


# ======================================
# EXPERIMENT 2: SPECTRAL ENERGY PROFILE
# ======================================
plt.figure(figsize=(10, 6))

plt.bar(
    range(1, MAX_ORDER + 1),
    energies
)

plt.xlabel("Mode")
plt.ylabel("Projection Energy")
plt.title("Experiment 2: Empirical Spectral Energy Profile")

plt.grid(True)

plt.tight_layout()

plt.savefig("spectral_decay.png")

print("\nSaved: spectral_decay.png")


# ======================================
# EXPERIMENT 2B: CUMULATIVE ENERGY
# ======================================
total_energy = np.sum(energies)

cumulative_energy = np.cumsum(energies) / total_energy

for k, val in enumerate(cumulative_energy):
    print(
        f"Cumulative Energy ({k+1}): {val:.6f}"
    )

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, MAX_ORDER + 1),
    cumulative_energy,
    marker="o"
)

plt.xlabel("Number of Modes")
plt.ylabel("Cumulative Energy Ratio")
plt.title("Experiment 2B: Cumulative Spectral Energy")

plt.grid(True)

plt.tight_layout()

plt.savefig("cumulative_energy.png")

print("Saved: cumulative_energy.png")
