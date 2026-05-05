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

TOTAL_N = 50000
M = 252
dt = T / M

PILOT_FRACTIONS = [
    0.02,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50
]

REPLICATIONS = 30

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
# REFERENCE VALUE
# ======================================
def reference_price():

    n_ref = 200000

    S_ref, _ = simulate_heston(n_ref)

    Y_ref = np.exp(-r * T) * np.maximum(
        S_ref - K,
        0
    )

    return np.mean(Y_ref)


V_true = reference_price()


# ======================================
# EXPERIMENT
# ======================================
mse_values = []

for lam in PILOT_FRACTIONS:

    errors = []

    for _ in range(REPLICATIONS):

        pilot_n = int(TOTAL_N * lam)
        main_n = TOTAL_N - pilot_n

        # --------------------------
        # Pilot phase
        # --------------------------
        pilot_ST, pilot_U = simulate_heston(
            pilot_n
        )

        pilot_Y = np.exp(-r * T) * np.maximum(
            pilot_ST - K,
            0
        )

        phi_pilot = (
            pilot_U - np.mean(pilot_U)
        ) / np.std(pilot_U)

        beta_hat = np.mean(
            pilot_Y * phi_pilot
        )

        # --------------------------
        # Main phase
        # --------------------------
        main_ST, main_U = simulate_heston(
            main_n
        )

        main_Y = np.exp(-r * T) * np.maximum(
            main_ST - K,
            0
        )

        phi_main = (
            main_U - np.mean(main_U)
        ) / np.std(main_U)

        corrected = (
            main_Y - beta_hat * phi_main
        )

        estimator = np.mean(corrected)

        error = (
            estimator - V_true
        ) ** 2

        errors.append(error)

    mse = np.mean(errors)

    mse_values.append(mse)

    print(
        f"lambda={lam:.2f} | MSE={mse:.8f}"
    )


# ======================================
# OPTIMAL LAMBDA
# ======================================
best_idx = np.argmin(mse_values)

best_lambda = PILOT_FRACTIONS[best_idx]

print("\nOptimal pilot fraction:")
print(best_lambda)


# ======================================
# PLOT
# ======================================
plt.figure(figsize=(10, 6))

plt.plot(
    PILOT_FRACTIONS,
    mse_values,
    marker="o"
)

plt.xlabel("Pilot Fraction")
plt.ylabel("Mean Squared Error")
plt.title("Experiment 3: Pilot Allocation Study")

plt.grid(True)

plt.tight_layout()

plt.savefig("pilot_allocation_fixed.png")

print("\nPlot saved: pilot_allocation_fixed.png")
