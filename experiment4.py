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

EPSILONS = [0.20, 0.10, 0.05, 0.02]

LEVELS = [16, 32, 64, 128, 256]

np.random.seed(42)


# ======================================
# COUPLED HESTON PATHS
# ======================================
def simulate_coupled_heston(n, M_fine):

    M_coarse = M_fine // 2

    dt_fine = T / M_fine
    dt_coarse = T / M_coarse

    S_fine = np.full(n, S0)
    V_fine = np.full(n, v0)

    S_coarse = np.full(n, S0)
    V_coarse = np.full(n, v0)

    X_sum_fine = np.zeros(n)

    for _ in range(M_coarse):

        # First fine half-step
        z1a = np.random.randn(n)
        z2a = np.random.randn(n)

        w1a = z1a
        w2a = rho * z1a + np.sqrt(1 - rho**2) * z2a

        # Second fine half-step
        z1b = np.random.randn(n)
        z2b = np.random.randn(n)

        w1b = z1b
        w2b = rho * z1b + np.sqrt(1 - rho**2) * z2b

        # Fine path step A
        V_fine = np.maximum(
            V_fine
            + kappa * (theta_v - V_fine) * dt_fine
            + sigma_v * np.sqrt(np.maximum(V_fine, 0)) * np.sqrt(dt_fine) * w2a,
            1e-10
        )

        S_fine = S_fine * np.exp(
            (r - 0.5 * V_fine) * dt_fine
            + np.sqrt(V_fine * dt_fine) * w1a
        )

        X_sum_fine += np.log(S_fine)

        # Fine path step B
        V_fine = np.maximum(
            V_fine
            + kappa * (theta_v - V_fine) * dt_fine
            + sigma_v * np.sqrt(np.maximum(V_fine, 0)) * np.sqrt(dt_fine) * w2b,
            1e-10
        )

        S_fine = S_fine * np.exp(
            (r - 0.5 * V_fine) * dt_fine
            + np.sqrt(V_fine * dt_fine) * w1b
        )

        X_sum_fine += np.log(S_fine)

        # Coarse coupled increment
        w1c = (w1a + w1b) / np.sqrt(2)
        w2c = (w2a + w2b) / np.sqrt(2)

        V_coarse = np.maximum(
            V_coarse
            + kappa * (theta_v - V_coarse) * dt_coarse
            + sigma_v * np.sqrt(np.maximum(V_coarse, 0)) * np.sqrt(dt_coarse) * w2c,
            1e-10
        )

        S_coarse = S_coarse * np.exp(
            (r - 0.5 * V_coarse) * dt_coarse
            + np.sqrt(V_coarse * dt_coarse) * w1c
        )

    U_fine = X_sum_fine / M_fine

    return S_fine, S_coarse, U_fine


# ======================================
# REFERENCE PRICE
# ======================================
def reference_price():

    n_ref = 200000
    M_ref = 512

    dt = T / M_ref

    S = np.full(n_ref, S0)
    V = np.full(n_ref, v0)

    for _ in range(M_ref):

        z1 = np.random.randn(n_ref)
        z2 = np.random.randn(n_ref)

        w1 = z1
        w2 = rho * z1 + np.sqrt(1 - rho**2) * z2

        V = np.maximum(
            V
            + kappa * (theta_v - V) * dt
            + sigma_v * np.sqrt(np.maximum(V, 0)) * np.sqrt(dt) * w2,
            1e-10
        )

        S = S * np.exp(
            (r - 0.5 * V) * dt
            + np.sqrt(V * dt) * w1
        )

    payoff = np.exp(-r * T) * np.maximum(S - K, 0)

    return np.mean(payoff)


# ======================================
# STANDARD MLMC
# ======================================
def standard_mlmc(eps):

    total_cost = 0
    estimate = 0.0

    # Base level
    n0 = int(1 / eps**2)

    S_base, _, _ = simulate_coupled_heston(
        n0,
        LEVELS[0]
    )

    P0 = np.exp(-r * T) * np.maximum(
        S_base - K,
        0
    )

    estimate += np.mean(P0)

    total_cost += n0 * LEVELS[0]

    # Increment levels
    for M in LEVELS[1:]:

        n = int(1 / eps**2)

        S_fine, S_coarse, _ = simulate_coupled_heston(
            n,
            M
        )

        P_fine = np.exp(-r * T) * np.maximum(
            S_fine - K,
            0
        )

        P_coarse = np.exp(-r * T) * np.maximum(
            S_coarse - K,
            0
        )

        increment = P_fine - P_coarse

        estimate += np.mean(increment)

        total_cost += n * M

    return estimate, total_cost


# ======================================
# HYBRID MLMC
# ======================================
def hybrid_mlmc(eps):

    total_cost = 0
    estimate = 0.0

    # Base level
    n0 = int(0.7 / eps**2)

    S_base, _, U_base = simulate_coupled_heston(
        n0,
        LEVELS[0]
    )

    P0 = np.exp(-r * T) * np.maximum(
        S_base - K,
        0
    )

    phi0 = (
        U_base - np.mean(U_base)
    ) / np.std(U_base)

    beta0 = np.mean(P0 * phi0)

    P0_corrected = P0 - beta0 * phi0

    estimate += np.mean(P0_corrected)

    total_cost += n0 * LEVELS[0]

    # Increment levels
    for M in LEVELS[1:]:

        n = int(0.7 / eps**2)

        S_fine, S_coarse, U = simulate_coupled_heston(
            n,
            M
        )

        P_fine = np.exp(-r * T) * np.maximum(
            S_fine - K,
            0
        )

        P_coarse = np.exp(-r * T) * np.maximum(
            S_coarse - K,
            0
        )

        increment = P_fine - P_coarse

        phi = (
            U - np.mean(U)
        ) / np.std(U)

        beta = np.mean(
            increment * phi
        )

        corrected = increment - beta * phi

        estimate += np.mean(corrected)

        total_cost += n * M

    return estimate, total_cost


# ======================================
# MAIN
# ======================================
V_true = reference_price()

standard_costs = []
hybrid_costs = []

standard_errors = []
hybrid_errors = []

for eps in EPSILONS:

    est_std, cost_std = standard_mlmc(eps)
    est_hyb, cost_hyb = hybrid_mlmc(eps)

    err_std = abs(est_std - V_true)
    err_hyb = abs(est_hyb - V_true)

    standard_costs.append(cost_std)
    hybrid_costs.append(cost_hyb)

    standard_errors.append(err_std)
    hybrid_errors.append(err_hyb)

    print(f"\nEPS = {eps}")
    print(
        f"Standard MLMC | Error={err_std:.6f} | Cost={cost_std}"
    )
    print(
        f"Hybrid MLMC   | Error={err_hyb:.6f} | Cost={cost_hyb}"
    )


# ======================================
# PLOT
# ======================================
plt.figure(figsize=(10, 6))

plt.loglog(
    standard_errors,
    standard_costs,
    marker="o",
    label="Standard MLMC"
)

plt.loglog(
    hybrid_errors,
    hybrid_costs,
    marker="o",
    label="Hybrid MLMC"
)

plt.xlabel("Absolute Error")
plt.ylabel("Computational Cost")
plt.title("Experiment 4: Hybrid MLMC Complexity")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("mlmc_complexity.png")

print("\nPlot saved: mlmc_complexity.png")
