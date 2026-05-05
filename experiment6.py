import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# ======================================
# PARAMETERS
# ======================================
TICKERS = ["SPY", "QQQ", "AAPL"]

r = 0.05
T = 1.0

N = 30000
M = 252
dt = T / M

# Shared Heston parameters
kappa = 2.0
theta_v = 0.04
sigma_v = 0.30
rho = -0.70
v0 = 0.04

np.random.seed(42)


# ======================================
# HESTON SIMULATOR
# ======================================
def simulate_heston(n, S0):

    S = np.full(n, S0)
    V = np.full(n, v0)

    X_sum = np.zeros(n)

    for _ in range(M):

        z1 = np.random.randn(n)
        z2 = np.random.randn(n)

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

        X_sum += np.log(S)

    U = X_sum / M

    return S, U


# ======================================
# CURRENT SPOT
# ======================================
def get_spot(ticker):

    data = yf.Ticker(ticker).history(
        period="1d"
    )

    return float(
        data["Close"].iloc[-1]
    )


# ======================================
# RUN SINGLE ASSET
# ======================================
def run_asset(ticker):

    S0 = get_spot(ticker)

    K = round(S0)

    S_T, U = simulate_heston(
        N,
        S0
    )

    Y = np.exp(-r * T) * np.maximum(
        S_T - K,
        0
    )

    plain_var = np.var(Y)

    # Importance Sampling
    theta_star = 0.20

    X_T = np.log(S_T)

    Lambda_theta = np.log(
        np.mean(
            np.exp(theta_star * X_T)
        )
    )

    weights = np.exp(
        -theta_star * X_T + Lambda_theta
    )

    Y_theta = Y * weights

    ais_var = np.var(Y_theta)

    # Spectral control variate
    phi = (
        U - np.mean(U)
    ) / np.std(U)

    beta = np.mean(
        Y_theta * phi
    )

    Z = Y_theta - beta * phi

    spectral_var = np.var(Z)

    return {
        "ticker": ticker,
        "plain": plain_var,
        "ais": ais_var,
        "spectral": spectral_var
    }


# ======================================
# MAIN LOOP
# ======================================
results = []

for ticker in TICKERS:

    res = run_asset(
        ticker
    )

    results.append(res)

    print(f"\n{ticker}")

    print(
        f"Plain MC: {res['plain']:.6f}"
    )

    print(
        f"AIS: {res['ais']:.6f}"
    )

    print(
        f"Spectral: {res['spectral']:.6f}"
    )

    print(
        f"Spectral Efficiency: "
        f"{res['plain']/res['spectral']:.4f}x"
    )


# ======================================
# PLOT
# ======================================
tickers = [
    r["ticker"]
    for r in results
]

plain_vals = [
    r["plain"]
    for r in results
]

spectral_vals = [
    r["spectral"]
    for r in results
]

x = np.arange(
    len(tickers)
)

width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width/2,
    plain_vals,
    width,
    label="Plain MC"
)

plt.bar(
    x + width/2,
    spectral_vals,
    width,
    label="Spectral"
)

plt.xticks(
    x,
    tickers
)

plt.ylabel("Variance")

plt.title(
    "Experiment 6: Cross-Asset Robustness"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "cross_asset_variance.png"
)

print(
    "\nPlot saved: cross_asset_variance.png"
)
