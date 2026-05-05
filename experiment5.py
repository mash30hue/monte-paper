import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# ======================================
# PARAMETERS
# ======================================
TICKER = "SPY"

S0 = 100.0
market_spot = yf.Ticker(TICKER).history(period="1d")["Close"].iloc[-1]

K = round(market_spot)
S0 = market_spot
r = 0.05
T = 1.0

kappa = 0.10
theta_v = 0.5853
sigma_v = 1.0723
rho = 0.4404
v0 = 0.3026

N = 50000
M = 252
dt = T / M

np.random.seed(42)


# ======================================
# HESTON SIMULATOR
# ======================================
def simulate_heston(n):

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
# MARKET DATA
# ======================================
def get_market_price():

    stock = yf.Ticker(TICKER)

    options = stock.options

    if len(options) == 0:
        return None

    expiry = options[0]

    chain = stock.option_chain(expiry)

    calls = chain.calls

    atm_idx = np.argmin(
        np.abs(calls["strike"] - K)
    )

    market_price = calls.iloc[atm_idx]["lastPrice"]

    return market_price


# ======================================
# PLAIN MC
# ======================================
S_T, U = simulate_heston(N)

Y = np.exp(-r * T) * np.maximum(
    S_T - K,
    0
)

plain_price = np.mean(Y)
plain_var = np.var(Y)


# ======================================
# IMPORTANCE SAMPLING
# ======================================
theta_star = 0.20

X_T = np.log(S_T)

# Proper cumulant normalization
Lambda_theta = np.log(
    np.mean(
        np.exp(theta_star * X_T)
    )
)

weights = np.exp(
    -theta_star * X_T + Lambda_theta
)

Y_theta = Y * weights

ais_price = np.mean(Y_theta)
ais_var = np.var(Y_theta)


# ======================================
# SPECTRAL CONTROL VARIATE
# ======================================
phi = (
    U - np.mean(U)
) / np.std(U)

beta = np.mean(
    Y_theta * phi
)

Z = Y_theta - beta * phi

spectral_price = np.mean(Z)
spectral_var = np.var(Z)


# ======================================
# MARKET COMPARISON
# ======================================
market_price = get_market_price()

print("\n==============================")
print("Experiment 5: Real Market Test")
print("==============================")

print(f"Ticker: {TICKER}")

if market_price is not None:
    print(f"Market Price: {market_price:.4f}")

print(f"Plain MC Price: {plain_price:.4f}")
print(f"AIS Price: {ais_price:.4f}")
print(f"Spectral Price: {spectral_price:.4f}")

print("\nVariance Comparison")

print(f"Plain MC: {plain_var:.6f}")
print(f"AIS: {ais_var:.6f}")
print(f"Spectral: {spectral_var:.6f}")

print("\nEfficiency Ratios")

print(f"AIS: {plain_var / ais_var:.4f}x")
print(f"Spectral: {plain_var / spectral_var:.4f}x")


# ======================================
# PLOT
# ======================================
labels = [
    "Plain MC",
    "AIS",
    "Spectral"
]

variances = [
    plain_var,
    ais_var,
    spectral_var
]

plt.figure(figsize=(8, 6))

plt.bar(
    labels,
    variances
)

plt.ylabel("Variance")
plt.title("Experiment 5: Real Market Variance")

plt.grid(True)

plt.tight_layout()

plt.savefig("real_market_variance.png")

print("\nPlot saved: real_market_variance.png")
