"""
Black-Litterman Portfolio Optimiser  -  REAL market data version
================================================================
Run:   python bl_optimiser.py          (downloads data from Yahoo Finance)
Test:  python bl_optimiser.py --demo   (synthetic prices, works offline)

Install once:  pip install yfinance pandas numpy scipy matplotlib

What the script does
  1. Downloads 5 years of daily adjusted prices for 8 real assets.
  2. Gets each asset's market capitalisation -> market weights.
  3. Reverse optimisation: Pi = delta * Sigma * w_mkt   (the "neutral" returns).
  4. Blends your analyst VIEWS with Pi  ->  Black-Litterman posterior returns.
  5. Long-only mean-variance optimisation (max 40% per asset) on prior and posterior.
  6. Out-of-sample test: estimate on the first part of the data, then measure what the
     portfolios actually earned on the last 12 months.
  7. Saves two figures and prints a results summary.

IMPORTANT: the views in Section 3 are YOUR opinions. Change them to views you can
justify. Whatever results you get, report them as they are.
"""
import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
DEMO = "--demo" in sys.argv
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. SETTINGS
# ----------------------------------------------------------------------------
ASSETS = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "XOM", "GLD", "TLT"]
#   AAPL Apple | MSFT Microsoft | NVDA Nvidia | AMZN Amazon | JPM JPMorgan Chase
#   XOM Exxon Mobil | GLD gold ETF | TLT long-term US Treasury bond ETF
YEARS = 5
RF = 0.045            # annual risk-free rate: update to the current US Treasury yield
DELTA = 2.5           # risk-aversion coefficient (common default)
TAU = 0.05            # uncertainty of the prior (common default)
MAX_WEIGHT = 0.40     # long-only, no asset above 40%
HOLDOUT_DAYS = 252    # last ~12 months kept aside for the out-of-sample test
N = len(ASSETS)
IX = {a: i for i, a in enumerate(ASSETS)}


# ----------------------------------------------------------------------------
# 2. DATA
# ----------------------------------------------------------------------------
def load_prices():
    if DEMO:
        rng = np.random.default_rng(42)
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=YEARS * 252)
        vols = np.array([0.28, 0.26, 0.55, 0.35, 0.30, 0.32, 0.18, 0.14]) / np.sqrt(252)
        mu = np.array([0.20, 0.18, 0.40, 0.20, 0.12, 0.08, 0.07, 0.03]) / 252
        rets = mu + rng.standard_normal((len(idx), N)) * vols
        return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=ASSETS)
    import yfinance as yf
    px = yf.download(ASSETS, period=f"{YEARS}y", auto_adjust=True, progress=False)["Close"]
    px = px[ASSETS].dropna()
    if px.empty:
        raise RuntimeError("No price data downloaded. Check your internet connection.")
    return px


def load_market_weights():
    """Market-cap weights (the 'market portfolio' that Black-Litterman starts from)."""
    if DEMO:
        w = np.array([0.22, 0.20, 0.12, 0.15, 0.12, 0.08, 0.06, 0.05])
        return w / w.sum()
    import yfinance as yf
    caps = {}
    for a in ASSETS:
        try:
            info = yf.Ticker(a).fast_info
            caps[a] = float(info["market_cap"])
        except Exception:
            caps[a] = np.nan
    s = pd.Series(caps)
    # GLD and TLT are ETFs: Yahoo may not return a market cap. Use total net assets instead.
    for a in s[s.isna()].index:
        try:
            s[a] = float(yf.Ticker(a).info.get("totalAssets", np.nan))
        except Exception:
            pass
    if s.isna().any():
        raise RuntimeError(
            f"Could not get market size for {list(s[s.isna()].index)}. "
            "Type approximate values into MANUAL_CAPS below and re-run.")
    return (s / s.sum()).values


MANUAL_CAPS = None   # e.g. {"AAPL": 3.5e12, ...} - only if the automatic download fails


# ----------------------------------------------------------------------------
# 3. YOUR VIEWS  (edit these!)
# ----------------------------------------------------------------------------
# Each view is: a pick row (P), an expected excess return per year (Q),
# and your uncertainty about it (Omega, smaller = more confident).
#   V1: NVDA outperforms AAPL by 10% a year   (AI demand thesis)      confident
#   V2: GLD  outperforms TLT  by 4% a year    (sticky inflation)       medium
#   V3: XOM  earns 3% a year above the risk-free rate (energy supply)  unsure
P = np.zeros((3, N))
P[0, IX["NVDA"]] = 1;  P[0, IX["AAPL"]] = -1
P[1, IX["GLD"]] = 1;   P[1, IX["TLT"]] = -1
P[2, IX["XOM"]] = 1
Q = np.array([0.10, 0.04, 0.03])
OMEGA = np.diag([0.03 ** 2, 0.05 ** 2, 0.10 ** 2])


# ----------------------------------------------------------------------------
# 4. BLACK-LITTERMAN MODEL
# ----------------------------------------------------------------------------
class BlackLitterman:
    def __init__(self, cov, w_mkt, delta=DELTA, tau=TAU):
        self.cov, self.w_mkt, self.tau = cov, w_mkt, tau
        self.pi = delta * cov @ w_mkt                 # implied equilibrium EXCESS returns

    def posterior(self, P, Q, omega):
        tS_inv = np.linalg.inv(self.tau * self.cov)
        O_inv = np.linalg.inv(omega)
        M_inv = np.linalg.inv(tS_inv + P.T @ O_inv @ P)
        return M_inv @ (tS_inv @ self.pi + P.T @ O_inv @ Q)   # posterior EXCESS returns


# ----------------------------------------------------------------------------
# 5. MEAN-VARIANCE OPTIMISER (long-only, fully invested, position cap)
# ----------------------------------------------------------------------------
class MVOptimiser:
    def __init__(self, mu, cov, rf=RF, max_w=MAX_WEIGHT):
        self.mu, self.cov, self.rf, self.n = mu, cov, rf, len(mu)
        self.bounds = [(0, max_w)] * self.n
        self.cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]

    def ret(self, w): return w @ self.mu
    def vol(self, w): return np.sqrt(w @ self.cov @ w)
    def sharpe(self, w): return (self.ret(w) - self.rf) / self.vol(w)

    def _solve(self, fun, cons=None):
        w0 = np.ones(self.n) / self.n
        r = minimize(fun, w0, method="SLSQP", bounds=self.bounds,
                     constraints=cons or self.cons, options={"ftol": 1e-12, "maxiter": 1000})
        return r.x if r.success else None

    def max_sharpe(self): return self._solve(lambda w: -self.sharpe(w))
    def min_variance(self): return self._solve(self.vol)

    def frontier(self, points=100):
        r_lo = self.ret(self.min_variance())
        r_hi = self.mu.max() * 0.95
        rows = []
        for t in np.linspace(r_lo, r_hi, points):
            cons = self.cons + [{"type": "eq", "fun": lambda w, t=t: self.ret(w) - t}]
            w = self._solve(self.vol, cons)
            if w is not None:
                rows.append((self.vol(w), self.ret(w)))
        return pd.DataFrame(rows, columns=["vol", "ret"])


def run_model(returns, w_mkt):
    """Estimate everything from a block of daily returns. Returns a dict of results."""
    cov = returns.cov().values * 252
    bl = BlackLitterman(cov, w_mkt)
    mu_prior = bl.pi + RF
    mu_post = bl.posterior(P, Q, OMEGA) + RF
    opt_prior, opt_post = MVOptimiser(mu_prior, cov), MVOptimiser(mu_post, cov)
    return dict(cov=cov, mu_prior=mu_prior, mu_post=mu_post, opt_prior=opt_prior,
                opt_post=opt_post, w_prior_ms=opt_prior.max_sharpe(),
                w_post_ms=opt_post.max_sharpe(), w_post_mv=opt_post.min_variance())


# ----------------------------------------------------------------------------
# 6. RUN
# ----------------------------------------------------------------------------
prices = load_prices()
returns = prices.pct_change().dropna()
w_mkt = np.array([MANUAL_CAPS[a] for a in ASSETS]) if MANUAL_CAPS else load_market_weights()
w_mkt = w_mkt / w_mkt.sum()

print("=" * 64)
print(f"  BLACK-LITTERMAN OPTIMISER ({'DEMO' if DEMO else 'REAL'} DATA)  "
      f"{returns.index[0].date()} to {returns.index[-1].date()}")
print(f"  {len(returns)} daily observations, {N} assets")
print("=" * 64)

# --- Full-sample model ---
res = run_model(returns, w_mkt)
sample_mu = returns.mean().values * 252
sample_vol = np.sqrt(np.diag(res["cov"]))

print(f"\n{'Asset':<7}{'MktWt':>8}{'Hist.Ret':>10}{'Vol':>8}{'Prior':>8}{'Posterior':>11}")
for i, a in enumerate(ASSETS):
    print(f"{a:<7}{w_mkt[i]:>8.1%}{sample_mu[i]:>10.1%}{sample_vol[i]:>8.1%}"
          f"{res['mu_prior'][i]:>8.1%}{res['mu_post'][i]:>11.1%}")
print("\n(Hist.Ret is shown for reference only; the model uses Prior and Posterior.)")

print(f"\n{'Weights':<7}{'Prior MS':>10}{'BL MS':>9}{'BL MinVar':>11}")
for i, a in enumerate(ASSETS):
    print(f"{a:<7}{res['w_prior_ms'][i]:>10.1%}{res['w_post_ms'][i]:>9.1%}{res['w_post_mv'][i]:>11.1%}")
print(f"\nBL max-Sharpe (model, in-sample): return {res['opt_post'].ret(res['w_post_ms']):.1%}, "
      f"vol {res['opt_post'].vol(res['w_post_ms']):.1%}, "
      f"Sharpe {res['opt_post'].sharpe(res['w_post_ms']):.2f}")

# --- Out-of-sample test: fit on everything except the last HOLDOUT_DAYS ---
train, test = returns.iloc[:-HOLDOUT_DAYS], returns.iloc[-HOLDOUT_DAYS:]
tr = run_model(train, w_mkt)
strategies = {
    "Market weights": w_mkt,
    "Equal weight": np.ones(N) / N,
    "BL max-Sharpe": tr["w_post_ms"],
    "BL min-variance": tr["w_post_mv"],
}
print("\n" + "-" * 64)
print(f"  OUT-OF-SAMPLE: fit on {len(train)} days, evaluate on last {len(test)} days")
print("-" * 64)
print(f"{'Strategy':<18}{'Return':>9}{'Vol':>8}{'Sharpe':>9}")
oos = {}
for name, w in strategies.items():
    daily = test.values @ w
    r, v = daily.mean() * 252, daily.std(ddof=1) * np.sqrt(252)
    oos[name] = daily
    print(f"{name:<18}{r:>9.1%}{v:>8.1%}{(r - RF) / v:>9.2f}")
print("One 12-month window is a small sample: treat this as an illustration, not proof.")

# ----------------------------------------------------------------------------
# 7. FIGURES
# ----------------------------------------------------------------------------
ef_prior, ef_post = res["opt_prior"].frontier(), res["opt_post"].frontier()
fig, ax = plt.subplots(1, 2, figsize=(15, 6))

ax[0].plot(ef_prior.vol, ef_prior.ret, "--", color="tab:orange", label="Prior frontier")
ax[0].plot(ef_post.vol, ef_post.ret, color="tab:blue", lw=2.2, label="Black-Litterman frontier")
for i, a in enumerate(ASSETS):
    ax[0].scatter(sample_vol[i], res["mu_prior"][i], color="grey", s=35)
    ax[0].annotate(a, (sample_vol[i] + 0.004, res["mu_prior"][i]), fontsize=9)
o = res["opt_post"]
ax[0].scatter(o.vol(res["w_post_ms"]), o.ret(res["w_post_ms"]), marker="*", s=300,
              color="gold", edgecolor="k", label="BL max-Sharpe", zorder=5)
cml_x = np.linspace(0, ax[0].get_xlim()[1], 50)
ax[0].plot(cml_x, RF + o.sharpe(res["w_post_ms"]) * cml_x, ":", color="goldenrod",
           label="Capital market line")
ax[0].set_xlabel("Volatility"); ax[0].set_ylabel("Expected return")
ax[0].set_title("Efficient frontier: prior vs Black-Litterman"); ax[0].legend()
ax[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

x = np.arange(N); wd = 0.2
for k, (lab, w) in enumerate([("Market", w_mkt), ("Prior max-Sharpe", res["w_prior_ms"]),
                              ("BL max-Sharpe", res["w_post_ms"]), ("BL min-variance", res["w_post_mv"])]):
    ax[1].bar(x + (k - 1.5) * wd, w * 100, wd, label=lab)
ax[1].set_xticks(x); ax[1].set_xticklabels(ASSETS)
ax[1].set_ylabel("Weight (%)"); ax[1].set_title("Portfolio weights"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/efficient_frontier.png", dpi=160)

fig2, ax2 = plt.subplots(figsize=(9, 5))
for name, daily in oos.items():
    ax2.plot(test.index, (1 + pd.Series(daily, index=test.index)).cumprod(), label=name)
ax2.set_title(f"Out-of-sample growth of 1 (last {len(test)} trading days)")
ax2.legend(); ax2.set_ylabel("Portfolio value")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/out_of_sample.png", dpi=160)
print(f"\nSaved figures to ./{OUT_DIR}/efficient_frontier.png and out_of_sample.png")
