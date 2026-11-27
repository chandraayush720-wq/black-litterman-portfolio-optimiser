# Black-Litterman Portfolio Optimiser

A Python implementation of the **Black-Litterman model** combined with a **long-only mean-variance optimiser**, run on real market data for eight assets and tested out of sample.

## What it does
1. Downloads 5 years of daily adjusted prices (Yahoo Finance, via `yfinance`) for **AAPL, MSFT, NVDA, AMZN, JPM, XOM, GLD, TLT**.
2. Builds market-capitalisation weights and the annualised covariance matrix.
3. **Reverse optimisation:** equilibrium (prior) returns, `Pi = delta * Sigma * w_mkt`.
4. Adds three analyst views (pick matrix `P`, view returns `Q`, uncertainty `Omega`) and computes the **Black-Litterman posterior** returns.
5. Finds long-only portfolios (SLSQP, maximum 40% per asset): maximum Sharpe and minimum variance, on both prior and posterior returns.
6. Traces the **efficient frontier** and **capital market line**.
7. **Out-of-sample test:** fits on the first 1,002 days and evaluates on the final 252 days.

## Results (29 Nov 2021 to 25 Nov 2026, 1,254 daily observations)

| Asset | Market weight | Prior return | Posterior return |
|-------|--------------:|-------------:|-----------------:|
| AAPL | 30.9% | 19.0% | 19.3% |
| MSFT | 21.8% | 19.5% | 18.7% |
| NVDA | 21.6% | 34.7% | 29.7% |
| AMZN | 15.8% | 23.2% | 22.0% |
| JPM | 5.0% | 12.2% | 11.9% |
| XOM | 3.9% | 7.0% | 7.4% |
| GLD | 0.8% | 6.1% | 6.9% |
| TLT | 0.3% | 4.9% | 4.4% |

Maximum-Sharpe weights (Black-Litterman): AAPL 35.7%, MSFT 19.9%, AMZN 14.0%, NVDA 10.9%, JPM 5.1%, GLD 10.0%, XOM 4.4%, TLT 0%.

**Out of sample (last 252 trading days):**

| Strategy | Return | Volatility | Sharpe |
|----------|-------:|-----------:|-------:|
| Market weights | 13.6% | 20.6% | 0.44 |
| Equal weight | 9.8% | 14.2% | 0.38 |
| BL max-Sharpe | 14.1% | 17.9% | 0.54 |
| BL min-variance | 1.3% | 12.1% | -0.26 |

![Efficient frontier and weights](images/efficient_frontier.png)

## Limitations
- The out-of-sample test covers a single 12-month window, so it is an illustration, not proof that the model outperforms.
- The views (NVDA beats AAPL by 10% a year, GLD beats TLT by 4%, XOM earns 3% above the risk-free rate) are the author's own assumptions and can be changed in the script.
- Market-cap weights make large technology stocks dominate and the ETFs very small.
- The minimum-variance portfolio concentrated 40% in TLT and performed poorly in the test period.
- Educational project, not investment advice.

## Run it
```bash
pip install -r requirements.txt
python bl_optimiser.py
```
Figures are saved to `outputs/`. Use `python bl_optimiser.py --demo` to test offline with synthetic prices. In Google Colab, paste the script into a cell and run it.

## Tools
Python, pandas, numpy, scipy (SLSQP), matplotlib, yfinance.
