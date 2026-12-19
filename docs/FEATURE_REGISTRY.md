# Feature Registry

_Auto-generated 2026-12-19 18:09 UTC — do not edit by hand._
_Regenerate with_ `python -m src.reporting.feature_docs`

Every feature computed in this project is listed here, whether or not it worked. Features that failed are kept deliberately: the count of things tried is the denominator in the multiple-testing correction applied to the final model, so deleting the failures would inflate every headline number downstream.

- **Registered features:** 151
- **Evaluated at horizon 21d:** 124
- **Total feature × horizon × asset-class tests:** 599
- **Total trials (incl. model variants):** 661

## Coverage by asset class

A feature store is only useful if it records WHERE each feature applies. Book-to-market is meaningless for gold futures; futures carry is meaningless for a single stock. Every feature declares its valid asset classes and how it is scored.

| Asset class | Features | Evaluation |
|---|---|---|
| `us_equity_large` | 124 | cross-sectional |
| `us_equity_midsmall` | 124 | cross-sectional |
| `intl_equity_etf` | 13 | time series |
| `fixed_income` | 14 | time series |
| `commodity` | 14 | time series |
| `fx` | 14 | time series |
| `crypto` | 13 | time series |
| `volatility` | 23 | time series |
| `reit` | 12 | time series |
| `equity_option` | 4 | cross-sectional |

## Results outside US equities

Scored as vol-scaled signal portfolios with Newey–West t-statistics on non-overlapping periods. Features are oriented by their pre-registered sign first, so **t ≥ +2 confirms** the hypothesis and **t ≤ −2 contradicts** it — a significant negative result is a refutation, not a discovery, and is labelled as such.

Newey–West t by asset class:

| Feature | commodity | crypto | fixed_income | fx | intl_equity_etf | reit | volatility |
|---|---|---|---|---|---|---|---|
| `ca_curve_slope` | — | — | **+2.11** | — | — | — | — |
| `ca_dollar_beta` | +0.76 | -0.36 | +1.16 | -0.58 | +1.40 | — | — |
| `ca_drawdown` | -0.75 | _-2.25_ | -1.19 | -0.08 | _-2.93_ | _-3.85_ | +1.76 |
| `ca_equity_beta` | -0.96 | -0.99 | -0.62 | -0.17 | -1.72 | _-2.28_ | -0.88 |
| `ca_long_run_reversal` | +1.29 | -0.43 | +0.29 | +0.57 | +0.67 | -1.43 | -0.38 |
| `ca_realized_vol` | -1.10 | _-2.50_ | _-2.32_ | -0.49 | _-2.26_ | _-2.76_ | **+2.76** |
| `ca_roll_drag` | +1.44 | — | — | — | — | — | — |
| `ca_skew_252` | +1.46 | -1.77 | +1.36 | +0.32 | +1.37 | +0.92 | +0.54 |
| `ca_value_5y` | -0.83 | -1.02 | -0.44 | +0.29 | -1.10 | -0.63 | -0.35 |
| `ca_value_momentum_combo` | -0.46 | +1.32 | +1.04 | +0.62 | +0.56 | +1.32 | **+2.86** |
| `ca_vix_term_structure` | — | — | — | — | — | — | **+2.45** |
| `ca_vol_trend` | -0.93 | _-2.85_ | _-2.13_ | +0.32 | -1.43 | -1.69 | +1.50 |
| `fx_vol_carry_proxy` | — | — | — | -0.34 | — | — | — |
| `opt_iv_rv_spread` | — | — | — | — | — | — | +0.75 |
| `opt_skew_index` | — | — | — | — | — | — | +1.64 |
| `opt_variance_risk_premium` | — | — | — | — | — | — | +1.17 |
| `opt_vvix_ratio` | — | — | — | — | — | — | +1.56 |
| `tsmom_12m` | +0.47 | +1.86 | **+2.63** | -0.24 | +0.01 | +0.62 | +1.03 |
| `tsmom_1m` | -1.72 | -1.72 | -1.15 | -1.64 | -0.54 | +0.94 | -1.14 |
| `tsmom_3m` | +0.06 | +1.63 | **+3.30** | -0.14 | +0.68 | -0.61 | +0.05 |
| `tsmom_vol_scaled` | +0.72 | +1.39 | **+3.42** | +0.28 | +0.94 | -0.19 | -0.01 |
| `vxf_basis_change_21d` | — | — | — | — | — | — | +1.24 |
| `vxf_basis_m1_spot` | — | — | — | — | — | — | +1.55 |
| `vxf_curve_convexity` | — | — | — | — | — | — | +0.02 |
| `vxf_front_oi_share` | — | — | — | — | — | — | -0.92 |
| `vxf_roll_yield` | — | — | — | — | — | — | +1.22 |
| `vxf_slope_m1_m2` | — | — | — | — | — | — | +1.27 |

**bold** = confirmed · _italic_ = contradicted (significant, opposite sign)

## Column meanings

| Column | Meaning |
|---|---|
| `IC` | Mean cross-sectional Spearman rank correlation between the feature and forward return |
| `IC-IR` | Mean IC ÷ std(IC), annualized — the feature's information ratio as a signal |
| `t-NW` | Newey–West t-statistic on mean IC (autocorrelation-robust; overlapping windows make the naive t far too generous) |
| `LS Sharpe` | Annualized Sharpe of a decile long–short portfolio, **gross** |
| `Net` | Same, **after** spread + impact + commission |
| `Sign?` | Whether the realized sign matched the pre-registered `expected_sign` |
| `Status` | `kept` · `rejected` · `flagged` (suspicious — likely leakage, under investigation) |

## Results by category

### Momentum  (15)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `industry_mom_12_1` | Industry Momentum (12-1) | Moskowitz & Grinblatt (1999) | +1 | 0.0052 | 0.094 | 0.51 | 0.12 | 0.10 | ✅ | rejected |
| `intraday_mom_12_1` | Intraday Momentum (12-1) | Lou, Polk & Skouras (2019, JFE) | -1 | 0.0059 | 0.110 | 0.55 | -0.13 | -0.15 | ❌ | rejected |
| `mom_12_1` | Momentum 12-1 | Jegadeesh & Titman (1993); Asness, Moskowitz & Pedersen (2013) | +1 | -0.0034 | -0.053 | -0.26 | 0.02 | 0.00 | ❌ | rejected |
| `mom_6_1` | Momentum 6-1 | Jegadeesh & Titman (1993) | +1 | -0.0097 | -0.166 | -0.93 | -0.03 | -0.06 | ❌ | rejected |
| `mom_consistency` | Momentum Consistency | Grinblatt & Moskowitz (2004), 'Predicting stock price movements from past returns: the role of consistency' | +1 | 0.0047 | 0.090 | 0.45 | 0.06 | 0.04 | ✅ | rejected |
| `mom_intermediate` | Intermediate Momentum (12-7) | Novy-Marx (2012), 'Is momentum really momentum?' | +1 | 0.0043 | 0.077 | 0.33 | 0.00 | -0.02 | ✅ | rejected |
| `mom_recent` | Recent Momentum (6-2) | Novy-Marx (2012) | +1 | -0.0070 | -0.124 | -0.74 | 0.03 | -0.00 | ❌ | rejected |
| `mom_vol_scaled` | Volatility-Scaled Momentum | Barroso & Santa-Clara (2015); Moreira & Muir (2017) | +1 | -0.0026 | -0.041 | -0.21 | 0.03 | 0.01 | ❌ | rejected |
| `overnight_mom_12_1` | Overnight Momentum (12-1) | Lou, Polk & Skouras (2019, JFE), 'A tug of war' | +1 | -0.0101 | -0.245 | -1.11 | -0.09 | -0.11 | ❌ | rejected |
| `prox_52w_high` | 52-Week High Proximity | George & Hwang (2004) | +1 | -0.0079 | -0.112 | -0.54 | -0.13 | -0.16 | ❌ | rejected |
| `prox_52w_low` | 52-Week Low Proximity | George & Hwang (2004); Bhootra & Hur (2013) | +1 | 0.0025 | 0.049 | 0.24 | 0.17 | 0.14 | ✅ | rejected |
| `rel_to_industry_mom` | Momentum Relative to Industry | Moskowitz & Grinblatt (1999); Asness, Porter & Stevens (2000) | +1 | -0.0031 | -0.061 | -0.29 | 0.02 | -0.01 | ❌ | rejected |
| `tsmom_12m` | Time-Series Momentum (12m) | Moskowitz, Ooi & Pedersen (2012, JFE), 'Time series momentum' | +1 | — | — | — | — | — | — | — |
| `tsmom_3m` | Time-Series Momentum (3m) | Moskowitz, Ooi & Pedersen (2012) | +1 | — | — | — | — | — | — | — |
| `tsmom_vol_scaled` | Volatility-Scaled TSMOM | Moskowitz, Ooi & Pedersen (2012); Barroso & Santa-Clara (2015) | +1 | — | — | — | — | — | — | — |

### Reversal  (7)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `ca_long_run_reversal` | Long-Run Reversal (3y) | De Bondt & Thaler (1985); Asness, Moskowitz & Pedersen (2013) | +1 | — | — | — | — | — | — | — |
| `industry_mom_1m` | Industry Reversal (1m) | Hameed & Mian (2015), 'Industries and Stock Return Reversals' | -1 | -0.0011 | -0.020 | -0.10 | 0.21 | 0.15 | ✅ | rejected |
| `overnight_rev_1m` | Overnight Reversal (1m) | Berkman, Koch, Tuttle & Zhang (2012, JFQA) | -1 | -0.0099 | -0.235 | -1.21 | 0.30 | 0.23 | ✅ | rejected |
| `rev_1m` | Short-Term Reversal (1m) | Jegadeesh (1990); Lehmann (1990) | -1 | -0.0023 | -0.045 | -0.23 | 0.13 | 0.06 | ✅ | rejected |
| `rev_1w` | Short-Term Reversal (1w) | Da, Liu & Schaumburg (2014) | -1 | -0.0109 | -0.249 | -1.13 | 0.17 | 0.10 | ✅ | rejected |
| `rev_lt` | Long-Term Reversal (36-13) | De Bondt & Thaler (1985) | -1 | 0.0135 | 0.260 | 0.96 | -0.08 | -0.10 | ❌ | rejected |
| `tsmom_1m` | Time-Series Reversal (1m) | Moskowitz, Ooi & Pedersen (2012); Baltas & Kosowski (2013) | -1 | — | — | — | — | — | — | — |

### Value  (12)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `book_to_market` | Book-to-Market | Rosenberg, Reid & Lanstein (1985); Fama & French (1992) | +1 | -0.0103 | -0.228 | -0.94 | -0.15 | -0.16 | ❌ | rejected |
| `ca_value_5y` | Cross-Asset Value (5-year reversal) | Asness, Moskowitz & Pedersen (2013, JF), 'Value and momentum everywhere' | +1 | — | — | — | — | — | — | — |
| `ca_value_momentum_combo` | Value + Momentum Combination | Asness, Moskowitz & Pedersen (2013) | +1 | — | — | — | — | — | — | — |
| `cashflow_yield` | Cash Flow Yield | Lakonishok, Shleifer & Vishny (1994) | +1 | 0.0066 | 0.149 | 0.57 | 0.22 | 0.21 | ✅ | rejected |
| `dividend_yield` | Dividend Yield | Litzenberger & Ramaswamy (1979) | +1 | 0.0059 | 0.118 | 0.45 | 0.19 | 0.18 | ✅ | rejected |
| `earnings_yield` | Earnings Yield | Basu (1977) | +1 | 0.0073 | 0.188 | 0.82 | 0.10 | 0.09 | ✅ | rejected |
| `ebit_to_ev` | EBIT / Enterprise Value | Gray & Vogel (2012), 'Analyzing Valuation Measures' | +1 | 0.0018 | 0.045 | 0.20 | 0.04 | 0.03 | ✅ | rejected |
| `fcf_yield` | Free Cash Flow Yield | Hou, Xue & Zhang (2015); practitioner standard | +1 | 0.0169 | 0.415 | 1.71 | 0.44 | 0.44 | ✅ | rejected |
| `ind_adj_book_to_market` | Industry-Adjusted Book-to-Market | Cohen & Polk (1998); Asness, Porter & Stevens (2000) | +1 | -0.0075 | -0.196 | -0.77 | -0.12 | -0.13 | ❌ | rejected |
| `ind_adj_fcf_yield` | Industry-Adjusted FCF Yield | Asness, Porter & Stevens (2000), applied to the strongest standalone feature in this project | +1 | 0.0088 | 0.265 | 1.06 | 0.35 | 0.34 | ✅ | rejected |
| `rnd_to_mcap` | R&D to Market Cap | Chan, Lakonishok & Sougiannis (2001) | +1 | 0.0175 | 0.402 | 1.80 | 0.63 | 0.62 | ✅ | rejected |
| `sales_yield` | Sales Yield | Barbee, Mukherji & Raines (1996) | +1 | 0.0084 | 0.198 | 0.78 | 0.25 | 0.24 | ✅ | rejected |

### Quality  (8)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `altman_z` | Altman Z-Score | Altman (1968) | +1 | 0.0081 | 0.174 | 0.74 | 0.07 | 0.06 | ✅ | rejected |
| `asset_turnover` | Asset Turnover | Soliman (2008), DuPont decomposition | +1 | 0.0151 | 0.434 | 1.79 | 0.54 | 0.53 | ✅ | rejected |
| `cash_to_assets` | Cash Holdings | Palazzo (2012) | +1 | 0.0167 | 0.398 | 1.77 | 0.51 | 0.51 | ✅ | rejected |
| `current_ratio` | Current Ratio | Piotroski (2000), F-score liquidity component | +1 | 0.0026 | 0.058 | 0.26 | 0.18 | 0.17 | ✅ | rejected |
| `earnings_vol` | Earnings Volatility | Dichev & Tang (2009) | -1 | -0.0115 | -0.371 | -1.52 | 0.02 | 0.01 | ✅ | rejected |
| `leverage` | Book Leverage | Bhandari (1988) | +1 | -0.0049 | -0.153 | -0.66 | -0.09 | -0.10 | ❌ | rejected |
| `piotroski_f` | Piotroski F-Score | Piotroski (2000) | +1 | 0.0097 | 0.428 | 2.00 | 0.04 | 0.01 | ✅ | rejected |
| `sbc_to_revenue` | Stock Comp Intensity ⭐ | Novel; motivated by the earnings-quality literature | -1 | 0.0117 | 0.273 | 1.25 | -0.27 | -0.27 | ❌ | rejected |

### Profitability  (8)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `cfroa` | Cash Flow Return on Assets | Sloan (1996); Piotroski (2000) | +1 | 0.0112 | 0.292 | 1.15 | 0.21 | 0.21 | ✅ | rejected |
| `gross_margin` | Gross Margin | Novy-Marx (2013) | +1 | 0.0075 | 0.203 | 0.79 | 0.06 | 0.05 | ✅ | rejected |
| `gross_profitability` | Gross Profitability | Novy-Marx (2013), 'The Other Side of Value' | +1 | 0.0116 | 0.329 | 1.20 | 0.16 | 0.15 | ✅ | rejected |
| `ind_adj_profitability` | Industry-Adjusted Profitability | Novy-Marx (2013); Asness, Frazzini & Pedersen (2019) QMJ | +1 | 0.0138 | 0.765 | 3.18 | 0.66 | 0.65 | ✅ | kept |
| `operating_margin` | Operating Margin | Soliman (2008), DuPont analysis | +1 | -0.0008 | -0.024 | -0.09 | -0.17 | -0.18 | ❌ | rejected |
| `operating_profitability` | Operating Profitability | Fama & French (2015), five-factor model (RMW) | +1 | 0.0148 | 0.707 | 3.08 | 0.60 | 0.59 | ✅ | kept |
| `roa` | Return on Assets | Balakrishnan, Bartov & Faurel (2010) | +1 | 0.0068 | 0.171 | 0.67 | 0.09 | 0.08 | ✅ | rejected |
| `roe` | Return on Equity | Haugen & Baker (1996); Hou, Xue & Zhang (2015) q-factor ROE | +1 | 0.0057 | 0.185 | 0.76 | 0.20 | 0.19 | ✅ | rejected |

### Investment  (3)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `asset_growth` | Asset Growth | Cooper, Gulen & Schill (2008) | -1 | 0.0042 | 0.143 | 0.55 | -0.13 | -0.14 | ❌ | rejected |
| `capex_intensity` | Capex Intensity | Titman, Wei & Xie (2004) | -1 | -0.0124 | -0.381 | -1.48 | 0.27 | 0.27 | ✅ | rejected |
| `noa_growth` | Net Operating Asset Growth | Hirshleifer, Hou, Teoh & Zhang (2004) | -1 | -0.0000 | -0.002 | -0.01 | 0.11 | 0.09 | ✅ | rejected |

### Size  (1)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `size_log_mcap` | Size (log market cap) | Banz (1981); Fama & French (1992) | -1 | -0.0046 | -0.123 | -0.52 | 0.02 | 0.01 | ✅ | rejected |

### Volatility  (25)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `beta_252` | CAPM Beta (12m) | Frazzini & Pedersen (2014), 'Betting Against Beta' | -1 | 0.0083 | 0.093 | 0.42 | -0.22 | -0.22 | ❌ | rejected |
| `beta_downside` | Downside Beta | Ang, Chen & Xing (2006) | +1 | 0.0121 | 0.149 | 0.66 | 0.27 | 0.26 | ✅ | rejected |
| `ca_drawdown` | Drawdown from 12m High | George & Hwang (2004) 52-week high; Daniel & Moskowitz (2016) momentum crashes | +1 | — | — | — | — | — | — | — |
| `ca_equity_beta` | Beta to Equity Market | Frazzini & Pedersen (2014), 'Betting Against Beta' -- tested across equities, bonds, credit and futures | -1 | — | — | — | — | — | — | — |
| `ca_realized_vol` | Realized Volatility (60d) | Ang, Hodrick, Xing & Zhang (2006); Barroso & Santa-Clara (2015) | -1 | — | — | — | — | — | — | — |
| `ca_skew_252` | Realized Skewness (12m) | Fernandez-Perez, Frijns, Fuertes & Miffre (2018, JBF), 'The skewness of commodity futures returns' | -1 | — | — | — | — | — | — | — |
| `ca_vol_trend` | Volatility Trend (1m vs 12m) | Moreira & Muir (2017), 'Volatility-managed portfolios' | -1 | — | — | — | — | — | — | — |
| `coskewness` | Coskewness | Harvey & Siddique (2000) | -1 | 0.0054 | 0.120 | 0.53 | 0.09 | 0.06 | ❌ | rejected |
| `downside_vol_252` | Downside Semi-Deviation (12m) | Ang, Chen & Xing (2006), 'Downside Risk' | +1 | 0.0054 | 0.073 | 0.31 | 0.23 | 0.22 | ✅ | rejected |
| `fx_vol_carry_proxy` | FX Volatility Risk Proxy | Menkhoff, Sarno, Schmeling & Schrimpf (2012, JF), 'Carry trades and global foreign exchange volatility' | -1 | — | — | — | — | — | — | — |
| `ind_adj_ivol` | Industry-Adjusted Idiosyncratic Vol | Ang et al. (2006), industry-adjusted | -1 | -0.0037 | -0.080 | -0.33 | -0.09 | -0.10 | ✅ | rejected |
| `ivol_capm_21` | Idiosyncratic Volatility (1m, CAPM) | Ang, Hodrick, Xing & Zhang (2006) | -1 | -0.0035 | -0.069 | -0.31 | -0.10 | -0.15 | ✅ | rejected |
| `ivol_capm_252` | Idiosyncratic Volatility (12m, CAPM) | Ang, Hodrick, Xing & Zhang (2006) | -1 | -0.0024 | -0.038 | -0.16 | -0.13 | -0.13 | ✅ | rejected |
| `kurt_252` | Realized Kurtosis (12m) | Amaya, Christoffersen, Jacobs & Vasquez (2015) | +0 | 0.0054 | 0.185 | 0.83 | 0.25 | 0.23 | — | rejected |
| `max_ret_1m` | MAX (highest daily return, 1m) | Bali, Cakici & Whitelaw (2011), 'Maxing Out' | -1 | 0.0026 | 0.044 | 0.20 | -0.26 | -0.31 | ❌ | rejected |
| `min_ret_1m` | MIN (lowest daily return, 1m) | Bali, Cakici & Whitelaw (2011) | +1 | -0.0042 | -0.069 | -0.32 | -0.24 | -0.29 | ❌ | rejected |
| `opt_skew_index` | CBOE SKEW Index | CBOE SKEW; Bali & Murray (2013) on risk-neutral skewness | -1 | — | — | — | — | — | — | — |
| `opt_vvix_ratio` | VVIX / VIX (vol-of-vol) | Park (2015, JFE) on VVIX; Baltussen, van Bekkum & van der Grient (2018) on uncertainty about risk | -1 | — | — | — | — | — | — | — |
| `semivar_ratio` | Semivariance Ratio | Barndorff-Nielsen, Kinnebrock & Shephard (2010) | -1 | 0.0037 | 0.085 | 0.44 | -0.01 | -0.03 | ❌ | rejected |
| `skew_252` | Realized Skewness (12m) | Boyer, Mitton & Vorkink (2010) | -1 | 0.0006 | 0.019 | 0.10 | 0.17 | 0.15 | ❌ | rejected |
| `var_ratio_lo_mac` | Variance Ratio (Lo-MacKinlay) | Lo & MacKinlay (1988) | +0 | -0.0022 | -0.062 | -0.29 | -0.08 | -0.10 | — | rejected |
| `vol_21` | Total Volatility (1m) | Ang et al. (2006); Blitz & van Vliet (2007) | -1 | 0.0022 | 0.032 | 0.15 | -0.23 | -0.26 | ❌ | rejected |
| `vol_252` | Total Volatility (12m) | Blitz & van Vliet (2007) | -1 | 0.0042 | 0.052 | 0.22 | -0.21 | -0.22 | ❌ | rejected |
| `vol_of_vol` | Volatility of Volatility | Baltussen, van Bekkum & van der Grient (2018), 'Unknown Unknowns: Uncertainty About Risk' | -1 | 0.0076 | 0.115 | 0.50 | -0.22 | -0.22 | ❌ | rejected |
| `vol_trend` | Volatility Trend (1m vs 12m) ⭐ | Novel composite of Ang et al. (2006) and Moreira & Muir (2017) | -1 | 0.0031 | 0.090 | 0.43 | -0.16 | -0.27 | ❌ | rejected |

### Liquidity  (6)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `amihud_illiq` | Amihud Illiquidity | Amihud (2002) | +1 | 0.0020 | 0.056 | 0.24 | -0.17 | -0.17 | ✅ | rejected |
| `dollar_vol_21` | Dollar Volume (1m) | Brennan, Chordia & Subrahmanyam (1998) | -1 | -0.0015 | -0.050 | -0.24 | -0.28 | -0.30 | ✅ | rejected |
| `hl_spread_cs` | High-Low Spread Estimator | Corwin & Schultz (2012) | +1 | -0.0004 | -0.006 | -0.03 | 0.22 | 0.21 | ❌ | rejected |
| `illiq_trend` | Illiquidity Trend ⭐ | Novel; extends Amihud (2002) to its own time trend | -1 | -0.0025 | -0.061 | -0.31 | 0.15 | 0.08 | ✅ | rejected |
| `turnover_21` | Share Turnover (1m) | Datar, Naik & Radcliffe (1998) | -1 | 0.0062 | 0.129 | 0.55 | -0.22 | -0.24 | ❌ | rejected |
| `zero_ret_days` | Zero-Return Day Frequency | Lesmond, Ogden & Trzcinka (1999) | +1 | -0.0028 | -0.114 | -0.49 | 0.04 | 0.02 | ❌ | rejected |

### Volume  (2)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `volume_trend` | Abnormal Volume (1m vs 12m) | Gervais, Kaniel & Mingelgrin (2001), 'The High-Volume Return Premium' | +1 | 0.0034 | 0.126 | 0.60 | 0.20 | 0.10 | ✅ | rejected |
| `volume_vol` | Volume Volatility | Chordia, Subrahmanyam & Anshuman (2001) | -1 | 0.0005 | 0.018 | 0.08 | -0.13 | -0.15 | ❌ | rejected |

### Accruals  (1)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `accruals` | Accruals (cash-flow method) | Sloan (1996) | -1 | -0.0024 | -0.092 | -0.39 | 0.13 | 0.11 | ✅ | rejected |

### Issuance  (3)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `buyback_yield` | Buyback Yield | Ikenberry, Lakonishok & Vermaelen (1995) | +1 | 0.0173 | 0.507 | 2.16 | 0.48 | 0.47 | ✅ | kept |
| `net_share_issuance` | Net Share Issuance | Pontiff & Woodgate (2008); Daniel & Titman (2006) | -1 | -0.0200 | -0.652 | -2.90 | 0.49 | 0.48 | ✅ | kept |
| `shareholder_yield` | Total Shareholder Yield | Boudoukh, Michaely, Richardson & Roberts (2007) | +1 | 0.0190 | 0.466 | 1.85 | 0.33 | 0.32 | ✅ | rejected |

### Short Interest  (4)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `days_to_cover` | Days to Cover ⭐ | Boehmer, Jones & Zhang (2008); Hong, Li, Ni, Scheinkman & Yan (2016) | -1 | -0.0114 | -0.447 | -1.55 | 0.54 | 0.48 | ✅ | rejected |
| `short_interest_change` | Short Interest Change ⭐ | Diether, Lee & Werner (2009); Boehmer, Jones & Zhang (2008) | -1 | 0.0014 | 0.088 | 0.34 | 0.13 | -0.07 | ❌ | rejected |
| `short_interest_ratio` | Short Interest / Shares Outstanding ⭐ | Asquith, Pathak & Ritter (2005); Boehmer, Jones & Zhang (2008) | -1 | -0.0197 | -0.530 | -1.78 | 0.33 | 0.31 | ✅ | rejected |
| `short_interest_trend` | Short Interest 6-Report Trend ⭐ | Novel; extends Diether, Lee & Werner (2009) to a longer window | -1 | 0.0033 | 0.153 | 0.61 | -0.06 | -0.14 | ❌ | rejected |

### Insider  (7)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `insider_buy_sell_ratio_12m` | Insider Buy/Sell Ratio (12m) ⭐ | Seyhun (1998), 'Investment Intelligence from Insider Trading' | +1 | 0.0037 | 0.147 | 0.61 | 0.22 | 0.21 | ✅ | rejected |
| `insider_buy_value_6m` | Insider PURCHASES only (6m, % of mkt cap) ⭐ | Lakonishok & Lee (2001) | +1 | 0.0031 | 0.142 | 0.67 | 0.15 | 0.13 | ✅ | rejected |
| `insider_buyer_count_6m` | Distinct Insider Buyers (6m) ⭐ | Seyhun (1986) | +1 | 0.0026 | 0.127 | 0.59 | 0.16 | 0.13 | ✅ | rejected |
| `insider_net_buy_shares_12m` | Insider Net Buying (12m, % shares out) ⭐ | Jeng, Metrick & Zeckhauser (2003) | +1 | 0.0132 | 0.474 | 1.87 | 0.46 | 0.45 | ✅ | rejected |
| `insider_net_buy_value_6m` | Insider Net Buying (6m, % of mkt cap) ⭐ | Lakonishok & Lee (2001); Jeng, Metrick & Zeckhauser (2003) | +1 | 0.0022 | 0.067 | 0.27 | 0.23 | 0.21 | ✅ | rejected |
| `insider_officer_net_buy_6m` | Officer/Director Net Buying (6m) ⭐ | Lakonishok & Lee (2001); Fidrmuc, Goergen & Renneboog (2006) | +1 | 0.0045 | 0.141 | 0.57 | 0.30 | 0.28 | ✅ | rejected |
| `insider_sell_value_6m` | Insider SALES only (6m, % of mkt cap) ⭐ | Lakonishok & Lee (2001) | +0 | -0.0028 | -0.089 | -0.35 | -0.24 | -0.26 | — | rejected |

### Earnings  (5)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `ea_car3` | Earnings Announcement Return (CAR[-1,+1]) | Chan, Jegadeesh & Lakonishok (1996); Brandt, Kishore, Santa-Clara & Venkatachalam (2008) | +1 | 0.0009 | 0.037 | 0.18 | 0.01 | -0.05 | ✅ | rejected |
| `earnings_growth_yoy` | Earnings Growth (YoY, TTM) | Hou, Xue & Zhang (2015) | +1 | -0.0006 | -0.020 | -0.07 | -0.06 | -0.07 | ❌ | rejected |
| `margin_change` | Gross Margin Change (YoY) | Piotroski (2000), F-score component | +1 | 0.0009 | 0.034 | 0.16 | 0.15 | 0.14 | ✅ | rejected |
| `revenue_growth_yoy` | Revenue Growth (YoY, TTM) | Lakonishok, Shleifer & Vishny (1994) | -1 | 0.0018 | 0.054 | 0.20 | -0.07 | -0.08 | ❌ | rejected |
| `sue` | Standardized Unexpected Earnings | Foster, Olsen & Shevlin (1984); Bernard & Thomas (1989) | +1 | 0.0058 | 0.231 | 0.85 | 0.04 | 0.01 | ✅ | rejected |

### Sentiment  (3)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `attention_spike` | Attention Spike (Wikipedia) ⭐ | Da, Engelberg & Gao (2011), 'In Search of Attention' | -1 | -0.0088 | -0.427 | -1.49 | 0.33 | 0.23 | ✅ | rejected |
| `attention_trend` | Attention Trend (3m vs 12m) ⭐ | Novel; extends Da, Engelberg & Gao (2011) to a slower window | -1 | -0.0099 | -0.473 | -1.57 | 0.34 | 0.29 | ✅ | rejected |
| `attention_vol` | Attention Volatility ⭐ | Novel; motivated by Andrei & Hasler (2015) on attention and return volatility | -1 | -0.0072 | -0.349 | -1.25 | -0.09 | -0.12 | ✅ | rejected |

### Seasonality  (1)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `seasonality_same_month` | Same-Calendar-Month Seasonality | Heston & Sadka (2008) | +1 | -0.0122 | -0.334 | -1.39 | -0.00 | -0.11 | ❌ | rejected |

### Term Structure  (10)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `ca_curve_slope` | Yield Curve Slope | Fama & Bliss (1987); Campbell & Shiller (1991); Koijen, Moskowitz, Pedersen & Vrugt (2018) 'Carry' | +1 | — | — | — | — | — | — | — |
| `ca_roll_drag` | ETF vs Futures Roll Drag ⭐ | Gorton & Rouwenhorst (2006); Erb & Harvey (2006), 'The strategic and tactical value of commodity futures' | -1 | — | — | — | — | — | — | — |
| `ca_vix_term_structure` | VIX Term Structure (roll yield) | Johnson (2017, JFE), 'Risk premia and the VIX term structure'; Eraker & Wu (2017) on the negative VIX-futures risk premium | +1 | — | — | — | — | — | — | — |
| `opt_iv_rv_spread` | Implied minus Realized Volatility | Goyal & Saretto (2009, JFE), 'Cross-section of option returns and stock volatility' | -1 | — | — | — | — | — | — | — |
| `opt_variance_risk_premium` | Variance Risk Premium | Bollerslev, Tauchen & Zhou (2009, RFS); Carr & Wu (2009) | -1 | — | — | — | — | — | — | — |
| `vxf_basis_change_21d` | Basis Momentum (21d) | Boons & Prado (2019, JF), 'Basis momentum' | +1 | — | — | — | — | — | — | — |
| `vxf_basis_m1_spot` | Front Futures Basis vs Spot VIX | Johnson (2017, JFE); Eraker & Wu (2017), 'Explaining the negative returns to volatility claims' | -1 | — | — | — | — | — | — | — |
| `vxf_curve_convexity` | VIX Curve Convexity M1-2*M2+M3 | Nelson & Siegel (1987) curvature factor, applied to VIX futures | +0 | — | — | — | — | — | — | — |
| `vxf_roll_yield` | Maturity-Scaled Roll Yield ⭐ | Erb & Harvey (2006); Gorton & Rouwenhorst (2006) | +1 | — | — | — | — | — | — | — |
| `vxf_slope_m1_m2` | VIX Futures Curve Slope M1/M2 | Johnson (2017, JFE), 'Risk premia and the VIX term structure' | +1 | — | — | — | — | — | — | — |

### Macro  (1)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `ca_dollar_beta` | Beta to the US Dollar | Lustig, Roussanov & Verdelhan (2011), 'Common risk factors in currency markets'; Bakshi & Panayotov (2013) on commodities | -1 | — | — | — | — | — | — | — |

### Technical  (4)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `bollinger_pos` | Bollinger Band Position | Bollinger (2001); mean-reversion literature | -1 | -0.0160 | -0.379 | -1.74 | 0.40 | 0.31 | ✅ | rejected |
| `dist_sma_200` | Distance from 200-day SMA | Brock, Lakonishok & LeBaron (1992) | +1 | -0.0058 | -0.092 | -0.53 | 0.00 | -0.02 | ❌ | rejected |
| `macd_norm` | MACD (normalized) | Appel (1979); evaluated in Neely et al. (2014) | +1 | -0.0031 | -0.058 | -0.29 | -0.02 | -0.07 | ❌ | rejected |
| `rsi_14` | RSI (14) | Wilder (1978); tested in Lo, Mamaysky & Wang (2000) | -1 | -0.0128 | -0.272 | -1.30 | 0.29 | 0.22 | ✅ | rejected |

### Text  (4)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `filing_8k_intensity` | 8-K Filing Intensity ⭐ | Novel; related to Niessner (2015) on disclosure timing | +0 | -0.0074 | -0.330 | -1.48 | -0.15 | -0.17 | — | rejected |
| `filing_delay` | Filing Delay ⭐ | Alford, Jones & Zmijewski (1994); Bartov & Konchitchki (2017) | -1 | -0.0059 | -0.285 | -1.14 | 0.30 | 0.25 | ✅ | rejected |
| `filing_delay_change` | Filing Delay Change (YoY) ⭐ | Novel; extends the filing-delay literature to its change | -1 | -0.0036 | -0.245 | -1.02 | 0.08 | 0.05 | ✅ | rejected |
| `filing_size_change` | 10-K Size Change (YoY) ⭐ | Proxy for Cohen, Malloy & Nguyen (2020), 'Lazy Prices' | -1 | -0.0064 | -0.404 | -1.81 | 0.47 | 0.45 | ✅ | rejected |

### Interaction  (3)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `beta_x_volregime` | Beta x Volatility Regime ⭐ | Novel; motivated by Frazzini & Pedersen (2014) and Moreira & Muir (2017) | -1 | 0.0080 | 0.090 | 0.40 | -0.19 | -0.20 | ❌ | rejected |
| `ivol_x_termstructure` | Idio Vol x VIX Term Structure ⭐ | Novel; motivated by Ang et al. (2006) and the variance risk premium literature (Bollerslev, Tauchen & Zhou 2009) | -1 | 0.0137 | 0.243 | 1.02 | -0.20 | -0.24 | ❌ | rejected |
| `value_x_creditregime` | Value x Credit Regime ⭐ | Novel; motivated by the distress-risk reading of value (Fama & French 1996; Campbell, Hilscher & Szilagyi 2008) | +1 | -0.0072 | -0.158 | -0.60 | -0.36 | -0.37 | ❌ | rejected |

### Discovery  (10)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `beta_asymmetry` | Downside minus Upside Beta ⭐ | Novel composite of Ang, Chen & Xing (2006) | +1 | 0.0098 | 0.256 | 1.09 | 0.52 | 0.49 | ✅ | rejected |
| `capex_to_depreciation` | Capex / Depreciation ⭐ | Novel; motivated by Titman, Wei & Xie (2004) | -1 | -0.0070 | -0.264 | -0.99 | 0.22 | 0.21 | ✅ | rejected |
| `cash_conversion` | Cash Conversion ⭐ | Novel composite; motivated by Sloan (1996) and Dechow (1994) | +1 | -0.0006 | -0.024 | -0.10 | -0.20 | -0.22 | ❌ | rejected |
| `corr_to_industry` | Correlation to Own Industry ⭐ | Novel; motivated by Pukthuanthong & Roll (2009) on integration measured by co-movement | +1 | 0.0057 | 0.153 | 0.69 | 0.26 | 0.25 | ✅ | rejected |
| `ind_return_dispersion` | Industry Return Dispersion ⭐ | Novel; related to Connor & Korajczyk return-dispersion work and Garcia & Urosevic (2013) | -1 | 0.0092 | 0.189 | 0.95 | -0.39 | -0.44 | ❌ | rejected |
| `ivol_rank_change` | Idio Vol Rank Change (6m) ⭐ | Novel; extends Ang et al. (2006) to rank dynamics | -1 | 0.0044 | 0.149 | 0.59 | -0.23 | -0.27 | ❌ | rejected |
| `net_debt_change` | Net Debt Change ⭐ | Novel; related to Bradshaw, Richardson & Sloan (2006) on external financing | -1 | 0.0027 | 0.135 | 0.53 | 0.25 | 0.22 | ❌ | rejected |
| `nominal_log_price` | Nominal Log Share Price ⭐ | Birru & Wang (2016), 'Nominal price illusion' — CONTROL | +0 | -0.0038 | -0.085 | -0.35 | -0.12 | -0.13 | — | rejected |
| `overnight_share_252` | Overnight Share of Return ⭐ | Berkman et al. (2012); Lou, Polk & Skouras (2019) | -1 | -0.0077 | -0.198 | -0.87 | 0.01 | -0.01 | ✅ | rejected |
| `value_rank_change` | Value Rank Change (12m) ⭐ | Novel; motivated by Asness, Moskowitz & Pedersen (2013) on value and momentum as complements | +1 | 0.0051 | 0.164 | 0.80 | 0.16 | 0.14 | ✅ | rejected |

### Event  (7)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `adverse_8k_12m` | Adverse 8-K Events (12m) | Palmrose, Richardson & Scholz (2004) [restatements]; Hennes, Leone & Miller (2014) [auditor changes]; Li, Shroff, Venkataraman & Zhang (2011) [impairments] | -1 | -0.0021 | -0.107 | -0.49 | -0.04 | -0.04 | ✅ | rejected |
| `days_to_expected_ea` | Days to Expected Announcement | Frazzini & Lamont (2007, JFE) | -1 | 0.0000 | 0.001 | 0.00 | -0.03 | -0.19 | ❌ | rejected |
| `ea_delay_vs_norm` | Earnings Reporting Delay vs Own Norm | Chambers & Penman (1984); DeHaan, Shevlin & Thornock (2015, JAE) | -1 | -0.0004 | -0.027 | -0.12 | 0.03 | 0.01 | ✅ | rejected |
| `ea_expected_month` | Expected Earnings Month | Frazzini & Lamont (2007, JFE), 'The earnings announcement premium' | +1 | -0.0005 | -0.024 | -0.11 | 0.11 | -0.02 | ❌ | rejected |
| `item_402_24m` | Restatement Flag (item 4.02, 24m) | Palmrose, Richardson & Scholz (2004) | -1 | -0.0182 | -0.521 | -2.17 | 0.01 | 0.01 | ✅ | kept |
| `item_502_12m` | Officer Departure 8-K Count (CONTROL) | None — registered as a CONTROL | +0 | 0.0022 | 0.137 | 0.58 | 0.14 | 0.10 | — | rejected |
| `item_801_12m` | Other-Events 8-K Count (CONTROL) | None — registered as a disclosure-volume CONTROL | +0 | -0.0065 | -0.334 | -1.51 | -0.12 | -0.14 | — | rejected |

### Positioning  (1)

| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `vxf_front_oi_share` | Front-Month Open Interest Share ⭐ | Hong & Yogo (2012, JFE), 'What does futures market interest tell us about the macroeconomy and asset prices?' | +0 | — | — | — | — | — | — | — |

## Definitions

Full specification of each feature: what it measures, why it should work, and how it is computed.

### Momentum

#### `industry_mom_12_1` — Industry Momentum (12-1)

- **Source:** Moskowitz & Grinblatt (1999)
- **Hypothesis:** Industries, not individual stocks, carry momentum; industry momentum subsumes much of individual stock momentum. This matters here because individual momentum did NOT replicate, so the industry version is the direct test of whether the effect simply sits at a different level of aggregation.
- **Formula:** `equal-weighted mean of peer-sector 12-1 momentum`
- **Inputs:** adj_close, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `intraday_mom_12_1` — Intraday Momentum (12-1)

- **Source:** Lou, Polk & Skouras (2019, JFE)
- **Hypothesis:** The intraday leg of past returns REVERSES, pulling against the overnight leg. Registered as the CONTROL for the overnight hypothesis: if both legs load with the same sign, the result is ordinary momentum re-expressed, not the LPS tug-of-war.
- **Formula:** `sum of log intraday (open-to-close) returns over [t-252, t-21]`
- **Inputs:** open, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1
- **Notes:** CONTROL for overnight_mom_12_1.

#### `mom_12_1` — Momentum 12-1

- **Source:** Jegadeesh & Titman (1993); Asness, Moskowitz & Pedersen (2013)
- **Hypothesis:** Winners over the past year, excluding the most recent month, continue to outperform; underreaction to information plus delayed overreaction.
- **Formula:** `P[t-21] / P[t-252] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `mom_6_1` — Momentum 6-1

- **Source:** Jegadeesh & Titman (1993)
- **Hypothesis:** Same effect measured over a six-month formation window.
- **Formula:** `P[t-21] / P[t-126] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `mom_consistency` — Momentum Consistency

- **Source:** Grinblatt & Moskowitz (2004), 'Predicting stock price movements from past returns: the role of consistency'
- **Hypothesis:** Momentum earned steadily (more positive months) is more persistent than the same return earned in one jump.
- **Formula:** `share of positive daily returns over t-252..t-21`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `mom_intermediate` — Intermediate Momentum (12-7)

- **Source:** Novy-Marx (2012), 'Is momentum really momentum?'
- **Hypothesis:** Momentum is driven by returns from 12 to 7 months ago, not the recent past; the intermediate window should dominate the recent window.
- **Formula:** `P[t-126] / P[t-252] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `mom_recent` — Recent Momentum (6-2)

- **Source:** Novy-Marx (2012)
- **Hypothesis:** The nearer-term leg of momentum, included so the intermediate-vs-recent decomposition can be tested directly.
- **Formula:** `P[t-42] / P[t-126] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `mom_vol_scaled` — Volatility-Scaled Momentum

- **Source:** Barroso & Santa-Clara (2015); Moreira & Muir (2017)
- **Hypothesis:** Scaling momentum by its own realized volatility removes the crash risk that makes raw momentum fragile, raising the risk-adjusted premium.
- **Formula:** `mom_12_1 / vol_126d`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `overnight_mom_12_1` — Overnight Momentum (12-1)

- **Source:** Lou, Polk & Skouras (2019, JFE), 'A tug of war'
- **Hypothesis:** Momentum is predominantly an overnight effect: the persistent component of past returns accrues between the close and the next open. Close-to-close momentum nets this against an offsetting intraday reversal, which is why it can appear absent -- as it does in this sample.
- **Formula:** `sum of log overnight returns over [t-252, t-21]`
- **Inputs:** open, close, adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `prox_52w_high` — 52-Week High Proximity

- **Source:** George & Hwang (2004)
- **Hypothesis:** Price near its 52-week high predicts continuation; traders anchor on the high and underreact to good news.
- **Formula:** `P[t] / max(P[t-252..t])`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `prox_52w_low` — 52-Week Low Proximity

- **Source:** George & Hwang (2004); Bhootra & Hur (2013)
- **Hypothesis:** Distance above the 52-week low, the mirror anchor.
- **Formula:** `P[t] / min(P[t-252..t]) - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `rel_to_industry_mom` — Momentum Relative to Industry

- **Source:** Moskowitz & Grinblatt (1999); Asness, Porter & Stevens (2000)
- **Hypothesis:** Stock momentum measured against industry peers rather than the whole market. If momentum is purely an industry effect, this should carry NO signal once industry momentum is available -- a direct decomposition test.
- **Formula:** `rank(mom_12_1) - sector mean of rank(mom_12_1)`
- **Inputs:** adj_close, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `tsmom_12m` — Time-Series Momentum (12m)

- **Source:** Moskowitz, Ooi & Pedersen (2012, JFE), 'Time series momentum'
- **Hypothesis:** An instrument's own past 12-month excess return predicts its next-month return. Documented across 58 futures contracts spanning equities, bonds, currencies and commodities -- a genuinely different effect from the CROSS-sectional momentum that failed in this project's equity universe.
- **Formula:** `trailing 252-day return`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `tsmom_3m` — Time-Series Momentum (3m)

- **Source:** Moskowitz, Ooi & Pedersen (2012)
- **Hypothesis:** Shorter-horizon version of the same effect; MOP find the signal is strongest between 1 and 12 months.
- **Formula:** `trailing 63-day return`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `tsmom_vol_scaled` — Volatility-Scaled TSMOM

- **Source:** Moskowitz, Ooi & Pedersen (2012); Barroso & Santa-Clara (2015)
- **Hypothesis:** Scaling the trend signal by the instrument's own realized volatility equalises risk across a universe spanning 8%-vol bond ETFs and 84%-vol crypto, and removes the crash exposure that makes raw trend fragile.
- **Formula:** `(252-day return) / (60-day annualised volatility)`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Reversal

#### `ca_long_run_reversal` — Long-Run Reversal (3y)

- **Source:** De Bondt & Thaler (1985); Asness, Moskowitz & Pedersen (2013)
- **Hypothesis:** Shorter-window version of the value anchor, included to test whether the horizon matters. A value effect that appears at 5 years but not 3 is a genuine long-run anchor; one that appears at both is generic mean reversion.
- **Formula:** `-(price / price 3 years ago - 1)`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `industry_mom_1m` — Industry Reversal (1m)

- **Source:** Hameed & Mian (2015), 'Industries and Stock Return Reversals'
- **Hypothesis:** Industry-level returns reverse at the monthly horizon as liquidity providers are compensated for absorbing industry-wide order flow.
- **Formula:** `equal-weighted mean of peer-sector 1-month return`
- **Inputs:** adj_close, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `overnight_rev_1m` — Overnight Reversal (1m)

- **Source:** Berkman, Koch, Tuttle & Zhang (2012, JFQA)
- **Hypothesis:** Attention-driven retail buying at the open pushes overnight returns above fundamentals; the move reverses intraday over subsequent sessions. Recent overnight strength should therefore predict lower returns.
- **Formula:** `sum of log overnight returns over the last 21 days`
- **Inputs:** open, close, adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `rev_1m` — Short-Term Reversal (1m)

- **Source:** Jegadeesh (1990); Lehmann (1990)
- **Hypothesis:** Last month's return reverses, from liquidity provision and overreaction to transient price pressure.
- **Formula:** `P[t] / P[t-21] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `rev_1w` — Short-Term Reversal (1w)

- **Source:** Da, Liu & Schaumburg (2014)
- **Hypothesis:** Reversal is strongest at the weekly horizon.
- **Formula:** `P[t] / P[t-5] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `rev_lt` — Long-Term Reversal (36-13)

- **Source:** De Bondt & Thaler (1985)
- **Hypothesis:** Multi-year losers outperform multi-year winners as overreaction unwinds.
- **Formula:** `P[t-252] / P[t-756] - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `tsmom_1m` — Time-Series Reversal (1m)

- **Source:** Moskowitz, Ooi & Pedersen (2012); Baltas & Kosowski (2013)
- **Hypothesis:** At the one-month horizon the effect REVERSES in most asset classes, which is why its sign is registered negative. It also serves as the control that distinguishes genuine trend from generic return persistence.
- **Formula:** `trailing 21-day return`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Value

#### `book_to_market` — Book-to-Market

- **Source:** Rosenberg, Reid & Lanstein (1985); Fama & French (1992)
- **Hypothesis:** High book-to-market (value) stocks earn higher returns, as compensation for distress risk or from extrapolation errors.
- **Formula:** `stockholders_equity / market_cap`
- **Inputs:** equity, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ca_value_5y` — Cross-Asset Value (5-year reversal)

- **Source:** Asness, Moskowitz & Pedersen (2013, JF), 'Value and momentum everywhere'
- **Hypothesis:** AMP define value consistently across equities, bonds, currencies and commodities as the price level relative to its own long-run past -- for non-equity assets there is no book value, so the 4.5-to-5.5-year-ago price is the anchor. Assets cheap against that anchor subsequently outperform. This is the half of AMP the store was missing: momentum was present in every class, value in none.
- **Formula:** `-(price / price 5 years ago - 1), i.e. negative long-run return`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ca_value_momentum_combo` — Value + Momentum Combination

- **Source:** Asness, Moskowitz & Pedersen (2013)
- **Hypothesis:** AMP's central result is that value and momentum are NEGATIVELY correlated everywhere, so a 50/50 combination has a materially higher Sharpe than either leg. Registered as its own feature so the diversification claim is tested directly rather than assumed.
- **Formula:** `0.5 * z(value_5y) + 0.5 * z(tsmom_12m), z-scored per date`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `cashflow_yield` — Cash Flow Yield

- **Source:** Lakonishok, Shleifer & Vishny (1994)
- **Hypothesis:** Operating cash flow to price beats earnings to price, being harder to manipulate through accruals.
- **Formula:** `cfo_ttm / market_cap`
- **Inputs:** cfo, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `dividend_yield` — Dividend Yield

- **Source:** Litzenberger & Ramaswamy (1979)
- **Hypothesis:** Dividend-paying stocks earn higher pre-tax returns.
- **Formula:** `dividends_paid_ttm / market_cap`
- **Inputs:** dividends, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `earnings_yield` — Earnings Yield

- **Source:** Basu (1977)
- **Hypothesis:** Low-P/E stocks outperform; the inverse is used so the sign is positive and zero-earnings firms do not blow up.
- **Formula:** `net_income_ttm / market_cap`
- **Inputs:** netinc, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ebit_to_ev` — EBIT / Enterprise Value

- **Source:** Gray & Vogel (2012), 'Analyzing Valuation Measures'
- **Hypothesis:** EBIT/EV is the best-performing single value metric because it is capital-structure neutral.
- **Formula:** `operating_income_ttm / (market_cap + total_debt - cash)`
- **Inputs:** opinc, debt_lt, debt_current, cash, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `fcf_yield` — Free Cash Flow Yield

- **Source:** Hou, Xue & Zhang (2015); practitioner standard
- **Hypothesis:** Cash generation net of maintenance investment is the cleanest value signal.
- **Formula:** `(cfo_ttm - capex_ttm) / market_cap`
- **Inputs:** cfo, capex, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ind_adj_book_to_market` — Industry-Adjusted Book-to-Market

- **Source:** Cohen & Polk (1998); Asness, Porter & Stevens (2000)
- **Hypothesis:** Within-industry value is stronger than across-industry value: comparing a bank's book-to-market with a software firm's mostly measures the industry, whereas comparing it with other banks measures mispricing.
- **Formula:** `rank(B/M) - sector mean of rank(B/M)`
- **Inputs:** equity, close, shares_outstanding, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ind_adj_fcf_yield` — Industry-Adjusted FCF Yield

- **Source:** Asness, Porter & Stevens (2000), applied to the strongest standalone feature in this project
- **Hypothesis:** FCF yield was the best single feature tested here (t = 3.54). If its power comes from sector tilts, industry-adjusting should weaken it; if from genuine stock selection, adjusting should preserve or improve it.
- **Formula:** `rank(fcf_yield) - sector mean of rank(fcf_yield)`
- **Inputs:** cfo, capex, close, shares_outstanding, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `rnd_to_mcap` — R&D to Market Cap

- **Source:** Chan, Lakonishok & Sougiannis (2001)
- **Hypothesis:** R&D intensity is undervalued because R&D is expensed rather than capitalized, so the book value understates assets.
- **Formula:** `rnd_ttm / market_cap`
- **Inputs:** rnd, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Missing for most financials and many non-tech firms by construction.

#### `sales_yield` — Sales Yield

- **Source:** Barbee, Mukherji & Raines (1996)
- **Hypothesis:** Price-to-sales predicts returns and is defined for loss-making firms where earnings yield is not.
- **Formula:** `revenue_ttm / market_cap`
- **Inputs:** revenue, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Quality

#### `altman_z` — Altman Z-Score

- **Source:** Altman (1968)
- **Hypothesis:** Low bankruptcy risk predicts higher returns; the distress premium is negative in the data (Campbell, Hilscher & Szilagyi 2008), so safer firms outperform.
- **Formula:** `1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MVE/TL + 1.0 S/TA`
- **Inputs:** assets_current, liabilities_current, assets, opinc, liabilities, revenue, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Retained earnings is not reliably tagged in XBRL across filers, so that term is dropped and the remaining weights are kept as published rather than refitted.

#### `asset_turnover` — Asset Turnover

- **Source:** Soliman (2008), DuPont decomposition
- **Hypothesis:** The asset-turnover component of ROA is more persistent, and more informative about the future, than the margin component.
- **Formula:** `revenue_ttm / assets`
- **Inputs:** revenue, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `cash_to_assets` — Cash Holdings

- **Source:** Palazzo (2012)
- **Hypothesis:** Cash-rich firms are riskier (their value is in growth options) and earn higher returns.
- **Formula:** `cash / assets`
- **Inputs:** cash, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `current_ratio` — Current Ratio

- **Source:** Piotroski (2000), F-score liquidity component
- **Hypothesis:** Short-term solvency reduces distress risk.
- **Formula:** `current_assets / current_liabilities`
- **Inputs:** assets_current, liabilities_current
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `earnings_vol` — Earnings Volatility

- **Source:** Dichev & Tang (2009)
- **Hypothesis:** Volatile earnings are less predictable and signal lower quality, predicting lower returns.
- **Formula:** `std of 8 quarterly EPS / mean |EPS|`
- **Inputs:** eps_diluted
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `leverage` — Book Leverage

- **Source:** Bhandari (1988)
- **Hypothesis:** Leverage raises equity risk and hence expected return, though it also proxies for distress.
- **Formula:** `(long_term_debt + current_debt) / assets`
- **Inputs:** debt_lt, debt_current, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `piotroski_f` — Piotroski F-Score

- **Source:** Piotroski (2000)
- **Hypothesis:** A nine-point checklist of profitability, leverage and efficiency signals separates improving firms from deteriorating ones, especially among value stocks.
- **Formula:** `sum of 9 binary accounting signals`
- **Inputs:** netinc, cfo, assets, debt_lt, assets_current, liabilities_current, shares_outstanding, revenue, cogs
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Components requiring data we lack are omitted and the score is rescaled by the number actually computed, so partial coverage does not masquerade as a low score.

#### `sbc_to_revenue` — Stock Comp Intensity ⭐ *novel*

- **Source:** Novel; motivated by the earnings-quality literature
- **Hypothesis:** Heavy stock-based compensation dilutes shareholders and flatters GAAP cash flow, so high SBC intensity should predict lower returns.
- **Formula:** `sbc_ttm / revenue_ttm`
- **Inputs:** sbc, revenue
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Profitability

#### `cfroa` — Cash Flow Return on Assets

- **Source:** Sloan (1996); Piotroski (2000)
- **Hypothesis:** Cash-based profitability is more persistent than accrual-based profitability.
- **Formula:** `cfo_ttm / assets`
- **Inputs:** cfo, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `gross_margin` — Gross Margin

- **Source:** Novy-Marx (2013)
- **Hypothesis:** Pricing power shows up as a high and stable gross margin.
- **Formula:** `(revenue - cogs) / revenue`
- **Inputs:** revenue, cogs
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `gross_profitability` — Gross Profitability

- **Source:** Novy-Marx (2013), 'The Other Side of Value'
- **Hypothesis:** Gross profit to assets is the cleanest accounting measure of economic profitability and predicts returns as strongly as book-to-market.
- **Formula:** `(revenue_ttm - cogs_ttm) / assets`
- **Inputs:** revenue, cogs, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ind_adj_profitability` — Industry-Adjusted Profitability

- **Source:** Novy-Marx (2013); Asness, Frazzini & Pedersen (2019) QMJ
- **Hypothesis:** Profitability levels differ structurally across industries, so within-industry profitability should be the cleaner quality signal.
- **Formula:** `rank(operating_profitability) - sector mean`
- **Inputs:** revenue, cogs, sgna, interest_exp, equity, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `operating_margin` — Operating Margin

- **Source:** Soliman (2008), DuPont analysis
- **Hypothesis:** Operating efficiency predicts future profitability and therefore returns.
- **Formula:** `operating_income_ttm / revenue_ttm`
- **Inputs:** opinc, revenue
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `operating_profitability` — Operating Profitability

- **Source:** Fama & French (2015), five-factor model (RMW)
- **Hypothesis:** Robust-minus-weak profitability is a priced factor.
- **Formula:** `(revenue - cogs - sgna - interest_expense) / book_equity`
- **Inputs:** revenue, cogs, sgna, interest_exp, equity
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `roa` — Return on Assets

- **Source:** Balakrishnan, Bartov & Faurel (2010)
- **Hypothesis:** Asset profitability predicts returns and is comparable across capital structures.
- **Formula:** `net_income_ttm / assets`
- **Inputs:** netinc, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `roe` — Return on Equity

- **Source:** Haugen & Baker (1996); Hou, Xue & Zhang (2015) q-factor ROE
- **Hypothesis:** Profitable firms earn higher subsequent returns.
- **Formula:** `net_income_ttm / stockholders_equity`
- **Inputs:** netinc, equity
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Investment

#### `asset_growth` — Asset Growth

- **Source:** Cooper, Gulen & Schill (2008)
- **Hypothesis:** Firms that expand their asset base aggressively subsequently underperform -- the strongest single investment anomaly.
- **Formula:** `assets / assets_4q_ago - 1`
- **Inputs:** assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `capex_intensity` — Capex Intensity

- **Source:** Titman, Wei & Xie (2004)
- **Hypothesis:** Capital-expenditure-heavy firms underperform, consistent with empire building.
- **Formula:** `capex_ttm / assets`
- **Inputs:** capex, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `noa_growth` — Net Operating Asset Growth

- **Source:** Hirshleifer, Hou, Teoh & Zhang (2004)
- **Hypothesis:** Cumulative accounting profitability outstripping cash profitability signals unsustainable growth.
- **Formula:** `change in (assets - cash - total_debt) scaled by lagged assets`
- **Inputs:** assets, cash, debt_lt, debt_current
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Size

#### `size_log_mcap` — Size (log market cap)

- **Source:** Banz (1981); Fama & French (1992)
- **Hypothesis:** Small firms earn higher returns. Within the S&P 500 the effect should be weak, since the whole universe is large-cap.
- **Formula:** `log(market_cap)`
- **Inputs:** shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Volatility

#### `beta_252` — CAPM Beta (12m)

- **Source:** Frazzini & Pedersen (2014), 'Betting Against Beta'
- **Hypothesis:** High-beta stocks are bid up by leverage-constrained investors and earn lower risk-adjusted returns.
- **Formula:** `cov(r_i, r_m) / var(r_m) over 252 days`
- **Inputs:** adj_close, mkt_rf, rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `beta_downside` — Downside Beta

- **Source:** Ang, Chen & Xing (2006)
- **Hypothesis:** Beta measured only on down-market days is the risk investors actually care about and carries a premium.
- **Formula:** `cov(r_i, r_m | r_m < 0) / var(r_m | r_m < 0) over 252 days`
- **Inputs:** adj_close, mkt_rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ca_drawdown` — Drawdown from 12m High

- **Source:** George & Hwang (2004) 52-week high; Daniel & Moskowitz (2016) momentum crashes
- **Hypothesis:** Distance below the trailing high is a trend-state measure: instruments near their highs continue, and deep drawdowns mark the regimes where trend strategies crash.
- **Formula:** `price / 252-day maximum price - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ca_equity_beta` — Beta to Equity Market

- **Source:** Frazzini & Pedersen (2014), 'Betting Against Beta' -- tested across equities, bonds, credit and futures
- **Hypothesis:** Betting-against-beta extends beyond equities: within each asset class, high-beta instruments earn lower risk-adjusted returns because leverage-constrained investors bid them up.
- **Formula:** `252-day covariance with SPY / variance of SPY`
- **Inputs:** adj_close, spy
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ca_realized_vol` — Realized Volatility (60d)

- **Source:** Ang, Hodrick, Xing & Zhang (2006); Barroso & Santa-Clara (2015)
- **Hypothesis:** High own-volatility predicts lower risk-adjusted returns. The low-volatility effect is documented in equities, bonds and currencies (Frazzini & Pedersen 2014 extend betting-against-beta across asset classes).
- **Formula:** `60-day annualised standard deviation of daily returns`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ca_skew_252` — Realized Skewness (12m)

- **Source:** Fernandez-Perez, Frijns, Fuertes & Miffre (2018, JBF), 'The skewness of commodity futures returns'
- **Hypothesis:** Negatively skewed instruments earn higher returns as compensation for crash risk; documented specifically in commodity futures and extended to currencies.
- **Formula:** `skewness of daily returns over 252 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ca_vol_trend` — Volatility Trend (1m vs 12m)

- **Source:** Moreira & Muir (2017), 'Volatility-managed portfolios'
- **Hypothesis:** Volatility rising against its own long-run level marks deteriorating conditions; Moreira & Muir show scaling exposure down when volatility rises improves Sharpe across asset classes.
- **Formula:** `21-day volatility / 252-day volatility`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `coskewness` — Coskewness

- **Source:** Harvey & Siddique (2000)
- **Hypothesis:** Stocks that co-move with market volatility (negative coskewness) require higher returns.
- **Formula:** `E[e_i e_m^2] / (sd(e_i) var(e_m)) over 252 days`
- **Inputs:** adj_close, mkt_rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `downside_vol_252` — Downside Semi-Deviation (12m)

- **Source:** Ang, Chen & Xing (2006), 'Downside Risk'
- **Hypothesis:** Investors demand compensation for downside risk specifically, not total variance.
- **Formula:** `std of negative daily returns over 252 days, annualized`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `fx_vol_carry_proxy` — FX Volatility Risk Proxy

- **Source:** Menkhoff, Sarno, Schmeling & Schrimpf (2012, JF), 'Carry trades and global foreign exchange volatility'
- **Hypothesis:** Menkhoff et al. show global FX volatility is the risk factor that explains carry-trade returns: high-yield currencies crash precisely when FX volatility spikes. Without foreign short rates the interest differential itself is unavailable here, so the volatility STATE is used directly -- high global FX vol should predict low subsequent returns to risk-seeking currencies.
- **Formula:** `cross-sectional mean of 60-day FX volatility, applied to all pairs`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1
- **Notes:** A STATE variable, identical across pairs, so it times the class rather than selecting within it. The true carry signal needs foreign short rates, which no free source here provides.

#### `ind_adj_ivol` — Industry-Adjusted Idiosyncratic Vol

- **Source:** Ang et al. (2006), industry-adjusted
- **Hypothesis:** Volatility levels are structurally different across industries (utilities vs biotech), so the IVOL anomaly should be measured within industry.
- **Formula:** `rank(ivol_252) - sector mean of rank(ivol_252)`
- **Inputs:** adj_close, mkt_rf, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ivol_capm_21` — Idiosyncratic Volatility (1m, CAPM)

- **Source:** Ang, Hodrick, Xing & Zhang (2006)
- **Hypothesis:** High idiosyncratic volatility predicts LOW future returns -- the 'idiosyncratic volatility puzzle'.
- **Formula:** `sqrt(var(r_i) - beta^2 var(r_m)) over 21 days, annualized`
- **Inputs:** adj_close, mkt_rf, rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ivol_capm_252` — Idiosyncratic Volatility (12m, CAPM)

- **Source:** Ang, Hodrick, Xing & Zhang (2006)
- **Hypothesis:** Longer-window version of the same effect, less noisy.
- **Formula:** `sqrt(var(r_i) - beta^2 var(r_m)) over 252 days, annualized`
- **Inputs:** adj_close, mkt_rf, rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `kurt_252` — Realized Kurtosis (12m)

- **Source:** Amaya, Christoffersen, Jacobs & Vasquez (2015)
- **Hypothesis:** Tail-heavy return distributions carry a risk premium; sign is ambiguous in the literature, so left agnostic.
- **Formula:** `kurtosis(r) over 252 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0

#### `max_ret_1m` — MAX (highest daily return, 1m)

- **Source:** Bali, Cakici & Whitelaw (2011), 'Maxing Out'
- **Hypothesis:** Investors overpay for lottery-like stocks, so the largest recent daily gain predicts low future returns.
- **Formula:** `max(r) over 21 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `min_ret_1m` — MIN (lowest daily return, 1m)

- **Source:** Bali, Cakici & Whitelaw (2011)
- **Hypothesis:** The downside counterpart of MAX; included to separate lottery demand from plain volatility.
- **Formula:** `min(r) over 21 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `opt_skew_index` — CBOE SKEW Index

- **Source:** CBOE SKEW; Bali & Murray (2013) on risk-neutral skewness
- **Hypothesis:** SKEW prices the cost of out-of-the-money puts, i.e. how much the market is paying for crash protection. Elevated SKEW signals expensive tail insurance and crowded hedging, which precedes poor short-volatility returns.
- **Formula:** `CBOE SKEW index level`
- **Inputs:** skew
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `opt_vvix_ratio` — VVIX / VIX (vol-of-vol)

- **Source:** Park (2015, JFE) on VVIX; Baltussen, van Bekkum & van der Grient (2018) on uncertainty about risk
- **Hypothesis:** VVIX measures uncertainty about volatility itself. A high VVIX relative to VIX signals that the volatility surface is unstable, which precedes poor returns to short-volatility positions.
- **Formula:** `VVIX / VIX`
- **Inputs:** vvix, vix
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `semivar_ratio` — Semivariance Ratio

- **Source:** Barndorff-Nielsen, Kinnebrock & Shephard (2010)
- **Hypothesis:** The split of variance into upside and downside components carries information beyond total variance; a downside-heavy mix signals deteriorating prospects.
- **Formula:** `downside semivariance / total variance over 252 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `skew_252` — Realized Skewness (12m)

- **Source:** Boyer, Mitton & Vorkink (2010)
- **Hypothesis:** Expected idiosyncratic skewness is priced: positively skewed stocks are overpriced and underperform.
- **Formula:** `skew(r) over 252 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `var_ratio_lo_mac` — Variance Ratio (Lo-MacKinlay)

- **Source:** Lo & MacKinlay (1988)
- **Hypothesis:** Deviation of the 5-day-to-1-day variance ratio from 1 measures mean reversion (<1) or trending (>1) in prices.
- **Formula:** `var(5d returns) / (5 * var(1d returns)) over 252 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0

#### `vol_21` — Total Volatility (1m)

- **Source:** Ang et al. (2006); Blitz & van Vliet (2007)
- **Hypothesis:** The low-volatility anomaly: realized volatility is negatively related to subsequent risk-adjusted return.
- **Formula:** `std(r) over 21 days, annualized`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `vol_252` — Total Volatility (12m)

- **Source:** Blitz & van Vliet (2007)
- **Hypothesis:** Low-volatility anomaly at an annual measurement window.
- **Formula:** `std(r) over 252 days, annualized`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `vol_of_vol` — Volatility of Volatility

- **Source:** Baltussen, van Bekkum & van der Grient (2018), 'Unknown Unknowns: Uncertainty About Risk'
- **Hypothesis:** Uncertainty about a stock's own risk level is priced negatively, beyond the level of risk itself.
- **Formula:** `std over 252d of the 21d rolling volatility`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `vol_trend` — Volatility Trend (1m vs 12m) ⭐ *novel*

- **Source:** Novel composite of Ang et al. (2006) and Moreira & Muir (2017)
- **Hypothesis:** Volatility rising relative to its own long-run level marks deteriorating conditions for that name specifically.
- **Formula:** `vol_21 / vol_252`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Liquidity

#### `amihud_illiq` — Amihud Illiquidity

- **Source:** Amihud (2002)
- **Hypothesis:** Illiquid stocks earn an illiquidity premium; daily price impact per dollar traded proxies for it.
- **Formula:** `mean(|r| / dollar_volume) over 252 days, scaled 1e6`
- **Inputs:** adj_close, dollar_volume
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `dollar_vol_21` — Dollar Volume (1m)

- **Source:** Brennan, Chordia & Subrahmanyam (1998)
- **Hypothesis:** Dollar volume proxies for both size and liquidity; larger, more liquid names earn lower returns.
- **Formula:** `median dollar volume over 21 days (log)`
- **Inputs:** dollar_volume
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `hl_spread_cs` — High-Low Spread Estimator

- **Source:** Corwin & Schultz (2012)
- **Hypothesis:** The bid-ask spread can be recovered from daily high-low ranges; wider spreads demand higher returns.
- **Formula:** `Corwin-Schultz two-day high-low spread estimator, 252d mean`
- **Inputs:** high, low
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Negative estimates are set to zero, per the paper's recommendation.

#### `illiq_trend` — Illiquidity Trend ⭐ *novel*

- **Source:** Novel; extends Amihud (2002) to its own time trend
- **Hypothesis:** Deteriorating liquidity for a specific name, relative to its own history, signals distress before it appears in prices.
- **Formula:** `Amihud 21d / Amihud 252d`
- **Inputs:** adj_close, dollar_volume
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `turnover_21` — Share Turnover (1m)

- **Source:** Datar, Naik & Radcliffe (1998)
- **Hypothesis:** High turnover indicates liquidity and disagreement, and predicts lower subsequent returns.
- **Formula:** `mean(volume) over 21d / shares outstanding`
- **Inputs:** volume, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `zero_ret_days` — Zero-Return Day Frequency

- **Source:** Lesmond, Ogden & Trzcinka (1999)
- **Hypothesis:** Days with no price change indicate high transaction costs; a cost proxy that should carry a premium.
- **Formula:** `share of days with |r| < 1e-6 over 252 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Volume

#### `volume_trend` — Abnormal Volume (1m vs 12m)

- **Source:** Gervais, Kaniel & Mingelgrin (2001), 'The High-Volume Return Premium'
- **Hypothesis:** Stocks experiencing unusually high volume subsequently outperform, through increased visibility.
- **Formula:** `mean volume 21d / mean volume 252d`
- **Inputs:** volume
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `volume_vol` — Volume Volatility

- **Source:** Chordia, Subrahmanyam & Anshuman (2001)
- **Hypothesis:** Variability of trading activity is negatively related to expected returns.
- **Formula:** `std(volume)/mean(volume) over 252 days`
- **Inputs:** volume
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Accruals

#### `accruals` — Accruals (cash-flow method)

- **Source:** Sloan (1996)
- **Hypothesis:** Earnings driven by accruals rather than cash flow are less persistent; investors fixate on earnings and are subsequently disappointed.
- **Formula:** `(net_income_ttm - cfo_ttm) / assets`
- **Inputs:** netinc, cfo, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Issuance

#### `buyback_yield` — Buyback Yield

- **Source:** Ikenberry, Lakonishok & Vermaelen (1995)
- **Hypothesis:** Repurchasing firms outperform for years after the announcement.
- **Formula:** `repurchases_ttm / market_cap`
- **Inputs:** buyback, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `net_share_issuance` — Net Share Issuance

- **Source:** Pontiff & Woodgate (2008); Daniel & Titman (2006)
- **Hypothesis:** Firms issuing shares underperform and firms repurchasing outperform; management times the market.
- **Formula:** `log(shares_outstanding / shares_outstanding_4q_ago)`
- **Inputs:** shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `shareholder_yield` — Total Shareholder Yield

- **Source:** Boudoukh, Michaely, Richardson & Roberts (2007)
- **Hypothesis:** Dividends plus buybacks together measure total payout better than dividends alone.
- **Formula:** `(dividends_ttm + buyback_ttm) / market_cap`
- **Inputs:** dividends, buyback, shares_outstanding, close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Short Interest

#### `days_to_cover` — Days to Cover ⭐ *novel*

- **Source:** Boehmer, Jones & Zhang (2008); Hong, Li, Ni, Scheinkman & Yan (2016)
- **Hypothesis:** Short position relative to daily trading volume measures crowding in the short trade. Unlike the raw ratio this is scaled by liquidity, so it reflects how hard the position would be to exit.
- **Formula:** `short position / average daily volume (FINRA-reported)`
- **Inputs:** short_interest
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `short_interest_change` — Short Interest Change ⭐ *novel*

- **Source:** Diether, Lee & Werner (2009); Boehmer, Jones & Zhang (2008)
- **Hypothesis:** The CHANGE in short interest is more informative than the level: the level is dominated by persistent structural shorting (convertible arbitrage, index hedging), whereas the change reflects new information arriving.
- **Formula:** `(current short position / previous) - 1, clipped`
- **Inputs:** short_interest
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `short_interest_ratio` — Short Interest / Shares Outstanding ⭐ *novel*

- **Source:** Asquith, Pathak & Ritter (2005); Boehmer, Jones & Zhang (2008)
- **Hypothesis:** Heavily-shorted stocks underperform: short sellers are informed, and high short interest also signals binding arbitrage constraints on overpricing.
- **Formula:** `shares sold short / shares outstanding`
- **Inputs:** short_interest, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1
- **Notes:** Short shares are as-traded; shares_clean is on today's split basis, so the short count is converted before dividing.

#### `short_interest_trend` — Short Interest 6-Report Trend ⭐ *novel*

- **Source:** Novel; extends Diether, Lee & Werner (2009) to a longer window
- **Hypothesis:** A sustained build in short interest over several reports is a stronger signal than one report's change, which is noisy. Measured against the stock's own trailing average so it is not a level proxy.
- **Formula:** `current short ratio / mean of trailing 6 reports - 1`
- **Inputs:** short_interest, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Insider

#### `insider_buy_sell_ratio_12m` — Insider Buy/Sell Ratio (12m) ⭐ *novel*

- **Source:** Seyhun (1998), 'Investment Intelligence from Insider Trading'
- **Hypothesis:** The balance of buying to selling activity, measured by transaction COUNT rather than value, so a single large sale does not dominate. Scale-free and comparable across firms.
- **Formula:** `(n_buys - n_sells) / (n_buys + n_sells) over trailing 365d`
- **Inputs:** insider_transactions
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `insider_buy_value_6m` — Insider PURCHASES only (6m, % of mkt cap) ⭐ *novel*

- **Source:** Lakonishok & Lee (2001)
- **Hypothesis:** Purchases are the informative side: insiders buy only to profit, whereas they sell for liquidity and diversification. Purchase-only should beat the net measure.
- **Formula:** `sum(purchase value over trailing 182d) / market_cap`
- **Inputs:** insider_transactions, close, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `insider_buyer_count_6m` — Distinct Insider Buyers (6m) ⭐ *novel*

- **Source:** Seyhun (1986)
- **Hypothesis:** Consensus among insiders is more informative than a single large trade: several independent buyers means several people reached the same conclusion.
- **Formula:** `count of distinct reporting owners buying in trailing 182d`
- **Inputs:** insider_transactions
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `insider_net_buy_shares_12m` — Insider Net Buying (12m, % shares out) ⭐ *novel*

- **Source:** Jeng, Metrick & Zeckhauser (2003)
- **Hypothesis:** Share-count version over a longer window: insider information decays slowly, and the share measure is immune to the price errors that affect value measures.
- **Formula:** `sum(signed shares over 365d) / shares_outstanding`
- **Inputs:** insider_transactions, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `insider_net_buy_value_6m` — Insider Net Buying (6m, % of mkt cap) ⭐ *novel*

- **Source:** Lakonishok & Lee (2001); Jeng, Metrick & Zeckhauser (2003)
- **Hypothesis:** Net insider purchases signal that people with private information believe the stock is cheap; scaled by market cap so the signal is comparable across firm sizes.
- **Formula:** `sum(signed trade value over trailing 182d) / market_cap`
- **Inputs:** insider_transactions, close, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Trade value is recomputed as shares x market close, never the filer-reported price (which contains gross errors).

#### `insider_officer_net_buy_6m` — Officer/Director Net Buying (6m) ⭐ *novel*

- **Source:** Lakonishok & Lee (2001); Fidrmuc, Goergen & Renneboog (2006)
- **Hypothesis:** Officers and directors are better informed than 10% beneficial owners, whose trades are often portfolio rebalancing. Restricting to them should sharpen the signal.
- **Formula:** `signed value from officer/director filings (182d) / market_cap`
- **Inputs:** insider_transactions, close, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `insider_sell_value_6m` — Insider SALES only (6m, % of mkt cap) ⭐ *novel*

- **Source:** Lakonishok & Lee (2001)
- **Hypothesis:** Sales are expected to carry LITTLE information, since they are dominated by liquidity and diversification motives. Included as the control that makes the purchase result interpretable; a strong result here would suggest the purchase signal is really a trading-activity proxy.
- **Formula:** `-sum(sale value over trailing 182d) / market_cap`
- **Inputs:** insider_transactions, close, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0

### Earnings

#### `ea_car3` — Earnings Announcement Return (CAR[-1,+1])

- **Source:** Chan, Jegadeesh & Lakonishok (1996); Brandt, Kishore, Santa-Clara & Venkatachalam (2008)
- **Hypothesis:** The market-adjusted return around the earnings announcement itself predicts continued drift. EAR-based PEAD is documented to be at least as strong and more persistent than SUE-based PEAD, and unlike `sue` this uses a true announcement date rather than a seasonal random walk.
- **Formula:** `sum of market-adjusted returns over [-1, +1] trading days around the most recent item-2.02 filing`
- **Inputs:** sec_filings_meta, adj_close, mkt_rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `earnings_growth_yoy` — Earnings Growth (YoY, TTM)

- **Source:** Hou, Xue & Zhang (2015)
- **Hypothesis:** Improving profitability predicts returns beyond the level of profitability.
- **Formula:** `netinc_ttm / netinc_ttm_4q_ago - 1, sign-safe`
- **Inputs:** netinc
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `margin_change` — Gross Margin Change (YoY)

- **Source:** Piotroski (2000), F-score component
- **Hypothesis:** Improving margins signal strengthening competitive position.
- **Formula:** `gross_margin_now - gross_margin_4q_ago`
- **Inputs:** revenue, cogs
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `revenue_growth_yoy` — Revenue Growth (YoY, TTM)

- **Source:** Lakonishok, Shleifer & Vishny (1994)
- **Hypothesis:** Sales growth is extrapolated too far by investors, so high past growth predicts LOW returns.
- **Formula:** `revenue_ttm / revenue_ttm_4q_ago - 1`
- **Inputs:** revenue
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `sue` — Standardized Unexpected Earnings

- **Source:** Foster, Olsen & Shevlin (1984); Bernard & Thomas (1989)
- **Hypothesis:** Post-earnings-announcement drift: positive earnings surprises are followed by continued outperformance because investors underreact to the autocorrelation in earnings.
- **Formula:** `(EPS_q - EPS_{q-4}) / std(EPS_q - EPS_{q-4} over 8 quarters)`
- **Inputs:** eps_diluted
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Seasonal random walk benchmark. No analyst estimates are available free, so this is the expectation model used -- it is the original one from the PEAD literature.

### Sentiment

#### `attention_spike` — Attention Spike (Wikipedia) ⭐ *novel*

- **Source:** Da, Engelberg & Gao (2011), 'In Search of Attention'
- **Hypothesis:** A surge in retail attention draws in uninformed buying that pushes prices temporarily above fundamentals; the move reverses, so attention spikes predict LOW subsequent returns at the monthly horizon.
- **Formula:** `log(views_{t-1} / median views over prior 12 months)`
- **Inputs:** wiki_pageviews
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `attention_trend` — Attention Trend (3m vs 12m) ⭐ *novel*

- **Source:** Novel; extends Da, Engelberg & Gao (2011) to a slower window
- **Hypothesis:** A sustained rise in attention, as opposed to a one-month spike, reflects a genuine shift in investor interest rather than a single news event, and should behave differently from the spike measure.
- **Formula:** `log(mean views over 3m / mean views over 12m)`
- **Inputs:** wiki_pageviews
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `attention_vol` — Attention Volatility ⭐ *novel*

- **Source:** Novel; motivated by Andrei & Hasler (2015) on attention and return volatility
- **Hypothesis:** Unstable attention indicates a contested narrative and should accompany higher uncertainty and lower risk-adjusted returns.
- **Formula:** `std of log monthly view changes over 12 months`
- **Inputs:** wiki_pageviews
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Seasonality

#### `seasonality_same_month` — Same-Calendar-Month Seasonality

- **Source:** Heston & Sadka (2008)
- **Hypothesis:** A stock's historical return in the same calendar month predicts its return this year in that month -- a persistent cross-sectional seasonal effect.
- **Formula:** `mean return in the same calendar month over the prior 5 years`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Computed on the monthly rebalance grid, excluding the current month.

### Term Structure

#### `ca_curve_slope` — Yield Curve Slope

- **Source:** Fama & Bliss (1987); Campbell & Shiller (1991); Koijen, Moskowitz, Pedersen & Vrugt (2018) 'Carry'
- **Hypothesis:** A steep curve is the bond market's carry: it predicts positive excess returns to duration. Applied at the asset class level, so every bond instrument shares the signal and it acts as a timing rather than a selection feature.
- **Formula:** `10-year yield minus 3-month yield`
- **Inputs:** ust_10y, ust_13w
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ca_roll_drag` — ETF vs Futures Roll Drag ⭐ *novel*

- **Source:** Gorton & Rouwenhorst (2006); Erb & Harvey (2006), 'The strategic and tactical value of commodity futures'
- **Hypothesis:** A commodity ETF that tracks front-month futures diverges from spot by exactly the accumulated roll yield, so the ETF-versus-futures gap MEASURES contango. Persistent contango predicts poor long returns. This recovers curve information from front-month continuous data, which on its own has no curve.
- **Formula:** `252-day return of the commodity ETF minus that of the matched futures contract`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1
- **Notes:** Pairs are GLD/GC=F, SLV/SI=F, USO/CL=F. Instruments without a pair receive NaN rather than a fabricated value.

#### `ca_vix_term_structure` — VIX Term Structure (roll yield)

- **Source:** Johnson (2017, JFE), 'Risk premia and the VIX term structure'; Eraker & Wu (2017) on the negative VIX-futures risk premium
- **Hypothesis:** When the VIX curve is in contango, long-volatility products bleed through roll yield; in backwardation they gain. This is THE documented driver of VXX's structural decay and the single most informative state variable for volatility products.
- **Formula:** `VIX9D / VIX3M - 1`
- **Inputs:** vix9d, vix3m
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `opt_iv_rv_spread` — Implied minus Realized Volatility

- **Source:** Goyal & Saretto (2009, JFE), 'Cross-section of option returns and stock volatility'
- **Hypothesis:** Goyal & Saretto show the gap between implied and recent realized volatility is the strongest single predictor of option returns: when implied sits far above realized, options are expensive and selling them pays.
- **Formula:** `VIX/100 minus 21-day realized volatility of SPY`
- **Inputs:** vix, spy
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `opt_variance_risk_premium` — Variance Risk Premium

- **Source:** Bollerslev, Tauchen & Zhou (2009, RFS); Carr & Wu (2009)
- **Hypothesis:** Implied variance exceeds subsequent realized variance on average -- measured at 3.6 volatility points on this data over 2000-2026 -- and the SIZE of that gap predicts returns to selling volatility. A wide premium favours short-volatility exposure.
- **Formula:** `VIX^2/10000 minus trailing 21-day realized variance`
- **Inputs:** vix, spy
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `vxf_basis_change_21d` — Basis Momentum (21d)

- **Source:** Boons & Prado (2019, JF), 'Basis momentum'
- **Hypothesis:** Basis momentum predicts futures returns beyond the level of the basis itself. A curve steepening into contango signals deteriorating conditions for long volatility.
- **Formula:** `(M1/M2 - 1) - (M1/M2 - 1) lagged 21d`
- **Inputs:** vix_futures
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `vxf_basis_m1_spot` — Front Futures Basis vs Spot VIX

- **Source:** Johnson (2017, JFE); Eraker & Wu (2017), 'Explaining the negative returns to volatility claims'
- **Hypothesis:** The front VIX future trading above spot IS the roll cost a long-volatility ETP pays. Wider contango predicts worse long-vol returns. Unlike the VIX9D/VIX3M index ratio this is the basis the products actually roll.
- **Formula:** `M1_settle / VIX_spot - 1`
- **Inputs:** vix_futures, vix
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `vxf_curve_convexity` — VIX Curve Convexity M1-2*M2+M3

- **Source:** Nelson & Siegel (1987) curvature factor, applied to VIX futures
- **Hypothesis:** Curvature is a distinct shape factor from level and slope. No published direction exists for VIX-futures curvature against volatility-product returns, so this is registered as a CONTROL: it is here to absorb curve shape that slope alone misses, not to make a directional claim.
- **Formula:** `(M1 - 2*M2 + M3) / M2`
- **Inputs:** vix_futures
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0

#### `vxf_roll_yield` — Maturity-Scaled Roll Yield ⭐ *novel*

- **Source:** Erb & Harvey (2006); Gorton & Rouwenhorst (2006)
- **Hypothesis:** The raw M1/M2 slope conflates curve steepness with how far apart the two contracts are -- the gap ranges from a few days to a full month as M1 approaches expiry. Dividing by the day difference gives a per-day roll rate that is comparable through the cycle.
- **Formula:** `(M1/M2 - 1) / (dte2 - dte1) * 30`
- **Inputs:** vix_futures
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Normalisation is the novel part; the underlying effect is published.

#### `vxf_slope_m1_m2` — VIX Futures Curve Slope M1/M2

- **Source:** Johnson (2017, JFE), 'Risk premia and the VIX term structure'
- **Hypothesis:** Backwardation (M1 > M2) marks stress and positive expected long-volatility returns; contango marks calm and roll bleed.
- **Formula:** `M1_settle / M2_settle - 1`
- **Inputs:** vix_futures
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Macro

#### `ca_dollar_beta` — Beta to the US Dollar

- **Source:** Lustig, Roussanov & Verdelhan (2011), 'Common risk factors in currency markets'; Bakshi & Panayotov (2013) on commodities
- **Hypothesis:** Dollar exposure is a priced common factor across commodities, currencies and emerging-market assets. Instruments that fall when the dollar rises bear that risk and should be compensated.
- **Formula:** `252-day beta to the dollar index return`
- **Inputs:** adj_close, uup
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Technical

#### `bollinger_pos` — Bollinger Band Position

- **Source:** Bollinger (2001); mean-reversion literature
- **Hypothesis:** Position within the volatility band identifies stretched prices that revert.
- **Formula:** `(P - SMA20) / (2 * std20)`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `dist_sma_200` — Distance from 200-day SMA

- **Source:** Brock, Lakonishok & LeBaron (1992)
- **Hypothesis:** Trading above the long moving average marks an uptrend that persists.
- **Formula:** `P[t] / SMA200 - 1`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `macd_norm` — MACD (normalized)

- **Source:** Appel (1979); evaluated in Neely et al. (2014)
- **Hypothesis:** Convergence/divergence of fast and slow averages captures trend acceleration.
- **Formula:** `(EMA12 - EMA26) / P`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `rsi_14` — RSI (14)

- **Source:** Wilder (1978); tested in Lo, Mamaysky & Wang (2000)
- **Hypothesis:** Overbought conditions mean-revert at the monthly horizon.
- **Formula:** `100 - 100/(1 + avg_gain/avg_loss) over 14 days`
- **Inputs:** adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

### Text

#### `filing_8k_intensity` — 8-K Filing Intensity ⭐ *novel*

- **Source:** Novel; related to Niessner (2015) on disclosure timing
- **Hypothesis:** Material-event filings cluster when a firm is in flux. Direction is genuinely ambiguous -- events can be good or bad -- so the sign is left agnostic and the feature is offered to the model as an uncertainty measure.
- **Formula:** `count of 8-K filings over the trailing 365 days`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0

#### `filing_delay` — Filing Delay ⭐ *novel*

- **Source:** Alford, Jones & Zmijewski (1994); Bartov & Konchitchki (2017)
- **Hypothesis:** Companies file late when results are bad or accounting is contested; filing delay predicts negative returns.
- **Formula:** `days from period end to filing date, latest 10-K/10-Q`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `filing_delay_change` — Filing Delay Change (YoY) ⭐ *novel*

- **Source:** Novel; extends the filing-delay literature to its change
- **Hypothesis:** A company filing LATER than it did a year ago is deteriorating, even if its absolute delay is still normal. The change should be more informative than the level, which is dominated by stable firm-specific reporting habits.
- **Formula:** `delay of latest 10-K - delay of previous 10-K`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `filing_size_change` — 10-K Size Change (YoY) ⭐ *novel*

- **Source:** Proxy for Cohen, Malloy & Nguyen (2020), 'Lazy Prices'
- **Hypothesis:** Firms that materially rewrite their annual report are signalling deterioration; filings change most when something is wrong. Lazy Prices finds changers underperform non-changers.
- **Formula:** `log(10-K bytes / previous 10-K bytes)`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1
- **Notes:** BYTE SIZE IS A PROXY for text change, not the Lazy Prices signal itself; true similarity needs ~50GB of filing text. Validated against real text similarity on a subsample in validate_proxy().

### Interaction

#### `beta_x_volregime` — Beta x Volatility Regime ⭐ *novel*

- **Source:** Novel; motivated by Frazzini & Pedersen (2014) and Moreira & Muir (2017)
- **Hypothesis:** Betting-against-beta should pay MORE when volatility is elevated and leverage constraints bind hardest. Centering the VIX term on its expanding median lets the sign of the interaction flip between calm and stressed regimes, which a plain product cannot do once ranks are taken per date.
- **Formula:** `beta_252 * (VIX - expanding_median(VIX))`
- **Inputs:** adj_close, mkt_rf, vix
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ivol_x_termstructure` — Idio Vol x VIX Term Structure ⭐ *novel*

- **Source:** Novel; motivated by Ang et al. (2006) and the variance risk premium literature (Bollerslev, Tauchen & Zhou 2009)
- **Hypothesis:** The idiosyncratic-volatility discount should be strongest when the VIX curve is inverted (near-term fear), because that is when lottery demand and short-horizon risk aversion are most dislocated.
- **Formula:** `ivol_252 * (VIX9D/VIX3M - expanding_median)`
- **Inputs:** adj_close, vix9d, vix3m
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `value_x_creditregime` — Value x Credit Regime ⭐ *novel*

- **Source:** Novel; motivated by the distress-risk reading of value (Fama & French 1996; Campbell, Hilscher & Szilagyi 2008)
- **Hypothesis:** If value compensates for distress risk, its payoff should depend on credit conditions: value should do worst when credit is deteriorating and best as credit recovers.
- **Formula:** `book_to_market_rank * (HYG/LQD - expanding_median)`
- **Inputs:** equity, close, shares_outstanding, hyg, lqd
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Discovery

#### `beta_asymmetry` — Downside minus Upside Beta ⭐ *novel*

- **Source:** Novel composite of Ang, Chen & Xing (2006)
- **Hypothesis:** A stock that participates fully in declines but not in rallies has an unattractive payoff profile that should be compensated. The asymmetry is the signal; either beta alone is mostly a market-exposure proxy.
- **Formula:** `beta(r_m<0) - beta(r_m>0) over 252 days`
- **Inputs:** adj_close, mkt_rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `capex_to_depreciation` — Capex / Depreciation ⭐ *novel*

- **Source:** Novel; motivated by Titman, Wei & Xie (2004)
- **Hypothesis:** Capex far above depreciation is expansion rather than maintenance. Scaling by depreciation (the firm's own replacement need) is more comparable across industries than scaling by assets, which conflates capital intensity with over-investment.
- **Formula:** `capex_ttm / depreciation_ttm, clipped to [0, 10]`
- **Inputs:** capex, depreciation
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `cash_conversion` — Cash Conversion ⭐ *novel*

- **Source:** Novel composite; motivated by Sloan (1996) and Dechow (1994)
- **Hypothesis:** Operating cash flow relative to reported earnings measures how much of profit is real. Unlike accruals scaled by assets, this is scale-free and comparable across asset-light and asset-heavy firms.
- **Formula:** `cfo_ttm / net_income_ttm, clipped to [-5, 5]`
- **Inputs:** cfo, netinc
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `corr_to_industry` — Correlation to Own Industry ⭐ *novel*

- **Source:** Novel; motivated by Pukthuanthong & Roll (2009) on integration measured by co-movement
- **Hypothesis:** A stock decoupling from its own industry is either idiosyncratically troubled or undergoing a business change. Low co-movement with peers should predict lower returns because it signals unmodelled firm-specific risk.
- **Formula:** `252-day correlation of daily returns with the equal-weighted peer-sector return`
- **Inputs:** adj_close, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

#### `ind_return_dispersion` — Industry Return Dispersion ⭐ *novel*

- **Source:** Novel; related to Connor & Korajczyk return-dispersion work and Garcia & Urosevic (2013)
- **Hypothesis:** Stocks in industries where peer returns are widely dispersed face more idiosyncratic uncertainty, and high dispersion marks industries in transition. Assigned at the industry level, so this is an industry-risk measure rather than a stock one.
- **Formula:** `cross-sectional std of 1-month peer returns within sector`
- **Inputs:** adj_close, sector
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ivol_rank_change` — Idio Vol Rank Change (6m) ⭐ *novel*

- **Source:** Novel; extends Ang et al. (2006) to rank dynamics
- **Hypothesis:** A stock whose idiosyncratic volatility is RISING relative to peers is deteriorating; the change should predict returns beyond the level, which is already captured by ivol_capm_252.
- **Formula:** `rank(ivol_252)_t - rank(ivol_252)_{t-6m}`
- **Inputs:** adj_close, mkt_rf
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `net_debt_change` — Net Debt Change ⭐ *novel*

- **Source:** Novel; related to Bradshaw, Richardson & Sloan (2006) on external financing
- **Hypothesis:** Firms actively deleveraging are strengthening; firms adding net debt are either stretching or funding over-investment. Measured as a change so it is not a leverage-level proxy.
- **Formula:** `(net_debt - net_debt_4q_ago) / assets_4q_ago`
- **Inputs:** debt_lt, debt_current, cash, assets
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `nominal_log_price` — Nominal Log Share Price ⭐ *novel*

- **Source:** Birru & Wang (2016), 'Nominal price illusion' — CONTROL
- **Hypothesis:** Nominal share price is an arbitrary management choice with no claim on fundamentals. Registered purely as a CONTROL: several candidate constructions (notably truncated fractional differentiation of log price) leak the nominal price level, and this feature is how that is detected rather than discovered.
- **Formula:** `log(close x cumulative split factor) = log(as-traded price)`
- **Inputs:** close, split_factor
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0
- **Notes:** CONTROL. Not a hypothesis. If a memory/trend feature is significant and correlates strongly with this, the finding is price illusion, not the intended effect.

#### `overnight_share_252` — Overnight Share of Return ⭐ *novel*

- **Source:** Berkman et al. (2012); Lou, Polk & Skouras (2019)
- **Hypothesis:** The fraction of total movement occurring overnight proxies for a retail clientele. Retail-dominated names are more prone to attention-driven overpricing and should subsequently underperform.
- **Formula:** `sum(overnight log return) / sum(|total log return|) over 252 days`
- **Inputs:** open, close, adj_close
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `value_rank_change` — Value Rank Change (12m) ⭐ *novel*

- **Source:** Novel; motivated by Asness, Moskowitz & Pedersen (2013) on value and momentum as complements
- **Hypothesis:** A stock becoming CHEAPER relative to peers (rising value rank) without a fundamental cause is being sold off and should subsequently recover. This measures the change in relative valuation rather than its level, so it is not a value proxy.
- **Formula:** `rank(fcf_yield)_t - rank(fcf_yield)_{t-12m}`
- **Inputs:** cfo, capex, close, shares_outstanding
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1

### Event

#### `adverse_8k_12m` — Adverse 8-K Events (12m)

- **Source:** Palmrose, Richardson & Scholz (2004) [restatements]; Hennes, Leone & Miller (2014) [auditor changes]; Li, Shroff, Venkataraman & Zhang (2011) [impairments]
- **Hypothesis:** Restatements, auditor changes, impairments, listing deficiencies and bankruptcies all signal deteriorating fundamentals or governance, and are followed by continued underperformance. Combined because each is individually too rare in a large-cap universe to test (165 restatements across 123 tickers here).
- **Formula:** `count of 8-Ks carrying item 4.01, 4.02, 2.06, 3.01 or 1.03 in the trailing 365 days`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `days_to_expected_ea` — Days to Expected Announcement

- **Source:** Frazzini & Lamont (2007, JFE)
- **Hypothesis:** Continuous form of the announcement premium: the closer a firm is to its expected announcement date, the stronger the attention effect. Negative sign because FEWER days to the event means a higher expected return.
- **Formula:** `(last year's announcement date + 365) - t, clipped to [0, 90]`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ea_delay_vs_norm` — Earnings Reporting Delay vs Own Norm

- **Source:** Chambers & Penman (1984); DeHaan, Shevlin & Thornock (2015, JAE)
- **Hypothesis:** Firms delay announcing bad news. The delay RELATIVE TO THE FIRM'S OWN habit is informative where the absolute level is mostly a stable reporting style, so this is measured as a deviation from the firm's trailing median.
- **Formula:** `days(period_end -> 2.02 filing) minus the firm's trailing 4-announcement median`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1

#### `ea_expected_month` — Expected Earnings Month

- **Source:** Frazzini & Lamont (2007, JFE), 'The earnings announcement premium'
- **Hypothesis:** Stocks earn a premium in the month they are EXPECTED to announce earnings, because attention-driven buying concentrates ahead of the event. This is a predictable-event premium rather than a firm characteristic, so it is orthogonal to every other feature here.
- **Formula:** `1 if the firm filed an item-2.02 8-K in the same calendar month one year ago, else 0`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +1
- **Notes:** Binary, roughly 25% ones; days_to_expected_ea is the continuous companion. Uses only announcements from >=12 months earlier, so no current-year information enters.

#### `item_402_24m` — Restatement Flag (item 4.02, 24m)

- **Source:** Palmrose, Richardson & Scholz (2004)
- **Hypothesis:** Item 4.02 is a formal statement that previously issued financial statements can no longer be relied upon. It carries roughly a -9% announcement return plus subsequent drift. Tested separately from the composite because it is the single most severe code.
- **Formula:** `1 if any item-4.02 8-K in the trailing 730 days`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** -1
- **Notes:** Very rare (165 filings, 123 tickers). Expect low power; a null here is uninformative rather than a rejection.

#### `item_502_12m` — Officer Departure 8-K Count (CONTROL)

- **Source:** None — registered as a CONTROL
- **Hypothesis:** Item 5.02 covers officer and director departures, but the items field carries only '5.02' without the sub-letter, so it conflates CEO firings with routine board retirements and with 5.02(e) compensation-plan amendments. Registered as a control for that dilution rather than as a hypothesis.
- **Formula:** `count of 8-Ks carrying item 5.02 in the trailing 365 days`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0
- **Notes:** CONTROL. Sub-code dilution expected to make this noise.

#### `item_801_12m` — Other-Events 8-K Count (CONTROL)

- **Source:** None — registered as a disclosure-volume CONTROL
- **Hypothesis:** Item 8.01 'Other Events' is a catch-all with no directional content. It exists to answer one question: if the adverse composite appears to work, does raw filing activity work equally well? If so the finding is a disclosure-volume proxy, not information — exactly the failure the insider sell-side control exposed earlier in this project.
- **Formula:** `count of 8-Ks carrying item 8.01 in the trailing 365 days`
- **Inputs:** sec_filings_meta
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0
- **Notes:** CONTROL. Not a hypothesis.

### Positioning

#### `vxf_front_oi_share` — Front-Month Open Interest Share ⭐ *novel*

- **Source:** Hong & Yogo (2012, JFE), 'What does futures market interest tell us about the macroeconomy and asset prices?'
- **Hypothesis:** Open interest concentrating in the front contract reflects positioning crowding. Hong & Yogo document OI predicting futures returns, but not for VIX specifically and not for the front-share construction used here, so this is a CONTROL rather than a signed prediction.
- **Formula:** `OI(M1) / sum(OI(M1..M8))`
- **Inputs:** vix_futures
- **Availability lag:** 0 trading day(s)
- **Expected sign:** +0
