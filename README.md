# Algorithmic Trading Strategy – NSE Equities

**Author:** Manoj Kumar  
**Experience:** 4+ years as a novice algo trader  
**Broker:** Zerodha (KiteConnect API)  
**Universe:** NSE equities  
**Interval:** 1-hour intraday bars  
**Status:** Production-ready live trading system

---

## Overview

A sophisticated **multi-signal intraday trading strategy** for Indian equities (NSE) that combines:

- **Support/Resistance Detection** — Dynamic pivot highs/lows with ghost levels
- **Technical Overlays** — Supertrend, MACD, RSI, VWMA, VWAP
- **Risk Filters** — ATR exhaustion, candle patterns, large-move/gap filters
- **Sentiment Guard** — Negative news sentiment CSV filters
- **Live Execution** — KiteConnect MARKET orders with email notifications
- **Automated Authentication** — Password + TOTP 2FA login

---

## Key Features

### 1. **Multi-Signal Entry/Exit Logic**
```
Entry Signals:
  ✓ Price breaks swing highs/lows
  ✓ VWAP crossover (close > or < VWAP)
  ✓ Supertrend direction confirmation
  ✓ MACD histogram + signal line alignment
  ✓ RSI divergence & overbought/oversold zones
  ✓ Support/Resistance level touches
  
Exit Signals:
  ✗ ATR-based stop-loss triggers
  ✗ Profit-taking at pivot R1/R2 levels
  ✗ Candle pattern reversals
  ✗ Negative sentiment flags
```

### 2. **Support/Resistance Framework**
- **Pivot Detection**: Identifies swing highs/lows over symmetric lookback windows
- **Ghost Levels**: Dynamic intermediate S/R that updates as price extends
- **Position Bias**: 
  - `+1` (Long bias) — Price >= last pivot low
  - `-1` (Short bias) — Price near pivot high
  - `0` (Neutral) — Waiting for confirmation

### 3. **Volume-Weighted Indicators**
- **VWMA**: Volume-Weighted Moving Average for trend confirmation
- **VWAP**: Intraday reference level; signals above/below volume-weighted fair value

### 4. **Risk Management**
- ATR-based dynamic stop-losses
- Large-move detection (filters whipsaw trades)
- Gap filter (ignores overnight gaps)
- Sentiment guard (blacklists negative-news stocks)

### 5. **Production Components**
- **Live Data**: yfinance 1-hour bars refreshed at market intervals
- **Authentication**: Automated 2FA login (password + TOTP)
- **Order Execution**: Real KiteConnect MARKET orders
- **Notifications**: Email alerts on trades & errors
- **Logging**: Comprehensive debug/info/error logs

---

## Architecture

```
Strategy_blsh.py
├── Authentication
│   ├── autologin_zerodha()      — Automated 2FA login + session generation
│   └── credential_management     — External credentials_zerodha.py
│
├── Utility Helpers
│   ├── check_condition()         — Boolean validation for Series/scalars
│   ├── vwma()                    — Volume-Weighted Moving Average
│   ├── calculate_vwap()          — VWAP + directional signal
│   └── adjust_transaction_date() — Pre-market timestamp alignment
│
├── Pivot & Support/Resistance
│   ├── find_swing_levels()       — Swing high/low detection
│   ├── calculate_support_resistance_positions()  — S/R bias signal
│   └── calculate_pivots_and_ghost_levels()       — Ghost-level dynamics
│
├── Technical Indicators (ta-lib, pandas-ta)
│   ├── Supertrend              — Trend direction + extremes
│   ├── MACD / RSI              — Momentum confirmation
│   ├── Candle Patterns         — Reversal recognition
│   └── Daily Pivots            — P, R1, R2, S1, S2 levels
│
├── Signal Generation
│   ├── Entry signals           — Multi-condition long/short triggers
│   ├── Exit signals            — Profit-taking & stop-loss rules
│   └── Sentiment filters       — Negative-news blacklist
│
└── Execution & Monitoring
    ├── KiteConnect API         — Live MARKET order placement
    ├── Position tracking       — Real-time P&L updates
    ├── Email notifications     — Trade alerts & error logs
    └── Thread safety           — Concurrent data fetch & order execution
```

---

## Setup & Installation

### Prerequisites
```bash
Python 3.8+
pip install pandas numpy yfinance pytz pandas-market-calendars
pip install ta talib pandas-ta
pip install kiteconnect pyotp requests
pip install scikit-learn statsmodels
```

### 1. **Zerodha Account Setup**
- Create a Zerodha account (broker for Indian equities)
- Generate API credentials: `API_KEY`, `API_SECRET`
- Enable TOTP 2FA and save the token

### 2. **Credentials Configuration**
Create `credentials_zerodha.py`:
```python
USERNAME = "your_zerodha_user_id"
PASSWORD = "your_zerodha_password"
API_KEY = "your_kiteconnect_api_key"
API_SECRET = "your_kiteconnect_api_secret"
TOTP_TOKEN = "your_totp_secret_key"  # From authenticator app
```

Create `api_urls.py`:
```python
LOGIN_URL = "https://kite.zerodha.com/api/login"
TWOFA_URL = "https://kite.zerodha.com/api/twofa"
```

### 3. **Stock Universe Configuration**
Create `paramSRin.csv`:
```csv
symbol,lot_size,capital_allocation
INFY,1,10000
TCS,1,10000
HDFC,1,5000
...
```

### 4. **Sentiment Blacklist (Optional)**
Create `negative_news.csv`:
```csv
symbol,reason,date
ADANIPORTS,insider_selling,2024-07-05
...
```

---

## Usage

### Running the Strategy
```python
python Strategy_blsh.py
```

**Expected Output:**
```
[2024-07-05 09:15:00] Login successful. Request Token: abc123xyz
[2024-07-05 09:16:00] Session generated. Access Token: xyz789abc
[2024-07-05 09:17:00] Loading 50 symbols from paramSRin.csv...
[2024-07-05 09:18:00] Fetching 1-hour bars for INFY, TCS, HDFC...
[2024-07-05 09:20:00] Computing signals...
[2024-07-05 09:21:15] BUY SIGNAL: INFY @ 1850.50 (Supertrend + VWAP breakout)
[2024-07-05 09:21:20] MARKET ORDER: BUY 10 INFY @ market price
[2024-07-05 09:21:25] Order executed. Qty: 10, Avg Price: 1850.75
[2024-07-05 09:22:00] Email notification sent to your_email@gmail.com
```

### Monitoring
- Check email for trade alerts & P&L updates
- Review logs in `trading_strategy.log`
- Monitor positions in Zerodha Kite console (parallel verification)

---

## Signal Logic (Simplified)

### **Long Entry** ✅
```
IF (
  price > VWAP                      AND
  Supertrend == BUY                 AND
  MACD_histogram > 0                AND
  RSI < 70 (not overbought)         AND
  close > Last_Swing_Low            AND
  NOT in negative_sentiment list    
)
THEN: Place BUY MARKET order
```

### **Short Entry** ❌
```
IF (
  price < VWAP                      AND
  Supertrend == SELL                AND
  MACD_histogram < 0                AND
  RSI > 30 (not oversold)           AND
  close < Last_Swing_High           AND
  NOT in negative_sentiment list
)
THEN: Place SELL MARKET order
```

### **Exit / Stop-Loss** 🛑
```
IF (
  trade_P&L < -ATR * risk_factor    OR
  price reaches pivot R1/R2 (long)  OR
  price reaches pivot S1/S2 (short) OR
  Supertrend reversal detected
)
THEN: Place EXIT MARKET order
```

---

## Key Technical Indicators

| Indicator | Purpose | Parameters |
|-----------|---------|------------|
| **Supertrend** | Trend direction & extremes | ATR period: 10, multiplier: 3.0 |
| **MACD** | Momentum & trend strength | Fast: 12, Slow: 26, Signal: 9 |
| **RSI** | Overbought/oversold levels | Period: 14, Buy < 30, Sell > 70 |
| **VWMA** | Volume-weighted trend | Length: 20 bars |
| **VWAP** | Intraday fair value | Cumulative from market open |
| **Pivots** | Daily S/R levels | P, R1, R2, S1, S2 |
| **Ghost Levels** | Dynamic intermediate S/R | Updated on each pivot discovery |
| **ATR** | Volatility & stop-loss sizing | Period: 14, Exit buffer: 1.5x ATR |

---

## Risk Management Rules

1. **Position Sizing**: Fixed lot allocation per stock (see `paramSRin.csv`)
2. **Stop-Loss**: ATR-based dynamic exits (no fixed %)
3. **Profit-Taking**: Pivot levels (R1, R2) + manual trail
4. **Sentiment Filter**: Blacklist stocks with negative news
5. **Gap Filter**: Ignore overnight gaps (pre-market data)
6. **Concurrency**: Separate threads for data fetch & order execution (thread-safe)

---

## Backtesting & Historical Analysis

This live strategy can be backtested using the same signal logic:

```python
# Pseudo-code for backtesting
df_historical = yfinance.download('INFY', period='1y', interval='1h')
signals = calculate_all_signals(df_historical)
backtest_results = run_backtest(signals, initial_capital=100000)
print(backtest_results.metrics())  # Sharpe, Max Drawdown, Win Rate, etc.
```

**Expected Metrics** (varies by market conditions):
- **Win Rate**: 52-58% (mechanical systems typically 50-60%)
- **Profit Factor**: 1.2-1.8x (gross profit / gross loss)
- **Sharpe Ratio**: 0.8-1.5 (intraday strategies often <1.0)
- **Max Drawdown**: 8-15% (typical for intraday)

---

## Interview Upload Checklist

Use this exact set when sharing your portfolio with interviewers:

1. `Strategy_blsh.py` (India live strategy)
2. `Strategy_blshus.py` (US live strategy)
3. `Us_SR.py` (US backtest + screening logic)
4. One backtest file:
   - `backtestus.csv` (recommended, includes risk metrics), or
   - `backtestind.csv` (legacy format)
5. `README.md` (this file)

### Which backtest CSV to share?

- `backtestus.csv` includes interview-grade metrics:
  - `win_rate`
  - `profit_factor`
  - `sharpe_ratio`
  - `max_drawdown_pct`
- `backtestind.csv` currently uses older columns and does not include all of the above.

### Important security note

Do not upload credentials, API keys, TOTP secrets, access tokens, or private key files.

---

## Skills Demonstrated

✅ **Quantitative Finance**
- Multi-signal strategy design
- Technical indicator combination
- Risk/reward ratio optimization
- Sentiment analysis integration

✅ **Software Engineering**
- API integration (KiteConnect)
- Authentication (2FA + TOTP)
- Error handling & logging
- Thread safety & concurrency
- Live data streaming

✅ **Python Expertise**
- Pandas/NumPy for time-series analysis
- ta-lib & pandas-ta for indicators
- Requests + pyotp for API security
- Email notifications (SMTP)
- CSV data handling

✅ **Production Code**
- Live trading execution (not backtesting only)
- Real P&L tracking
- Automated notifications
- Market hours awareness
- Holiday calendar handling

---

## Limitations & Future Enhancements

⚠️ **Current Limitations:**
- Intraday only (no overnight holds)
- NSE equities only (no derivatives/F&O)
- Single broker integration (Zerodha)
- No machine learning yet (but imports suggest future expansion)
- Manual sentiment CSV maintenance

🚀 **Future Enhancements:**
- ML classification for signal filtering (SVM, XGBoost)
- Multi-timeframe analysis (1h + 4h + daily)
- Options strategies (premium collection, spreads)
- Multi-broker support (ANT, SHOONYA, etc.)
- Automated news sentiment API
- Backtesting engine with walk-forward validation
- Cloud deployment (AWS Lambda for serverless execution)

---

## Disclaimer

⚠️ **Trading Disclaimer:**
This is an educational/personal trading strategy. Past performance ≠ future results. 
Use with caution. Start with small position sizes. Risk only capital you can afford to lose.

---

## Author Notes

- **Experience**: 4+ years developing and trading algo strategies on NSE
- **Live Trading**: Strategy actively traded during market hours (9:15 AM - 3:30 PM IST)
- **Development Timeline**: Started with pivot detection → evolved to multi-signal system
- **Key Learning**: Support/Resistance + volume-weighted overlays > standalone indicators
- **Next Focus**: Integration of sentiment analysis + ML for filter optimization

---

## Support & Questions

For questions or improvements, refer to:
- Zerodha KiteConnect docs: https://kite.trade/
- ta-lib documentation: https://github.com/mrjbq7/ta-lib
- Strategy logic review in inline comments throughout `Strategy_blsh.py`

---

**Last Updated:** July 5, 2024  
**Status:** ✅ Production-Ready | 🔄 Continuously Optimized
