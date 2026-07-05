# Algotrade - US and Nifty Strategy Pack

This repository contains two production-style intraday strategy scripts:

- `Strategy_blsh.py` for India market workflows (NSE / Nifty universe)
- `Strategy_blshus.py` for US market workflows

Both use a multi-signal model based on pivots, trend, momentum, and risk filters.

## What This Repo Includes

- `Strategy_blsh.py`: India strategy (Zerodha + KiteConnect flow)
- `Strategy_blshus.py`: US strategy (TigerOpen flow)
- `backtestind.csv`: India/Nifty backtest output
- `backtestus.csv`: US backtest output
- `E2E_backtest.csv`: sample backtest result
- `MU_backtest.csv`: sample backtest result

## Core Strategy Logic (Both Markets)

The scripts combine:

- support/resistance pivot detection
- ghost levels and position bias (`+1`, `-1`, `0`)
- Supertrend, MACD, RSI, VWMA, VWAP
- ATR-based risk controls
- candle and momentum confirmation
- entry/exit state tracking

Simplified trade idea:

```text
Long setup:
  Trend up + momentum confirmation + VWAP alignment + pivot support

Short setup:
  Trend down + momentum confirmation + VWAP alignment + pivot resistance

Exit:
  ATR/stop trigger OR reversal OR target logic
```

## Market Split

### US

- Script: `Strategy_blshus.py`
- Broker stack: TigerOpen SDK
- Typical use: US equities intraday signal + execution workflow

Run:

```bash
python Strategy_blshus.py
```

### Nifty / India (NSE)

- Script: `Strategy_blsh.py`
- Broker stack: Zerodha KiteConnect
- Typical use: Nifty/NSE symbol universe with 1-hour logic

Run:

```bash
python Strategy_blsh.py
```

## Setup

Install base dependencies:

```bash
pip install pandas numpy yfinance ta pandas-ta talib pytz pandas-market-calendars statsmodels
```

India (Nifty/NSE) extras:

```bash
pip install kiteconnect pyotp requests
```

US extras:

```bash
pip install tigeropen
```

## Configuration Notes

This repo expects private credential/config files that are intentionally not committed.

Examples:

- India flow expects local auth/config modules for Zerodha login
- US flow expects TigerOpen client credentials/keys

Keep all secrets outside version control.

## Backtest Files

- Use `backtestus.csv` for US metrics review.
- Use `backtestind.csv` for India/Nifty metrics review.
- `E2E_backtest.csv` and `MU_backtest.csv` are additional strategy result samples.

## Safety and Ops

- Start in paper/sim mode before live deployment.
- Validate symbol mapping and trading session times for each market.
- Add hard risk limits (max daily loss, max open trades, kill-switch).
- Monitor logs and broker order status on every run.

## Disclaimer

This code is for research and educational use. Trading involves risk, including loss of capital.
