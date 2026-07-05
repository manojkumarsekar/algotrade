"""
Algorithmic Trading Strategy — Indian Equities (NSE)
=====================================================
Author  : Manoj
Broker  : Zerodha (KiteConnect API)
Universe: NSE equities loaded from paramSRin.csv
Interval: 1-hour bars (via yfinance)
Strategy: Multi-signal intraday long/short with:
  - Support / Resistance pivot detection
  - Ghost-level & SR-position signals
  - Supertrend, MACD, RSI, VWMA overlays
  - ATR-exhaustion filter
  - Candle-pattern & VWAP filters
  - Daily pivot points (P / R1 / R2 / S1 / S2)
  - Large-move / gap filters
  - Sentiment guard (negative-news CSV)
  - Order execution via KiteConnect MARKET orders
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import csv
import time
import pickle
import logging
import warnings
import traceback
from threading import Thread
from datetime import datetime, date, timedelta, time as dtime

# ── Third-party: data & numerics ──────────────────────────────────────────────
import numpy as np
import pandas as pd
import yfinance as yf

# ── Third-party: technical analysis ──────────────────────────────────────────
import ta
import talib as tab
import pandas_ta as tap

# ── Third-party: market calendars & timezone ─────────────────────────────────
import pytz
import pandas_market_calendars as mcal

# ── Third-party: broker API ───────────────────────────────────────────────────
import pyotp
import requests
from kiteconnect import KiteConnect

# ── Third-party: email ────────────────────────────────────────────────────────
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# ── Third-party: ML (imported but kept for future use) ────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from statsmodels.tsa.stattools import adfuller

# ── Local credentials & endpoints ─────────────────────────────────────────────
from credentials_zerodha import USERNAME, PASSWORD, API_SECRET, API_KEY, TOTP_TOKEN
from api_urls import LOGIN_URL, TWOFA_URL

# ── Global display & warning settings ────────────────────────────────────────
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION
# ══════════════════════════════════════════════════════════════════════════════

def autologin_zerodha():
    """
    Automate Zerodha login using password + TOTP, then generate a KiteConnect
    session.

    Returns
    -------
    kite : KiteConnect | None
    access_token : str | None
    """
    try:
        session = requests.Session()

        # Step 1 — Password login
        response = session.post(LOGIN_URL, data={"user_id": USERNAME, "password": PASSWORD})
        response_data = response.json()
        if response.status_code != 200 or "data" not in response_data:
            raise Exception(f"Login failed: {response.text}")
        request_id = response_data["data"]["request_id"]

        # Step 2 — TOTP two-factor authentication
        twofa_pin = pyotp.TOTP(TOTP_TOKEN).now()
        response_1 = session.post(
            TWOFA_URL,
            data={
                "user_id": USERNAME,
                "request_id": request_id,
                "twofa_value": twofa_pin,
                "twofa_type": "totp",
            },
        )
        response_1_data = response_1.json()
        if response_1.status_code != 200 or "data" not in response_1_data:
            raise Exception(f"Two-factor authentication failed: {response_1.text}")

        # Step 3 — Extract request token from the KiteConnect redirect URL
        kite = KiteConnect(api_key=API_KEY)
        kite_url = kite.login_url()
        try:
            session.get(kite_url)
        except Exception as e:
            # The redirect raises an exception; parse the token from the URL
            e_msg = str(e)
            request_token = e_msg.split("request_token=")[1].split(" ")[0].split("&action")[0]

        print("Login successful. Request Token:", request_token)
        access_token = kite.generate_session(request_token, API_SECRET)["access_token"]
        return kite, access_token

    except Exception as e:
        print(f"Auto-login failed: {e}")
        return None, None


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def check_condition(condition):
    """Return True if condition is a scalar True or an all-True pandas Series."""
    if isinstance(condition, pd.Series):
        return condition.all()
    return condition


def adjust_transaction_date(row):
    """
    Shift a timestamp back by one calendar day if the hour is between 00:00
    and 03:59 (handles overnight/pre-market data alignment).
    """
    if 0 <= row.hour < 4:
        return row - pd.Timedelta(days=1)
    return row


def vwma(df, price_col="Close", volume_col="Volume", length=20):
    """
    Volume-Weighted Moving Average over `length` bars.

    Returns a Series aligned to df's index.
    """
    pv = df[price_col] * df[volume_col]
    return pv.rolling(length).sum() / df[volume_col].rolling(length).sum()


def calculate_vwap(df):
    """
    Add cumulative VWAP to df and a directional signal column VG:
      +1  — close above VWAP
      -1  — close below VWAP
       0  — equal
    """
    df["Typical_Price"] = (df["High"] + df["Low"] + df["Close"]) / 3
    df["Cum_Volume"] = df["Volume"].cumsum()
    df["Cum_Volume_Price"] = (df["Typical_Price"] * df["Volume"]).cumsum()
    df["VWAP"] = df["Cum_Volume_Price"] / df["Cum_Volume"]
    df["VG"] = np.where(
        df["Close"] > df["VWAP"], 1,
        np.where(df["Close"] < df["VWAP"], -1, 0),
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SWING / PIVOT DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def find_swing_levels(df, lookback=2):
    """
    Identify swing highs/lows by comparing each bar against its `lookback`
    neighbours on both sides.  Carries the last confirmed level forward and
    flags when price breaks it.
    """
    df["Swing_High"] = np.nan
    df["Swing_Low"] = np.nan

    for i in range(lookback, len(df) - lookback):
        if (
            df["Close"].iloc[i] > df["Close"].iloc[i - lookback:i].max()
            and df["Close"].iloc[i] > df["Close"].iloc[i + 1: i + 1 + lookback].max()
        ):
            df["Swing_High"].iloc[i] = df["Close"].iloc[i]

        if (
            df["Close"].iloc[i] < df["Close"].iloc[i - lookback:i].min()
            and df["Close"].iloc[i] < df["Close"].iloc[i + 1: i + 1 + lookback].min()
        ):
            df["Swing_Low"].iloc[i] = df["Close"].iloc[i]

    df["Last_Swing_High"] = df["Swing_High"].ffill()
    df["Last_Swing_Low"] = df["Swing_Low"].ffill()
    df["Breaks_Swing_High"] = df["Close"] > df["Last_Swing_High"]
    df["Breaks_Swing_Low"] = df["Close"] < df["Last_Swing_Low"]
    return df


def calculate_support_resistance_positions(df, left_bars=30, right_bars=30):
    """
    Compute pivot highs/lows using a look-left-only window (avoids look-ahead
    bias) and derive a position signal:
      +1  — price at or above last pivot low  → bullish bias
      -1  — price within 2 % of a pivot high → bearish / exit bias
       0  — neutral (forward-filled)
    """
    df["High_Pivot"] = np.nan
    df["Low_Pivot"] = np.nan
    df["Resistance"] = np.nan
    df["Support"] = np.nan
    df["SRPosition"] = np.nan

    # Pivot detection — look-left only to avoid future leakage
    for i in range(left_bars, len(df)):
        window_high = df["High"].iloc[i - left_bars: i + 1]
        window_low = df["Low"].iloc[i - left_bars: i + 1]
        if df["High"].iloc[i] == window_high.max():
            df.iloc[i, df.columns.get_loc("High_Pivot")] = df["High"].iloc[i]
        if df["Low"].iloc[i] == window_low.min():
            df.iloc[i, df.columns.get_loc("Low_Pivot")] = df["Low"].iloc[i]

    df["Resistance"] = df["High_Pivot"].ffill()
    df["Support"] = df["Low_Pivot"].ffill()

    # Position assignment
    for i in range(2, len(df)):
        pos = None
        if df["Close"].iloc[i] >= df["High_Pivot"].iloc[i] * 0.98:
            pos = -1  # Near a resistance pivot → bearish
        elif df["Close"].iloc[i] >= df["Low_Pivot"].iloc[i]:
            pos = 1   # Above last pivot low → bullish
        if pos is not None:
            df.iloc[i, df.columns.get_loc("SRPosition")] = pos

    df["SRPosition"] = df["SRPosition"].ffill().fillna(0)
    return df


def calculate_pivots_and_ghost_levels(df, length=50):
    """
    Identify pivot highs/lows within a symmetric window and project ghost
    levels that update as price discovers new extremes after each pivot.

    Ghost levels act as dynamic S/R reference points between confirmed pivots.
    """
    df["Pivot_High"] = np.nan
    df["Pivot_Low"] = np.nan
    df["Ghost_Level"] = np.nan
    df["GPosition"] = 0
    df["Max_High"] = np.nan
    df["Max_Low"] = np.nan

    max_price = -np.inf
    min_price = np.inf
    last_pivot_high = None
    ghost_level = np.nan

    for i in range(len(df)):
        start = max(0, i - length)
        end = min(len(df), i + length + 1)

        high_window = df["High"][start:end]
        low_window = df["Low"][start:end]

        df.iloc[i, df.columns.get_loc("Max_High")] = high_window.max()
        df.iloc[i, df.columns.get_loc("Max_Low")] = low_window.min()

        if df["High"].iloc[i] == high_window.max():
            df.iloc[i, df.columns.get_loc("Pivot_High")] = df["High"].iloc[i]
            df.iloc[i, df.columns.get_loc("GPosition")] = -1
            max_price = df["High"].iloc[i]
            ghost_level = max_price
            last_pivot_high = True

        elif df["Low"].iloc[i] == low_window.min():
            df.iloc[i, df.columns.get_loc("Pivot_Low")] = df["Low"].iloc[i]
            df.iloc[i, df.columns.get_loc("GPosition")] = 1
            min_price = df["Low"].iloc[i]
            ghost_level = min_price
            last_pivot_high = False

        # Update ghost level as price extends beyond the previous pivot
        if not pd.isna(ghost_level):
            if last_pivot_high:
                min_price = min(min_price, df["Low"].iloc[i])
                df.iloc[i, df.columns.get_loc("Ghost_Level")] = (
                    min_price if df["Low"].iloc[i] < max_price else ghost_level
                )
            else:
                max_price = max(max_price, df["High"].iloc[i])
                df.iloc[i, df.columns.get_loc("Ghost_Level")] = (
                    max_price if df["High"].iloc[i] > min_price else ghost_level
                )

    df["GPosition"] = df["GPosition"].replace(0, np.nan).ffill().fillna(0)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ATR EXHAUSTION FILTER
# ══════════════════════════════════════════════════════════════════════════════

def atr_exhaustion_vectorized(df, atr_col="ATR", atr_multiple=2, latch_bars=4):
    """
    Detect when a move from the session open (or from the day's extreme) exceeds
    `atr_multiple × ATR`, suggesting the trend may be exhausted.

    Adds:
      atr_exhaustion_signal : raw signal (+1 buy / -1 sell / 0 none)
      latched_signal        : signal latched for `latch_bars` bars
    """
    df = df.copy()
    session_open = df["Open"].iloc[0]
    atr = df[atr_col]

    cum_high = df["High"].cummax()
    cum_low = df["Low"].cummin()

    # Sell exhaustion: price has rallied far from open or from session low
    move_from_open = (df["Close"] * 0.02) - session_open
    move_from_cum_low = (df["Close"] * 0.02) - cum_low
    sell_signal = (move_from_open >= atr * atr_multiple) | (move_from_cum_low >= atr * atr_multiple)

    # Buy exhaustion: price has dropped far from open or from session high
    move_from_cum_high = (df["Close"] * 0.02) - cum_high
    buy_signal = (move_from_open <= -atr * atr_multiple) | (move_from_cum_high <= -atr * atr_multiple)

    df["atr_exhaustion_signal"] = np.select([buy_signal, sell_signal], [1, -1], default=0)

    buy_latch = df["atr_exhaustion_signal"].rolling(window=latch_bars, min_periods=1).max()
    sell_latch = df["atr_exhaustion_signal"].rolling(window=latch_bars, min_periods=1).min()

    df["latched_signal"] = np.select([buy_latch == 1, sell_latch == -1], [1, -1], default=0)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# POSITION SIGNAL CALCULATORS
# ══════════════════════════════════════════════════════════════════════════════

def calc(df):
    """
    Compute an intraday position column (`pos`) from indicator signals.

    Entry rules (long):
      GPosition == SRPosition == 1  AND  SMSignal == -1  (contrarian entry into trend)

    Entry rules (short):
      GPosition == SRPosition == -1  AND  SMSignal == 1

    Exit: flip of SRPosition.  Marks `SL_trig` if exit occurs at a loss.
    """
    df["pos"] = 0
    df["SL_trig"] = 0
    current_pos = 0
    entry_close = None

    for i in range(len(df)):
        close, gpos, ppos, smsignal, atr, current_time = df.iloc[i][
            ["Close", "Gpos", "Ppos", "SMSignal", "ATR", "CurrentTime"]
        ]
        current_time = pd.to_datetime(current_time).time()

        if ppos == gpos == 1 and smsignal == -1 and current_pos == 0:
            current_pos = 1
            entry_close = close

        elif ppos == gpos == -1 and smsignal == 1 and current_pos == 0:
            current_pos = -1
            entry_close = close

        elif current_pos == 1 and ppos == -1:
            df.at[i, "SL_trig"] = 1 if close < entry_close else 0
            current_pos = 0

        elif current_pos == -1 and ppos == 1:
            df.at[i, "SL_trig"] = -1 if close > entry_close else 0
            current_pos = 0

        df.at[i, "pos"] = current_pos

    return df


def calc2(df):
    """
    Extended position tracker with explicit TP / SL management.

    Entry: same multi-signal logic as `calc` with additional candle-pattern
    and time filters (no trades before 09:25 IST).

    TP / SL percentages:
      Long  — TP +0.87 % | SL -1.5 %
      Short — TP -1.0 %  | SL +1.5 %

    Adds columns: epos, tp_value, sl_value, TP_triggered, SL_triggered,
                  strategy_returns, cumulative_returns.
    """
    import datetime as _dt

    df["epos"] = 0
    df["tp_value"] = 0
    df["sl_value"] = 0
    df["TP_triggered"] = 0
    df["SL_triggered"] = 0

    current_pos = 0
    tp = sl = tptrigger = sltrigger = 0

    for i in range(len(df)):
        (close, gpos, ppos, smsignal, csm, atr,
         cg, wic, ph, pl, current_time) = df.iloc[i][
            ["Close", "Gpos", "Ppos", "SMSignal", "CSM",
             "ATR", "Color", "Wick", "prehigh", "prelow", "CurrentTime"]
        ]

        if isinstance(current_time, str):
            current_time = pd.to_datetime(current_time).time()
        elif isinstance(current_time, _dt.datetime):
            current_time = current_time.time()

        # ── Long entry ───────────────────────────────────────────────────────
        if (
            ppos == gpos == cg == wic == pl == 1
            and (smsignal == -1 or csm == -1)
            and current_pos == 0
            and current_time >= dtime(9, 25)
        ):
            current_pos = 1
            tp = (1 + 0.0087) * close
            sl = (1 - 0.015) * close
            tptrigger = sltrigger = 0

        # ── Short entry ──────────────────────────────────────────────────────
        elif (
            ppos == gpos == cg == wic == ph == -1
            and (smsignal == 1 or csm == 1)
            and current_pos == 0
            and current_time >= dtime(9, 25)
        ):
            current_pos = -1
            tp = (1 - 0.01) * close
            sl = (1 + 0.015) * close
            tptrigger = sltrigger = 0

        # ── Long exit (signal flip) ──────────────────────────────────────────
        elif current_pos == 1 and ppos == -1:
            current_pos = 0
            tp = sl = 0
            tptrigger = 1

        # ── Short exit (signal flip) ─────────────────────────────────────────
        elif current_pos == -1 and ppos == 1:
            current_pos = 0
            tp = sl = 0
            tptrigger = -1

        # ── In-trade TP / SL monitoring ──────────────────────────────────────
        elif current_pos == 1:
            if close > tp and not close < sl:
                tptrigger = 1
            elif close < sl and not close > tp:
                sltrigger = 1

        elif current_pos == -1:
            if close < tp and not close > sl:
                tptrigger = -1
            elif close > sl and not close < tp:
                sltrigger = -1

        df.at[i, "epos"] = current_pos
        df.at[i, "tp_value"] = tp
        df.at[i, "sl_value"] = sl
        df.at[i, "TP_triggered"] = tptrigger
        df.at[i, "SL_triggered"] = sltrigger

    df["strategy_returns"] = df["pos"].shift(1) * df["Close"].pct_change()
    df["cumulative_returns"] = (1 + df["strategy_returns"]).cumprod()
    return df


# ══════════════════════════════════════════════════════════════════════════════
# DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def extract_latest_value_with_condition(df):
    """
    Given a DataFrame with a 'Date' column, return the latest-day SL/TP
    trigger values as a tuple (sl_result, tp_result, sl_r).
    """
    df.set_index("Date", inplace=True)
    df.index = pd.to_datetime(df.index, errors="coerce", dayfirst=True)
    df = df[~df.index.isna()]

    latest_date = df.index.max().date()
    latest_rows = df[df.index.date == latest_date]

    sl_rows = latest_rows[latest_rows["SL_triggered"].isin([1, -1])]
    tp_rows = latest_rows[latest_rows["TP_triggered"].isin([1, -1])]
    slr_rows = latest_rows[latest_rows["SL_trig"].isin([1, -1])]

    sl_result = sl_rows["SL_triggered"].iloc[-1] if not sl_rows.empty else None
    tp_result = tp_rows["TP_triggered"].iloc[-1] if not tp_rows.empty else None
    sl_r = slr_rows["SL_trig"].iloc[-1] if not slr_rows.empty else None

    return sl_result, tp_result, sl_r


def get_recent_ppos_group(df):
    """Return the contiguous tail of df where Ppos equals its current value."""
    recent_ppos = df["Ppos"].iloc[-1]
    mask = (df["Ppos"][::-1] != recent_ppos).cumsum()
    return df.iloc[-(mask == 0).sum():]


def trend_average_and_direction_dynamic(df, n=4):
    """
    Within the most recent contiguous Ppos group, compute the n-bar average
    close and determine whether the current close is above (+1) or below (-1)
    that average.  Result is written to the last row of the group.
    """
    recent_ppos = df["Ppos"].iloc[-1]
    mask = (df["Ppos"][::-1] != recent_ppos).cumsum()
    recent_group = df.iloc[-(mask == 0).sum():].copy()

    recent_group["avg_price"] = float("nan")
    recent_group["trend"] = float("nan")

    available_candles = len(recent_group)
    if available_candles > 0:
        avg_price = recent_group["Close"].iloc[max(-available_candles, -n):].mean()
        current_price = recent_group["Close"].iloc[-1]
        trend = 1 if current_price > avg_price else (-1 if current_price < avg_price else 0)
        recent_group.iloc[-1, recent_group.columns.get_loc("avg_price")] = avg_price
        recent_group.iloc[-1, recent_group.columns.get_loc("trend")] = trend

    return recent_group


def detect_uptrend_retest(df, ma=5, tolerance=0.002):
    """
    Identify uptrend-retest-bounce patterns using a simple moving average.
    Symmetric logic produces a short_signal for downtrend retests.
    """
    df = df.copy()
    df["MAV"] = df["Close"].rolling(ma).mean()

    df["uptrend"] = (df["Close"] > df["MAV"]).astype(int)
    df["retest"] = (
        (df["Close"] < df["MAV"] * (1 + tolerance))
        & (df["Close"] > df["MAV"] * (1 - tolerance))
    ).astype(int)
    df["Bounce"] = (
        (df["retest"].shift(1) == 1) & (df["Close"] > df["Close"].shift(1))
    ).astype(int)
    df["long_signal"] = (
        (df["uptrend"].shift(2) == 1)
        & (df["retest"].shift(1) == 1)
        & (df["Bounce"] == 1)
    ).astype(int)

    df["downtrend"] = (df["Close"] < df["MAV"]).astype(int)
    df["retest_short"] = (
        (df["Close"] > df["MAV"] * (1 - tolerance))
        & (df["Close"] < df["MAV"] * (1 + tolerance))
    ).astype(int)
    df["drop"] = (
        (df["retest_short"].shift(1) == 1) & (df["Close"] < df["Close"].shift(1))
    ).astype(int)
    df["short_signal"] = (
        (df["downtrend"].shift(2) == 1)
        & (df["retest_short"].shift(1) == 1)
        & (df["drop"] == 1)
    ).astype(int)

    return df


def add_max_diff_columns(df, flow_column="positions", mark_column="Close"):
    """
    For each contiguous segment of the same `flow_column` value, track the
    maximum price excursion (in points) from the segment's starting close.
    Writes intermediate differences to 'Logic' and segment maxima to 'Output'.
    """
    df[mark_column] = pd.to_numeric(df[mark_column], errors="coerce")
    df["Logic"] = None
    df["Output"] = None

    group_start = group_flow = None
    max_diff = 0

    for index, row in df.iterrows():
        current_flow = row[flow_column]
        current_mark = row[mark_column]
        if pd.isna(current_mark):
            continue

        if group_flow is None or current_flow != group_flow:
            # Finalise the previous segment
            if group_flow is not None:
                prev_index = df.index[df.index.get_loc(index) - 1]
                df.at[prev_index, "Output"] = max_diff

            group_start = current_mark
            group_flow = current_flow
            max_diff = 0

        diff = current_mark - group_start
        if current_flow == 1:
            df.at[index, "Logic"] = diff
            max_diff = max(max_diff, diff)
        elif current_flow == -1:
            df.at[index, "Logic"] = -diff
            max_diff = max(max_diff, -diff)

    df.at[df.index[-1], "Output"] = max_diff
    return df


# ══════════════════════════════════════════════════════════════════════════════
# DATA DOWNLOAD
# ══════════════════════════════════════════════════════════════════════════════

def downloadtic(tickers):
    """
    Download 250 days of 1-hour OHLCV data for all `tickers` via yfinance,
    convert to IST, and return a dict keyed by ticker symbol.
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=250)

    df = yf.download(
        tickers,
        interval="1h",
        start=start_date.strftime("%Y-%m-%d"),
        end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        group_by="ticker",
    )

    ticker_data = {}
    for ticker in tickers:
        if isinstance(df.columns, pd.MultiIndex):
            ticker_df = df[ticker].copy()
        else:
            ticker_df = df.copy()

        ticker_df.reset_index(inplace=True)
        if isinstance(ticker_df.columns, pd.MultiIndex):
            ticker_df.columns = ticker_df.columns.droplevel(0)

        ticker_df["Datetime"] = pd.to_datetime(ticker_df["Datetime"])
        ticker_df.set_index("Datetime", inplace=True)
        ticker_df.index = ticker_df.index.tz_convert("Asia/Kolkata")
        ticker_df.columns = ["Open", "High", "Low", "Close", "Volume"]
        ticker_df.index = pd.to_datetime(ticker_df.index)
        ticker_data[ticker] = ticker_df

    return ticker_data


# ══════════════════════════════════════════════════════════════════════════════
# STRATEGY CLASS
# ══════════════════════════════════════════════════════════════════════════════

class Strategy:
    """
    Core trading strategy.

    Class-level state tracks entry flags, SL/TP levels, and last-known
    resistance/support levels across multiple instruments within a session.
    All instance-level state is specific to one symbol per tick.

    Lifecycle per tick
    ------------------
    1. Reload Kite session config
    2. Fetch daily data for pivot point calculation (once per day)
    3. Load intraday OHLCV from the shared download
    4. Read current broker position and available balance
    5. Compute all technical indicators and derived signals
    6. Evaluate entry / exit conditions
    7. Place a MARKET order if signal differs from current position
    """

    # ── Class-level session state (shared across all instrument instances) ──
    symb = {}           # {symbol: position flag}  1 if entered, 0 if flat
    sl = {}             # {symbol: stop-loss price}
    tp = {}             # {symbol: take-profit price}
    enter = 0           # session-level entry counter
    last_date = None    # date of last session reset
    en2 = 0             # secondary entry flag
    rtime = {}          # {symbol: last order time string}
    entry_time = {}     # {symbol: datetime of entry}
    rsl = 0             # session reverse-SL flag
    rtp = 0             # session reverse-TP flag
    today_ind = pd.DataFrame([])
    last_date2 = {}     # {symbol: last daily-data refresh date}
    last_date3 = {}
    last_sup = {}       # {symbol: last support price}
    last_res = {}       # {symbol: last resistance price}
    piv = {}            # {symbol: daily pivot value}
    r1 = {}             # {symbol: R1}
    r2 = {}             # {symbol: R2}
    s1 = {}             # {symbol: S1}
    s2 = {}             # {symbol: S2}
    last_close = {}
    today_close = {}
    access_token = None

    # ── Constructor ─────────────────────────────────────────────────────────

    def __init__(self, symbol, instrument_name, tok, df3):
        """
        Parameters
        ----------
        symbol          : NSE trading symbol, e.g. 'RELIANCE'
        instrument_name : Yahoo Finance ticker, e.g. 'RELIANCE.NS'
        tok             : Zerodha access token
        df3             : Pre-downloaded intraday DataFrame for this symbol
        """
        self.symbol = symbol
        self.tok = tok
        self.initial_position = False
        self.current_position = 0
        self.qty = 0
        self.pnl = 0
        self.instrument_name = instrument_name
        self.res = None
        self.request_id = 0
        self.new_signal = None
        self.lar = 0
        self.lr = 0
        self.df3 = df3

        self.current_date = datetime.now().strftime("%Y%m%d")
        self.df = pd.DataFrame([])
        self.position_action = 0
        self.results_df = pd.DataFrame([])
        self.filt_df = pd.DataFrame([])
        self.samedate = False

        # ── Initialisation sequence ─────────────────────────────────────────
        self.get_client_config()
        self.retrieve_data2()       # Daily data → pivot levels
        self.retrieve_data()        # Intraday data
        self.get_position()         # Current broker position
        self.find_quantity()        # Position size calculation
        self.compute_indicators2()  # All indicator & signal computation

        # Reset session-level counters at the start of each trading day
        today = date.today()
        if Strategy.last_date != today:
            Strategy.enter = 0
            Strategy.rsl = 0
            Strategy.rtp = 0
            Strategy.last_date = today
            Strategy.en2 = 0
            Strategy.rtime = {}
            Strategy.symb = {}

        # Initialise per-symbol class-level state on first encounter
        if self.symbol not in Strategy.symb:
            Strategy.symb[self.symbol] = 0
            Strategy.sl[self.symbol] = 0
            Strategy.tp[self.symbol] = 0
            Strategy.rtime[self.symbol] = "00:00:00"
            Strategy.entry_time[self.symbol] = datetime.now()

        self.generate_signals2()
        self.place_order()

    # ── Session / config helpers ─────────────────────────────────────────────

    def get_client_config(self):
        """Initialise the KiteConnect client with the stored access token."""
        self.api_key = os.getenv("KITE_API_KEY", "")
        self.kite = KiteConnect(self.api_key)
        self.token = self.tok
        self.kite.set_access_token(self.tok)

    def to_dict(self):
        return self.data

    def getReqId(self):
        """Increment and return a unique request ID (steps of 192)."""
        self.request_id += 192
        print(f"Request Id: {self.request_id}")
        return self.request_id

    # ── Pickle-based position persistence ────────────────────────────────────

    def has_saved_positions(self):
        """
        Return 1 if today's position pickle records any open (±1) position,
        0 otherwise.
        """
        today_date = datetime.today().strftime("%Y-%m-%d")
        pickle_file = f"live2/position_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                position_data = data.get("positions", data)
                return 1 if any(v in (1, -1) for v in position_data.values()) else 0
        return 0

    def save_position_pickle(self, position_value):
        """Persist `position_value` for this symbol in today's pickle file."""
        today_date = datetime.today().strftime("%Y-%m-%d")
        pickle_file = f"live2/position_{today_date}.pkl"

        data = {}
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)

        if isinstance(data, dict) and "positions" in data:
            data["positions"][self.symbol] = position_value
        else:
            data[self.symbol] = position_value

        with open(pickle_file, "wb") as f:
            pickle.dump(data, f)

    def load_position_pickle(self):
        """Return the persisted position for this symbol (default 0 = flat)."""
        today_date = datetime.today().strftime("%Y-%m-%d")
        pickle_file = f"live2/position_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                return data.get("positions", data).get(self.symbol, 0)
        return 0

    def load_pnl_pickle(self):
        """Return the persisted unrealised PnL for this symbol (default 0.0)."""
        today_date = datetime.today().strftime("%Y-%m-%d")
        pickle_file = f"live2/position_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            return data.get("pnl", {}).get(self.symbol, {}).get("unrealized", 0.0)
        return 0.0

    def load_close_pickle(self):
        """Return the persisted average entry price for this symbol (default 0.0)."""
        today_date = datetime.today().strftime("%Y-%m-%d")
        pickle_file = f"live2/position_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            return data.get("close", {}).get(self.symbol, {}).get("close", 0.0)
        return 0.0

    # ── Data retrieval ────────────────────────────────────────────────────────

    def retrieve_data(self):
        """Load pre-downloaded intraday DataFrame into self.df."""
        self.df = self.df3
        self.df.index = pd.to_datetime(self.df.index)

    def retrieve_data2(self):
        """
        Fetch previous-day OHLC from yfinance (once per calendar day) and
        compute standard floor-trader pivot levels:
          Pivot = (H + L + C) / 3
          R1 = 2P − L  |  R2 = P + (H − L)
          S1 = 2P − H  |  S2 = P − (H − L)
        """
        today = date.today()

        # Ensure per-symbol dict entries exist
        for attr in [Strategy.piv, Strategy.r1, Strategy.s1, Strategy.r2, Strategy.s2]:
            if self.symbol not in attr:
                attr[self.symbol] = 0

        if Strategy.last_date2.get(self.symbol) != today:
            Strategy.last_date2[self.symbol] = today

            self.pivd = yf.download(self.instrument_name, period="10d", interval="1d", auto_adjust=True)

            # Flatten MultiIndex columns if present
            if isinstance(self.pivd.columns, pd.MultiIndex):
                self.pivd.columns = self.pivd.columns.get_level_values(1)
            self.pivd.columns = ["Close", "High", "Low", "Open", "Volume"]

            self.pivd.reset_index(inplace=True)
            self.pivd.rename(columns={"Date": "Datetime"}, inplace=True)
            self.pivd["Datetime"] = pd.to_datetime(self.pivd["Datetime"])
            self.pivd.set_index("Datetime", inplace=True)

            # Use the second-to-last completed day as the reference session
            prev_high = self.pivd["High"].shift(1).iloc[-1]
            prev_low = self.pivd["Low"].shift(1).iloc[-1]
            prev_close = self.pivd["Close"].shift(1).iloc[-1]
            print(f"Pivot inputs  High={prev_high}  Low={prev_low}  Close={prev_close}")

            Strategy.piv[self.symbol] = (prev_high + prev_low + prev_close) / 3
            Strategy.r1[self.symbol] = (2 * Strategy.piv[self.symbol]) - prev_low
            Strategy.s1[self.symbol] = (2 * Strategy.piv[self.symbol]) - prev_high
            Strategy.r2[self.symbol] = Strategy.piv[self.symbol] + (prev_high - prev_low)
            Strategy.s2[self.symbol] = Strategy.piv[self.symbol] - (prev_high - prev_low)

    # ── Broker integration ────────────────────────────────────────────────────

    def find_quantity(self):
        """
        Determine the number of shares to buy/sell based on a fixed BUDGET
        (₹50,000) divided by the latest close price.  Sets buy_quantity and
        sell_quantity to 0 if balance is insufficient.
        """
        BUDGET = 50_000

        self.total_value = None
        self.total_values2 = None

        self.latest_close_price = float(self.df["Close"].iloc[-1])

        self.cash = self.kite.margins()
        self.bal = self.cash["equity"]["available"]["live_balance"]
        self.account_bal = float(self.bal)
        print(f"Balance: {self.account_bal}  |  Last Close: {self.latest_close_price}")

        if self.account_bal < 1000:
            print("Insufficient balance — quantities set to 0.")
            self.buy_quantity = self.sell_quantity = 0
            return

        try:
            self.buy_quantity = round(BUDGET / self.latest_close_price)
        except (TypeError, ValueError) as e:
            print(f"Buy quantity calculation error: {e}")
            self.buy_quantity = 0

        try:
            self.sell_quantity = round(BUDGET / self.latest_close_price)
        except (TypeError, ValueError) as e:
            print(f"Sell quantity calculation error: {e}")
            self.sell_quantity = 0

        print(f"Buy Qty: {self.buy_quantity}  |  Sell Qty: {self.sell_quantity}")

    def get_position(self):
        """
        Fetch live positions from Zerodha and set:
          self.current_position : 1 if any open lot exists, else 0
          self.position_action  : 'BUY' | 'SELL' | 0
          self.position_quantity: actual signed quantity
        """
        self.trade = pd.DataFrame(self.kite.trades())
        self.pos = self.kite.positions()
        self.position = pd.DataFrame(self.pos["net"])

        if not self.position.empty:
            symbol_pos = self.position[self.position["tradingsymbol"] == self.symbol]
            if not symbol_pos.empty:
                try:
                    self.tradingsymbol = symbol_pos.iloc[0]["tradingsymbol"]
                    self.position_quantity = symbol_pos.iloc[0]["quantity"]
                    self.current_position = 1 if self.position_quantity != 0 else 0
                    self.position_action = (
                        "SELL" if self.position_quantity < 0
                        else "BUY" if self.position_quantity > 0
                        else 0
                    )
                except (IndexError, KeyError):
                    self.tradingsymbol = None
                    self.position_quantity = 0
                    self.current_position = 0
                    self.position_action = 0
            else:
                non_zero = self.position[self.position["quantity"] != 0]
                self.current_position = 1 if not non_zero.empty else 0

        print(f"Current Position: {self.current_position}")

    # ── Indicator computation ─────────────────────────────────────────────────

    def compute_indicators2(self):
        """
        Compute all technical indicators and composite signals required for
        entry/exit decisions.  Results are written to self.df, accumulated
        into a per-day CSV (live2/<symbol>_output_data_<date>.csv), and
        summarised in self.calc_df for signal generation.

        Indicators computed
        -------------------
        ATR (78), ADX (14), RSI (14), MACD (12/26/9), Supertrend (10×3),
        VWMA (20), Bollinger Bands (15±2σ), VWAP, pivot S/R positions,
        ghost levels, ATR exhaustion, daily pivot bands (P/R1/R2/S1/S2),
        candle-pattern flags (Hammer, InvHammer, Doji, Spinning Top, etc.),
        gap analysis, large-move filters, and sentiment guard.
        """
        current_date = datetime.now()
        self.current_hour = current_date.hour
        self.current_minute = current_date.minute

        self.df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)

        # ── Trend & momentum indicators ──────────────────────────────────────
        self.df["ATR"] = tab.ATR(self.df["High"], self.df["Low"], self.df["Close"], timeperiod=78)
        self.df["ADX"] = tab.ADX(self.df["High"], self.df["Low"], self.df["Close"], timeperiod=14)
        self.adx = self.df["ADX"].iloc[-1]
        print(f"ADX: {self.adx}")

        # ── ATR-based exhaustion filters ─────────────────────────────────────
        atr_multiple = 2

        self.df["recent_low"] = self.df["Low"].rolling(window=10, min_periods=1).min()
        self.df["atr_sell_signal"] = (
            self.df["Close"] >= self.df["recent_low"] + self.df["ATR"] * atr_multiple
        ).astype(int)
        self.df["atr_sell_signal_carry"] = self.df["atr_sell_signal"].rolling(window=3, min_periods=1).max()
        self.atrsell = self.df["atr_sell_signal_carry"].iloc[-1]

        self.df["recent_high"] = self.df["High"].rolling(window=10, min_periods=1).max()
        self.df["atr_buy_signal"] = (
            self.df["Close"] <= self.df["recent_high"] - self.df["ATR"] * atr_multiple
        ).astype(int)
        self.df["atr_buy_signal_carry"] = self.df["atr_buy_signal"].rolling(window=3, min_periods=1).max()
        self.atrbuy = self.df["atr_buy_signal_carry"].iloc[-1]

        # ── Volume filter ─────────────────────────────────────────────────────
        self.df["recent_vol"] = self.df["Volume"].shift(1).rolling(window=20, min_periods=1).mean()
        self.df["vol_signal"] = (self.df["Volume"] >= self.df["recent_vol"]).astype(int)
        self.df["vol_signal_carry"] = self.df["vol_signal"].rolling(window=3, min_periods=1).max()
        self.vols = self.df["vol_signal_carry"].iloc[-1]

        # ── Simple moving average signal ──────────────────────────────────────
        self.df["5Close"] = self.df["Close"].rolling(window=5).mean()
        self.df["smsignal"] = np.where(self.df["Close"] > self.df["5Close"], 1, -1)

        self.current_date = self.df.index[-1].date()
        self.current_time = self.df.index[-1].time()

        self.df["preclose"] = np.where(self.df["Close"] > self.df["Close"].shift(1), 1, -1)
        self.preclose = self.df["preclose"].iloc[-1]

        # Candle-structure momentum: close crossing the 5-bar MA
        self.df["csm"] = np.where(
            (self.df["Low"] < self.df["5Close"])
            & (self.df["Close"] > self.df["5Close"])
            & (self.df["Close"] > self.df["Open"]),
            -1,
            np.where(
                (self.df["High"] > self.df["5Close"])
                & (self.df["Close"] < self.df["5Close"])
                & (self.df["Close"] < self.df["Open"]),
                1,
                0,
            ),
        )
        self.csm = self.df["csm"].iloc[-1]

        # ── Core indicators ───────────────────────────────────────────────────
        self.df["rsi"] = tab.RSI(self.df["Close"], timeperiod=14)
        self.df["VWMA"] = vwma(self.df, length=20)
        self.df["macd"], self.df["macd_s"], self.df["macd_h"] = tab.MACD(
            self.df["Close"], fastperiod=12, slowperiod=26, signalperiod=9
        )
        self.df["mac"] = np.where(self.df["macd"] > self.df["macd_s"], 1, -1)

        supertrend_df = tap.supertrend(
            self.df["High"], self.df["Low"], self.df["Close"], length=10, multiplier=3
        )
        self.df["sutrend"] = supertrend_df["SUPERT_10_3.0"]
        self.df["su_dir"] = supertrend_df["SUPERTd_10_3.0"]

        self.rsi = self.df["rsi"].iloc[-1]
        self.vma = self.df["VWMA"].iloc[-1]
        self.macd = self.df["macd"].iloc[-1]
        self.macd_s = self.df["macd_s"].iloc[-1]
        self.macd_d = self.df["macd_h"].iloc[-1]
        self.sutrend = self.df["sutrend"].iloc[-1]
        self.sdir = self.df["su_dir"].iloc[-1]
        self.mac = self.df["mac"].iloc[-1]
        print(f"Supertrend Direction: {self.sdir}")

        # ── Candle-structure flags ────────────────────────────────────────────
        self.df["3C"] = self.df["Close"].rolling(window=2).mean()
        self.df["3sm"] = np.where(self.df["Close"] > self.df["3C"], 1, -1)

        self.open = self.df["Open"].iloc[-1]
        self.high = self.df["High"].iloc[-1]
        self.low = self.df["Low"].iloc[-1]
        self.clos = self.df["Close"].iloc[-1]

        # Bullish (+1) or bearish (-1) close vs open
        self.df["CloseGreaOpen"] = np.where(self.df["Close"] > self.df["Open"], 1, -1)
        self.cg = self.df["CloseGreaOpen"].iloc[-1]

        # Upper-wick dominated (-1) or lower-wick dominated (+1)
        self.df["wick"] = np.where(
            (self.df["High"] - self.df["Close"]) > (self.df["Close"] - self.df["Low"]), -1, 1
        )
        self.wic = self.df["wick"].iloc[-1]

        d = abs(self.df["Close"] - self.df["Open"])
        self.df["Hammer"] = (
            (self.df[["Open", "Close"]].min(axis=1) - self.df["Low"] > d)
            & (self.df["High"] - self.df[["Open", "Close"]].max(axis=1) < d)
        ).astype(int)
        self.df["Inv_Hammer"] = (
            (self.df["High"] - self.df[["Open", "Close"]].max(axis=1) > d)
            & (self.df[["Open", "Close"]].min(axis=1) - self.df["Low"] < d)
        ).astype(int)

        self.ham = self.df["Hammer"].iloc[-1]
        self.iham = self.df["Inv_Hammer"].iloc[-1]

        self.df["upper_wick"] = self.df["High"] - self.df[["Open", "Close"]].max(axis=1)
        self.df["lower_wick"] = self.df[["Open", "Close"]].min(axis=1) - self.df["Low"]
        self.df["body"] = abs(self.df["Close"] - self.df["Open"])
        self.df["range"] = self.df["High"] - self.df["Low"]

        # Hanging man: long lower wick, tiny upper wick
        self.df["long_lower_wick"] = (
            (self.df["lower_wick"] >= 2 * self.df["body"])
            & (self.df["upper_wick"] <= 0.2 * self.df["body"])
        ).astype(int)

        # Shooting star: long upper wick, tiny lower wick
        self.df["long_upper_wick"] = (
            (self.df["upper_wick"] >= 2 * self.df["body"])
            & (self.df["lower_wick"] <= 0.2 * self.df["body"])
        ).astype(int)

        self.hang = self.df["long_lower_wick"].iloc[-1]
        self.shoot = self.df["long_upper_wick"].iloc[-1]

        # ── Yesterday's close (for gap detection) ────────────────────────────
        self.df.index = pd.to_datetime(self.df.index)
        last_available_date = self.df.index.max().date()
        previous_dates = sorted(pd.Series(self.df.index.date).unique(), reverse=True)
        self.latest_date = previous_dates[1] if len(previous_dates) > 1 else last_available_date
        self.yesterday_df = self.df[self.df.index.date == self.latest_date]

        if not self.yesterday_df.empty:
            self.last_close_price = self.yesterday_df.iloc[-1]["Close"]
            self.last_volume = self.yesterday_df.iloc[-1]["Volume"]
            print(f"Yesterday last close: {self.last_close_price}")

        today_df = self.df[self.df.index.date == last_available_date]
        first_close_price = today_df.iloc[0]["Close"] if not today_df.empty else None

        # ── Breakout-box check against last 20 bars of previous session ──────
        if self.current_time <= pd.to_datetime("10:15:00", format="%H:%M:%S").time():
            self.last_20_high = np.max(self.yesterday_df["High"].values[-20:])
            self.last_20_low = np.min(self.yesterday_df["Low"].values[-20:])
            current_close = self.df["Close"].iloc[-1]
            self.bb = int(
                (first_close_price > self.last_20_high)
                or (first_close_price < self.last_20_low)
                or (current_close > self.last_20_high)
                or (current_close < self.last_20_low)
            )
        else:
            self.bb = 1
        print(f"Breakout-box status: {self.bb}")

        # ── Initialise position-tracking columns ─────────────────────────────
        self.df["positions"] = 0
        self.df["SL_triggered"] = 0
        self.df["TP_triggered"] = 0
        self.df["SL_value"] = np.nan
        self.df["TP_value"] = np.nan
        self.df["price_difference"] = np.nan
        self.df["entry_price"] = None
        self.df["ReverseTriggered"] = 0

        self.currentposition = 0
        self.sl_value = np.nan
        self.tp_value = np.nan

        # ── S/R and ghost-level signals ───────────────────────────────────────
        self.df = calculate_pivots_and_ghost_levels(self.df)
        self.df = calculate_support_resistance_positions(self.df)

        # Relative distance from S/R levels (% of S-R range)
        self.df["res_sup"] = (
            (self.df["Resistance"] - self.df["Close"])
            / abs(self.df["Support"] - self.df["Resistance"])
            * 100
        )
        self.df["sup_res"] = (
            (self.df["Close"] - self.df["Support"])
            / abs(self.df["Support"] - self.df["Resistance"])
            * 100
        )
        self.res_sup = self.df["res_sup"].iloc[-1]
        self.sup_res = self.df["sup_res"].iloc[-1]
        print(f"Distance to Support (%): {self.sup_res:.2f}")
        print(f"Distance to Resistance (%): {self.res_sup:.2f}")

        self.df = atr_exhaustion_vectorized(self.df, atr_multiple=2, latch_bars=4)
        self.exhaus = self.df["atr_exhaustion_signal"].iloc[-1]
        self.latsig = self.df["latched_signal"].iloc[-1]
        self.close = self.df["Close"].iloc[-1]

        # ── Bollinger Bands ───────────────────────────────────────────────────
        self.df["moving_average"] = self.df["Close"].rolling(15).mean()
        self.df["moving_std_dev"] = self.df["Close"].rolling(15).std()
        self.df["upper_band"] = self.df["moving_average"] + 2 * self.df["moving_std_dev"]
        self.df["lower_band"] = self.df["moving_average"] - 2 * self.df["moving_std_dev"]

        # Additional MAs for multi-timeframe context
        self.df["moving_average0"] = self.df["Close"].rolling(4).mean()
        self.df["moving_average1"] = self.df["Close"].rolling(10).mean()
        self.df["moving_average2"] = self.df["Close"].rolling(20).mean()
        self.df["moving_average3"] = self.df["Close"].rolling(40).mean()
        self.df["moving_average50"] = self.df["Close"].rolling(50).mean()

        self.upper = self.df["upper_band"].iloc[-1]
        self.lower = self.df["lower_band"].iloc[-1]
        self.median = self.df["moving_average"].iloc[-1]
        self.median0 = self.df["moving_average0"].iloc[-1]
        self.median1 = self.df["moving_average1"].iloc[-1]
        self.median2 = self.df["moving_average2"].iloc[-1]
        self.median3 = self.df["moving_average3"].iloc[-1]

        # ── Daily pivot levels ────────────────────────────────────────────────
        self.df["Pivot"] = Strategy.piv.get(self.symbol, 0)
        self.df["R1"] = Strategy.r1.get(self.symbol, 0)
        self.df["S1"] = Strategy.s1.get(self.symbol, 0)
        self.df["R2"] = Strategy.r2.get(self.symbol, 0)
        self.df["S2"] = Strategy.s2.get(self.symbol, 0)

        buy_signal = (self.df["Close"] > self.df["Pivot"]) & (self.df["Close"] < self.df["R1"])
        sell_signal = (self.df["Close"] < self.df["Pivot"]) & (self.df["Close"] > self.df["S1"])
        self.df["Piv_Signal"] = np.select([buy_signal, sell_signal], [1, -1], default=0)

        self.piv = self.df["Pivot"].iloc[-1]
        self.r1 = self.df["R1"].iloc[-1]
        self.r2 = self.df["R2"].iloc[-1]
        self.s1 = self.df["S1"].iloc[-1]
        self.s2 = self.df["S2"].iloc[-1]
        self.psig = self.df["Piv_Signal"].iloc[-1]
        self.gp = self.df["GPosition"].iloc[-1]
        self.pp = self.df["SRPosition"].iloc[-1]

        self.vol = self.df["Volume"].iloc[-1]
        self.rs = self.df["Resistance"].iloc[-1]
        self.sp = self.df["Support"].iloc[-1]
        self.sm1 = self.df["smsignal"].iloc[-1]
        self.sm3 = self.df["3sm"].iloc[-1]
        self.hp = self.df["High_Pivot"].iloc[-1]
        self.lp = self.df["Low_Pivot"].iloc[-1]
        self.atr = self.df["ATR"].iloc[-1]

        # ── Sentiment guard — read negative-news CSV ──────────────────────────
        dfneg = pd.read_csv("negative_newsin.csv")
        if not dfneg.empty:
            self.neg = 1
            dfneg["Published Time (IST)"] = pd.to_datetime(dfneg["Published Time (IST)"])
            df_sorted = dfneg.sort_values(by="Published Time (IST)", ascending=False)
            latest_headline = df_sorted.iloc[0]["Headline"]
            self.score = df_sorted.iloc[0]["Sentiment Score"]
            print(f"Latest Headline & Score: {latest_headline}, {self.score}")
        else:
            self.neg = 0
            self.score = 0

        # ── Snapshot row → accumulate in daily CSV ────────────────────────────
        self.newdata = {
            "Symbol": [self.symbol],
            "Date": [self.current_date],
            "CurrentTime": [self.current_time],
            "Gpos": [self.gp],
            "Ppos": [self.pp],
            "res_sup": [self.res_sup],
            "sup_res": [self.sup_res],
            "upper": [self.upper],
            "lower": [self.lower],
            "median": [self.median],
            "RSI": [self.rsi],
            "VMA": [self.vma],
            "macd": [self.macd],
            "macd_s": [self.macd_s],
            "macd_d": [self.macd_d],
            "adx": [self.adx],
            "sutrend": [self.sutrend],
            "su_dir": [self.sdir],
            "MAC": [self.mac],
            "SMSignal": [self.sm1],
            "CSM": [self.csm],
            "3SMSignal": [self.sm3],
            "Piv": [self.piv],
            "S1": [self.s1],
            "S2": [self.s2],
            "R1": [self.r1],
            "R2": [self.r2],
            "PSIG": [self.psig],
            "Exhau": [self.exhaus],
            "latsig": [self.latsig],
            "ATR": [self.atr],
            "NEG": [self.neg],
            "Shoot": [self.shoot],
            "Hang": [self.hang],
            "HAM": [self.ham],
            "IHAM": [self.iham],
            "Score": [self.score],
            "Color": [self.cg],
            "Wick": [self.wic],
            "Close": [self.close],
            "High": [self.high],
            "Low": [self.low],
            "Open": [self.open],
            "Volume": [self.vol],
            "high_piv": [self.hp],
            "low_piv": [self.lp],
            "Supp": [self.sp],
            "Res": [self.rs],
            "PositionAction": [self.position_action],
            "CurrentPosition": [self.current_position],
        }

        self.output_df = pd.DataFrame(self.newdata)
        csv_file_path = f"live2/{self.symbol}_output_data_{self.current_date}.csv"
        try:
            self.output_df.to_csv(
                csv_file_path,
                mode="a",
                header=not pd.io.common.file_exists(csv_file_path),
                index=False,
            )
        except Exception as e:
            print(f"CSV write error: {e}")

        # ── Signal dataframe: load full day history, recompute `pos` ─────────
        self.calc_df = pd.read_csv(csv_file_path).copy()
        self.calc_df = calc(self.calc_df)

        # ── VWAP on current Ppos group ────────────────────────────────────────
        self.dd = get_recent_ppos_group(self.calc_df)
        self.dd = trend_average_and_direction_dynamic(self.dd, n=4)
        self.ma = self.dd["trend"].iloc[-1]
        self.calc_df.loc[self.calc_df.index[-1], "MA"] = self.ma

        self.dd = calculate_vwap(self.dd)
        self.vwap = self.dd["VWAP"].iloc[-1]
        self.vg = self.dd["VG"].iloc[-1]
        self.calc_df.loc[self.calc_df.index[-1], "VWAP"] = self.vwap
        self.calc_df.loc[self.calc_df.index[-1], "VG"] = self.vg

        # Carry VWAP direction forward 3 bars so entries don't chase
        self.calc_df["vwap_carry"] = (
            self.calc_df["VG"].rolling(window=3, min_periods=1).max().shift(1)
        )
        self.vg = self.calc_df["vwap_carry"].iloc[-1]

        # ── Pivot proximity guards ────────────────────────────────────────────
        # Avoid entering within 0.1 % of key pivot levels
        self.nota = int(
            ((abs(self.close - self.s1) / self.s1) <= 0.001)
            or ((abs(self.close - self.piv) / self.piv) <= 0.001)
            or ((abs(self.close - self.r1) / self.r1) <= 0.001)
        )

        self.rrange = self.r2 - self.r1
        self.srange = self.s1 - self.s2
        self.r1prog = (self.close - self.r2) / self.rrange if self.rrange else 0
        self.s1prog = (self.close - self.s2) / self.srange if self.srange else 0

        # Too close to S2/S1 or R1/R2 → avoid entry
        self.nots = int(
            (self.close >= self.s2) and (self.close <= self.s1) and (self.s1prog < 0.5)
        )
        self.notb = int(
            (self.close <= self.r2) and (self.close >= self.r1) and (self.r1prog < 0.5)
        )

        self.calc_df.loc[self.calc_df.index[-1], "nota"] = self.nota
        self.calc_df.loc[self.calc_df.index[-1], "nots"] = self.nots
        self.calc_df.loc[self.calc_df.index[-1], "nob"] = self.notb

        # Price straddles a pivot level (price range contains a pivot)
        condition = (
            (self.low < self.piv < self.high)
            or (self.low < self.s1 < self.high)
            or (self.low < self.s2 < self.high)
            or (self.low < self.r1 < self.high)
            or (self.low < self.r2 < self.high)
        )
        self.con = int(condition)
        self.calc_df.loc[self.calc_df.index[-1], "Range"] = self.con

        # ── Pre-high / pre-low flags ──────────────────────────────────────────
        self.max_high = self.dd["High"].iloc[:-1].max()
        self.min_low = self.dd["Low"].iloc[:-1].min()
        self.prelow = 1 if self.low > self.min_low else 0
        self.prehigh = -1 if self.high < self.max_high else 0

        self.calc_df.loc[self.calc_df.index[-1], "prehigh"] = self.prehigh
        self.calc_df.loc[self.calc_df.index[-1], "prelow"] = self.prelow

        # ── First close of each Ppos group (used as reference S/R entry) ─────
        if "fclose" not in self.calc_df.columns:
            self.calc_df["fclose"] = np.nan

        self.calc_df.loc[self.calc_df["Ppos"] == 1, "fclose"] = (
            self.calc_df[self.calc_df["Ppos"] == 1]
            .groupby((self.calc_df["Ppos"] != self.calc_df["Ppos"].shift()).cumsum())["Supp"]
            .transform("first")
        )
        self.calc_df.loc[self.calc_df["Ppos"] == -1, "fclose"] = (
            self.calc_df[self.calc_df["Ppos"] == -1]
            .groupby((self.calc_df["Ppos"] != self.calc_df["Ppos"].shift()).cumsum())["Res"]
            .transform("first")
        )

        # ── Group statistics for large-move filter ────────────────────────────
        self.volm = self.dd["Volume"].iloc[:-1].mean()
        self.max_close = self.dd["Close"].iloc[:-1].max()
        self.min_close = self.dd["Close"].iloc[:-1].min()
        self.min_low = self.dd["Low"].iloc[:-1].min()
        self.max_high = self.dd["High"].iloc[:-1].max()
        self.curr_close = self.close

        # Move-range indicator: has price broken the group's high/low?
        self.mr = int(
            np.select(
                [self.curr_close > self.max_high, self.curr_close < self.min_low],
                [1, -1],
                default=0,
            )
        )
        self.imr = int(
            np.select(
                [self.curr_close > self.max_close, self.curr_close < self.min_close],
                [1, -1],
                default=0,
            )
        )
        self.calc_df.loc[self.calc_df.index[-1], "mr"] = self.mr
        self.calc_df.loc[self.calc_df.index[-1], "imr"] = self.imr

        # ── Pivot progression bands ───────────────────────────────────────────
        # For each pivot zone, compute how far price has progressed (%)
        self.df["progression_from_R1_to_R2"] = (self.df["Close"] - self.df["R1"]) / abs(self.df["R1"] - self.df["R2"]) * 100
        self.df["progression_from_S2_to_S1"] = (self.df["Close"] - self.df["S2"]) / abs(self.df["S1"] - self.df["S2"]) * 100
        self.df["progression_from_P_to_R1"] = (self.df["Close"] - self.df["Pivot"]) / abs(self.df["R1"] - self.df["Pivot"]) * 100
        self.df["progression_from_S1_to_P"] = (self.df["Close"] - self.df["S1"]) / abs(self.df["Pivot"] - self.df["S1"]) * 100
        self.df["progression_from_S1_to_S2"] = (self.df["S1"] - self.df["Close"]) / abs(self.df["S1"] - self.df["S2"]) * 100
        self.df["progression_from_R1_to_P"] = (self.df["R1"] - self.df["Close"]) / abs(self.df["Pivot"] - self.df["R1"]) * 100
        self.df["progression_from_R2_to_R1"] = (self.df["R2"] - self.df["Close"]) / abs(self.df["R1"] - self.df["R2"]) * 100
        self.df["progression_from_P_to_S1"] = (self.df["Pivot"] - self.df["Close"]) / abs(self.df["S1"] - self.df["Pivot"]) * 100

        # sixb: 'wait for buy' — price has not yet reached the next level
        self.df["sixb"] = (
            ((self.df["Close"] < self.df["R2"]) & (self.df["Close"] > self.df["R1"]) & (self.df["progression_from_R1_to_R2"] > 35))
            | ((self.df["Close"] < self.df["R1"]) & (self.df["Close"] > self.df["Pivot"]) & (self.df["progression_from_P_to_R1"] > 35))
            | ((self.df["Close"] > self.df["S1"]) & (self.df["Close"] < self.df["Pivot"]) & (self.df["progression_from_S1_to_P"] > 35))
            | ((self.df["Close"] > self.df["S2"]) & (self.df["Close"] < self.df["S1"]) & (self.df["progression_from_S2_to_S1"] > 35))
        ).astype(int)

        # sixs: 'wait for sell' — price has not yet reached the next level
        self.df["sixs"] = (
            ((self.df["Close"] > self.df["S2"]) & (self.df["Close"] < self.df["S1"]) & (self.df["progression_from_S1_to_S2"] > 50))
            | ((self.df["Close"] > self.df["S1"]) & (self.df["Close"] < self.df["Pivot"]) & (self.df["progression_from_P_to_S1"] > 50))
            | ((self.df["Close"] < self.df["R1"]) & (self.df["Close"] > self.df["Pivot"]) & (self.df["progression_from_R1_to_P"] > 50))
            | ((self.df["Close"] < self.df["R2"]) & (self.df["Close"] > self.df["R1"]) & (self.df["progression_from_R2_to_R1"] > 50))
        ).astype(int)

        self.sixs = self.df["sixs"].iloc[-1]
        self.sixb = self.df["sixb"].iloc[-1]

        self.R2toR1 = self.df["progression_from_R2_to_R1"].iloc[-1]
        self.R1toP = self.df["progression_from_R1_to_P"].iloc[-1]
        self.PtoR1 = self.df["progression_from_P_to_R1"].iloc[-1]
        self.PtoS1 = self.df["progression_from_P_to_S1"].iloc[-1]
        self.S1toP = self.df["progression_from_S1_to_P"].iloc[-1]
        self.S2toS1 = self.df["progression_from_S2_to_S1"].iloc[-1]

        for col, val in [
            ("sixs", self.sixs), ("sixb", self.sixb),
            ("R2toR1", self.R2toR1), ("R1toP", self.R1toP), ("PtoR1", self.PtoR1),
            ("PtoS1", self.PtoS1), ("S1toP", self.S1toP), ("S2toS1", self.S2toS1),
        ]:
            self.calc_df.loc[self.calc_df.index[-1], col] = val

        # ── Reversal check: close vs min-low/max-high of prior group bars ─────
        if "revcheck" not in self.calc_df.columns:
            self.calc_df["revcheck"] = np.nan

        self.calc_df.loc[self.calc_df["Ppos"] == 1, "revcheck"] = (
            self.calc_df[self.calc_df["Ppos"] == 1]
            .groupby((self.calc_df["Ppos"] != self.calc_df["Ppos"].shift()).cumsum())["Low"]
            .transform(lambda x: x.shift().min())
        )
        self.calc_df.loc[self.calc_df["Ppos"] == -1, "revcheck"] = (
            self.calc_df[self.calc_df["Ppos"] == -1]
            .groupby((self.calc_df["Ppos"] != self.calc_df["Ppos"].shift()).cumsum())["High"]
            .transform(lambda x: x.shift().max())
        )

        self.calc_df["revr"] = np.where(
            (self.calc_df["Ppos"] == 1) & (self.calc_df["Close"] < self.calc_df["revcheck"]), -1,
            np.where(
                (self.calc_df["Ppos"] == -1) & (self.calc_df["Close"] > self.calc_df["revcheck"]), 1, 0
            ),
        )

        if "revrs" not in self.calc_df.columns:
            self.calc_df["revrs"] = 0
        self.calc_df.loc[self.calc_df.index[-1], "revrs"] = self.calc_df["revr"].iloc[-1]
        self.revr = self.calc_df["revr"].iloc[-1]

        last_two_rever = self.calc_df["revrs"].iloc[-2:]
        if (last_two_rever == 1).all():
            self.revr = 1
        elif (last_two_rever == -1).all():
            self.revr = -1
        else:
            self.revr = 0

        self.ctime = pd.to_datetime(self.calc_df["CurrentTime"].iloc[-1], format="%H:%M:%S").time()
        self.compt = pd.to_datetime("09:45:00", format="%H:%M:%S").time()

        # ── Candle-pattern quality filter (avoid ambiguous candles) ──────────
        threshold = 0.10
        body = (self.calc_df["Close"] - self.calc_df["Open"]).abs()
        total_range = self.calc_df["High"] - self.calc_df["Low"]
        upper_wick = self.calc_df["High"] - self.calc_df[["Open", "Close"]].max(axis=1)
        lower_wick = self.calc_df[["Open", "Close"]].min(axis=1) - self.calc_df["Low"]

        self.calc_df["Doji"] = ((body / total_range < 0.1) & (total_range > 0)).astype(int)
        self.calc_df["LongLeggedDoji"] = (
            (body / total_range < 0.1)
            & (upper_wick / total_range > 0.3)
            & (lower_wick / total_range > 0.3)
        ).astype(int)
        self.calc_df["SpinningTop"] = (
            (body / total_range < 0.3)
            & (upper_wick / total_range > 0.3)
            & (lower_wick / total_range > 0.3)
            & (body / total_range > 0.1)
        ).astype(int)
        self.calc_df["InsideBar"] = (
            (self.calc_df["High"] < self.calc_df["High"].shift(1))
            & (self.calc_df["Low"] > self.calc_df["Low"].shift(1))
        ).astype(int)
        self.calc_df["Hammer"] = (
            (body / total_range < 0.3)
            & (lower_wick / body > 2.0)
            & (upper_wick / total_range < 0.3)
        ).astype(int)
        self.calc_df["InvertedHammer"] = (
            (body / total_range < 0.3)
            & (upper_wick / body > 2.0)
            & (lower_wick / total_range < 0.3)
        ).astype(int)

        # AvoidCandle = any ambiguous pattern present
        self.calc_df["AvoidCandle"] = (
            self.calc_df[["Doji", "LongLeggedDoji", "SpinningTop", "InsideBar", "InvertedHammer"]].sum(axis=1) > 0
        ).astype(int)
        self.avoid = self.calc_df["AvoidCandle"].iloc[-1]
        self.doj = self.calc_df["Doji"].iloc[-1]

        # ── Higher-high / lower-low vs prior bar ─────────────────────────────
        self.calc_df["High_GT_Prev"] = (self.calc_df["High"].iloc[-1] > self.calc_df["High"].iloc[-2]).astype(int)
        self.hh = self.calc_df["High_GT_Prev"].iloc[-1]
        self.calc_df["Low_GT_Prev"] = (self.calc_df["Low"].iloc[-1] < self.calc_df["Low"].iloc[-2]).astype(int)
        self.ll = self.calc_df["Low_GT_Prev"].iloc[-1]

        self.revcon = self.calc_df["rcond"].iloc[-1]
        self.sl = Strategy.sl.get(self.symbol, 0)
        self.tp = Strategy.tp.get(self.symbol, 0)

        # ── Large-move filter: current Ppos group from entry ──────────────────
        self.calc_df = self.calc_df.sort_values(by=["Date", "CurrentTime"]).reset_index(drop=True)

        df_valid = self.calc_df.groupby(["Ppos", "fclose"], sort=False)

        earliest_group_key = None
        earliest_index = -1
        for key, group in df_valid:
            first_row_index = group.index[0]
            if first_row_index > earliest_index:
                earliest_index = first_row_index
                earliest_group_key = key

        if earliest_group_key is not None:
            first_group_df = df_valid.get_group(earliest_group_key)
            if not first_group_df.empty:
                firstopen = first_group_df["Open"].iloc[0]
                firstlow = first_group_df["Low"].iloc[0]
                firsthigh = first_group_df["High"].iloc[0]
                lastclose = first_group_df["Close"].iloc[-1]

                pct_sum = ((lastclose - firstopen) / firstopen) * 100
                pct_high = ((lastclose - firsthigh) / firsthigh) * 100
                pct_low = ((lastclose - firstlow) / firstlow) * 100
                print(f"Group move — Sum: {pct_sum:.2f}%  High: {pct_high:.2f}%  Low: {pct_low:.2f}%")

                # ATR-adaptive large-move threshold
                if self.atr > 1:
                    if pct_sum > 3.18 or pct_low > 4.18:
                        self.lar = 1
                    elif pct_sum < -3.18 or pct_high < -4.18:
                        self.lar = -1
                    else:
                        self.lar = 0
                else:
                    if pct_sum > 2.8 or pct_low > 3.8:
                        self.lar = 1
                    elif pct_sum < -2.8 or pct_high < -3.8:
                        self.lar = -1
                    else:
                        self.lar = 0

        self.calc_df.loc[self.calc_df.index[-1], "lar"] = self.lar

        # ── Gap filter ────────────────────────────────────────────────────────
        mrg_close = self.calc_df["Close"].iloc[0]
        self.gappercent = ((mrg_close - self.last_close_price) / self.last_close_price) * 100
        self.gap = 1 if self.gappercent > 1 else (-1 if self.gappercent < -1 else 0)
        print(f"Gap: {self.gap} ({self.gappercent:.2f}%)")
        self.calc_df.loc[self.calc_df.index[-1], "gap"] = self.gap

        # ── Session-to-current move filter ────────────────────────────────────
        self.mrg_open = self.calc_df["Open"].iloc[-1]
        self.maxhigh = self.calc_df["High"].max()
        self.minlow = self.calc_df["Low"].min()
        self.cur_close = self.calc_df["Close"].iloc[-1]

        self.mrntocur = ((self.cur_close - self.mrg_open) / self.mrg_open) * 100
        self.moveshigh = ((self.cur_close - self.maxhigh) / self.maxhigh) * 100
        self.moveslow = ((self.cur_close - self.minlow) / self.minlow) * 100

        if self.atr > 1:
            if self.mrntocur > 3.6 or self.moveslow > 3.6:
                self.cur = 1
            elif self.mrntocur < -3.6 or self.moveshigh < -3.6:
                self.cur = -1
            else:
                self.cur = 0
        else:
            if self.mrntocur > 3.5 or self.moveslow > 3.5:
                self.cur = 1
            elif self.mrntocur < -3.5 or self.moveshigh < -3.5:
                self.cur = -1
            else:
                self.cur = 0

        self.calc_df.loc[self.calc_df.index[-1], "cur"] = self.cur

        # ── Single-bar move filter ────────────────────────────────────────────
        last_open = self.calc_df["Open"].iloc[-1]
        last_close = self.calc_df["Close"].iloc[-1]
        pct_last = ((last_close - last_open) / last_open) * 100

        if self.atr > 1:
            self.lr = 1 if pct_last > 1 else (-1 if pct_last < -1 else 0)
        else:
            self.lr = 1 if pct_last > 0.8 else (-1 if pct_last < -0.8 else 0)
        self.calc_df.loc[self.calc_df.index[-1], "lr"] = self.lr

        # ── Pivot touch tracker ───────────────────────────────────────────────
        # Track whether price has touched each pivot level (latched, carry-forward)
        buffer = self.calc_df["Close"] * 0.002

        for col, level in [
            ("touched_R1", "R1"), ("touched_P", "Piv"), ("touched_S1", "S1"),
            ("touched_S2", "S2"), ("touched_R2", "R2"),
        ]:
            self.calc_df[col] = (
                (self.calc_df["High"] + buffer >= self.calc_df[level])
                & (self.calc_df["Low"] - buffer <= self.calc_df[level])
            ).astype(int)
            self.calc_df[col] = self.calc_df[col].replace(0, np.nan).ffill().fillna(0).astype(int)

        # Classify current close into a pivot zone
        ranges = [
            (self.calc_df["Close"] > self.calc_df["R2"], "AboveR2"),
            ((self.calc_df["Close"] >= self.calc_df["R1"]) & (self.calc_df["Close"] < self.calc_df["R2"]), "R2toR1"),
            ((self.calc_df["Close"] >= self.calc_df["Piv"]) & (self.calc_df["Close"] < self.calc_df["R1"]), "R1toP"),
            ((self.calc_df["Close"] >= self.calc_df["S1"]) & (self.calc_df["Close"] < self.calc_df["Piv"]), "PtoS1"),
            ((self.calc_df["Close"] >= self.calc_df["S2"]) & (self.calc_df["Close"] < self.calc_df["S1"]), "S1toS2"),
            (self.calc_df["Close"] < self.calc_df["S2"], "BelowS2"),
        ]
        conditions, choices = zip(*ranges)
        self.calc_df["close_range"] = np.array(np.select(conditions, choices, default=None), dtype=object)

        # Valid-sell: confirm price has touched the level it's retreating from
        self.calc_df["vsell"] = np.where(
            (
                ((self.calc_df["close_range"] != "R1toP") | ((self.calc_df["close_range"] == "R1toP") & (self.calc_df["touched_R1"] == 1)))
                & ((self.calc_df["close_range"] != "R2toR1") | ((self.calc_df["close_range"] == "R2toR1") & (self.calc_df["touched_R2"] == 1)))
                & ((self.calc_df["close_range"] != "PtoS1") | ((self.calc_df["close_range"] == "PtoS1") & (self.calc_df["touched_P"] == 1)))
                & ((self.calc_df["close_range"] != "S1toS2") | ((self.calc_df["close_range"] == "S1toS2") & (self.calc_df["touched_S1"] == 1)))
            ),
            -1, 0,
        )

        # Valid-buy: confirm price has touched the support it's bouncing from
        self.calc_df["vbuy"] = np.where(
            (
                ((self.calc_df["close_range"] != "PtoS1") | ((self.calc_df["close_range"] == "PtoS1") & (self.calc_df["touched_S1"] == 1)))
                & ((self.calc_df["close_range"] != "S1toS2") | ((self.calc_df["close_range"] == "S1toS2") & (self.calc_df["touched_S2"] == 1)))
                & ((self.calc_df["close_range"] != "R1toP") | ((self.calc_df["close_range"] == "R1toP") & (self.calc_df["touched_P"] == 1)))
                & ((self.calc_df["close_range"] != "R2toR1") | ((self.calc_df["close_range"] == "R2toR1") & (self.calc_df["touched_R1"] == 1)))
            ),
            1, 0,
        )

        self.vbuy = self.calc_df["vbuy"].iloc[-1]
        self.vsell = self.calc_df["vsell"].iloc[-1]

        # ── Bollinger squeeze guard ───────────────────────────────────────────
        if "squeeze" not in self.calc_df.columns:
            self.calc_df["squeeze"] = 0

        self.notrade = 0
        if abs(self.upper - self.lower) / self.lower <= 0.006:
            self.notrade = 1
            self.calc_df.loc[self.calc_df.index[-1], "squeeze"] = 1

        self.calc_df["squeeze_carry"] = (
            self.calc_df["squeeze"].rolling(window=2, min_periods=1).max().shift(1)
        )
        self.squeeze = self.calc_df["squeeze_carry"].iloc[-1]

        # MA-proximity no-trade zone (price hugging median)
        thres = 0.001
        self.calc_df["Thres"] = (
            (self.calc_df["High"] <= self.calc_df["median"] * (1 + thres))
            & (self.calc_df["Low"] >= self.calc_df["median"] * (1 - thres))
            & (self.calc_df["Close"] <= self.calc_df["median"] * (1 + thres))
            & (self.calc_df["Close"] >= self.calc_df["median"] * (1 - thres))
        ).astype(int)
        self.notrade2 = self.calc_df["Thres"].iloc[-1]

        # ── Oscillation counter (need ≥2 GPos / Ppos transitions before entry) ─
        def get_groups(series):
            return (series != series.shift()).cumsum()

        g1 = self.calc_df.groupby(get_groups(self.calc_df["Gpos"]))["Gpos"].first()
        g2 = self.calc_df.groupby(get_groups(self.calc_df["Ppos"]))["Ppos"].first()

        self.flag = int(
            ((g1 == 1).sum() >= 2 and (g2 == 1).sum() >= 2)
            or ((g1 == -1).sum() >= 2 and (g2 == -1).sum() >= 2)
        )

        # ── Lower-low / higher-high pivot structure ───────────────────────────
        # not_buy=1 means the latest swing low is lower than a prior one → bearish structure
        last4_raw = self.calc_df["low_piv"][-4:]
        last4 = [v for v in last4_raw if pd.notna(v)]
        self.not_buy = int(len(last4) >= 2 and any(last4[-1] < x for x in last4[:-1]))

        last4_raw = self.calc_df["high_piv"][-4:]
        last4 = [v for v in last4_raw if pd.notna(v)]
        self.not_sell = int(len(last4) >= 2 and any(last4[-1] > x for x in last4[:-1]))

        self.calc_df.to_csv(csv_file_path, index=False)

        # ── Pivot-level revisit check ─────────────────────────────────────────
        # Confirms whether the current Ppos group's reference level has moved
        # in the expected direction vs the previous group
        self.df_valid = self.calc_df[["Ppos", "fclose"]]
        self.df_unique = self.df_valid.drop_duplicates(subset=["Ppos", "fclose"]).dropna(subset=["fclose"])
        self.df_unique["prev_fclose_same_pos"] = self.df_unique.groupby("Ppos")["fclose"].shift(1)
        self.df_unique["chec"] = np.select(
            [
                (self.df_unique["Ppos"] == -1) & (self.df_unique["fclose"] > self.df_unique["prev_fclose_same_pos"]),
                (self.df_unique["Ppos"] == 1) & (self.df_unique["fclose"] < self.df_unique["prev_fclose_same_pos"]),
            ],
            [1, -1],
            default=0,
        )
        neg_df = self.df_unique[self.df_unique["Ppos"] == -1]
        pos_df = self.df_unique[self.df_unique["Ppos"] == 1]
        self.checn = neg_df["chec"].iloc[-1] if len(neg_df) > 0 else 0
        self.checp = pos_df["chec"].iloc[-1] if len(pos_df) > 0 else 0

        # ── Final state reads ─────────────────────────────────────────────────
        self.var = Strategy.symb.get(self.symbol, 0)
        self.save_position = self.has_saved_positions()
        self.current_hour = self.df.index[-1].hour
        self.current_minute = self.df.index[-1].minute

        # Time-of-day trade direction bias (after 14:00 only follow prevailing trend)
        if dtime(self.current_hour, self.current_minute) >= dtime(14, 0) and self.mrntocur > 0:
            self.decb, self.decs = 1, 0
        elif dtime(self.current_hour, self.current_minute) >= dtime(14, 0) and self.mrntocur < 0:
            self.decb, self.decs = 0, -1
        else:
            self.decb, self.decs = 1, -1

        # ── Diagnostic condition logging ──────────────────────────────────────
        buy_conditions = {
            "sm": self.sm1 == 1,
            "preclose": self.preclose == 1,
            "PP": self.pp == 1,
            "vg": self.vols == 1,
            "Avoid": self.avoid != 1,
            "SupportNot502": not self.sup_res > 50,
            "var": self.var != 1,
            "current_position": self.save_position == 0,
            "cg": self.cg != -1,
        }
        failed_buy = [k for k, v in buy_conditions.items() if not v]
        if failed_buy:
            print(f"Failed buy conditions: {failed_buy}")

        sell_conditions = {
            "con": self.con == 0,
            "not_sell": self.not_sell == 0,
            "bb": self.bb == 1,
            "notrade": self.notrade != 1,
            "ResistanceNot80": not self.res_sup > 80,
            "ham": self.ham != 1,
            "iham": self.iham != 1,
            "close_check": self.close < self.piv,
            "low_check": not (self.low <= self.s2),
            "doj": self.doj != 1,
            "var": self.var != 1,
            "current_position": self.save_position == 0,
            "gp": self.gp == -1,
            "pp": self.pp == -1,
            "cg": self.cg != 1,
        }
        failed_sell = [k for k, v in sell_conditions.items() if not v]
        if failed_sell:
            print(f"Failed sell conditions: {failed_sell}")

    # ── Signal generation ─────────────────────────────────────────────────────

    def generate_signals2(self):
        """
        Evaluate entry and exit conditions and set self.new_signal:
          +1  → place a BUY  order
           0  → flatten (SELL existing long)
          None → no action

        Entry conditions (long, before 10:00 IST):
          Volume above 20-bar average, close above 50 MA, MA slope up,
          MA cross confirmed, SR position bullish, no existing position,
          no avoid-candle, SM signal bullish, candle bullish, above support.

        Exit conditions (long):
          SR position flips bearish, close drops below 50 MA,
          or close falls below support.
        """
        current_date = datetime.now()
        self.current_date = self.df.index[-1].date()
        self.current_time = self.df.index[-1].time()
        self.current_hour = self.df.index[-1].hour
        self.current_minute = self.df.index[-1].minute

        self.var = Strategy.symb.get(self.symbol, 0)
        self.re = Strategy.last_res.get(self.symbol, 0)
        self.su = Strategy.last_sup.get(self.symbol, 0)
        self.rtim = pd.to_datetime(Strategy.rtime.get(self.symbol, "00:00:00"), format="%H:%M:%S").time()

        self.current_position = self.load_position_pickle()
        self.save_position = self.has_saved_positions()
        self.pnl = self.load_pnl_pickle()
        self.close2 = self.load_close_pickle()

        current_hour = self.current_hour
        current_minute = self.current_minute

        # ── Long entry ────────────────────────────────────────────────────────
        if (
            self.vols == 1
            and self.pp == 1
            and self.var != 1
            and self.preclose == 1
            and self.avoid != 1
            and self.sm1 == 1
            and self.current_position == 0
            and self.cg == 1
            and self.sup_res > 0
            and dtime(current_hour, current_minute) >= dtime(4, 31)
            and dtime(current_hour, current_minute) < dtime(10, 0)
        ):
            self.new_signal = 1
            self.sign = "BUY"
            Strategy.symb[self.symbol] = 1
            Strategy.rtime[self.symbol] = self.ctime
            Strategy.en2 = 1
            Strategy.tp[self.symbol] = (1 + 0.004) * self.close
            Strategy.sl[self.symbol] = (1 - 0.001) * self.sp
            Strategy.entry_time[self.symbol] = current_date + timedelta(minutes=60)
            print(f"BUY signal generated | Close: {self.close}")

        # ── Long exit ─────────────────────────────────────────────────────────
        if self.current_position == 1 and (
            self.pp == -1
            or self.close < self.sma50
            or self.close < self.sp
        ):
            self.new_signal = 0
            self.sign = "SELL"
            print("SELL signal — long exit condition met.")
            
        
        if (self.current_position == 1 and datetime.now() >= Strategy.entry_time[self.symbol] )  :
          self.new_signal = 0
          self.sign='SELL'
          #self.qty = self.position_quantity

          print(f"timeout using Manual Close ")

          
        if (self.current_position == -1  and datetime.now() >= Strategy.entry_time[self.symbol] ):
           self.new_signal = 0
           self.sign='BUY'
           #self.qty = self.position_quantity
           print(f"timeout using Manual Close ")

               
        if (self.current_position == 1  and (self.current_hour == 15 and self.current_minute >= 11) ) \
                or (self.current_position == 1 and self.pp==-1 and self.gp == -1 and Strategy.en2 ==1 ) :
          self.new_signal = 0
          self.sign='SELL'
          #self.qty = self.position_quantity
          print(f"New sell signal with existing buy position or timeout : {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
          
        if (self.current_position == -1  and (self.current_hour == 15 and self.current_minute >= 11) ) \
                or (self.current_position == -1 and self.pp==1 and self.gp == 1 and Strategy.en2 ==1 ) :
           self.new_signal = 0
           self.sign='BUY'
           #self.qty = self.position_quantity
           print(f"New buy signal with existing sell position or timeout : {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
          

        if ((self.current_position == 1 and self.close > self.tp and not self.close < self.sl and self.tp !=0 and self.sl !=0)  ) : 
          self.new_signal = 0
          self.sign='SELL'
          #self.qty = self.position_quantity
          print(f"New sell signal with existing buy position for tp: {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
  
        
        if ((self.current_position == 1 and self.close < self.sl and not self.close > self.tp and self.tp !=0 and self.sl !=0) ): 
          self.new_signal = 0
          self.sign='SELL'
          #self.qty = self.position_quantity
          print(f"New sell signal with existing buy position for sl: {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
     
        if ((self.current_position == -1 and self.close < self.tp and not self.close > self.sl and self.tp !=0 and self.sl !=0)  ) : 
          self.new_signal = 0
          self.sign='BUY'
          #self.qty = self.position_quantity
          print(f"New buy signal with existing sell position for tp: {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
  
        
        if ((self.current_position == -1 and self.close > self.sl and not self.close < self.tp and self.tp !=0 and self.sl !=0)   ): 
          self.new_signal = 0
          self.sign='BUY'
          #self.qty = self.position_quantity
          print(f"New buy signal with existing sell position for sl: {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")

   


    # ── Order placement ───────────────────────────────────────────────────────

    def place_order(self):
        """
        Place a MARKET order via KiteConnect when self.new_signal differs from
        the current persisted position.  Handles both flattening an existing
        position (uses actual broker quantity) and opening a new one (uses the
        budget-derived quantity from find_quantity).
        """
        if self.new_signal is None or self.new_signal == self.current_position:
            print("No order needed.")
            return

        self.order = self.sign

        if self.current_position in (1, -1):
            # Flatten existing position using the actual on-book quantity
            self.get_position()
            if self.order == "BUY":
                trans_type = self.kite.TRANSACTION_TYPE_BUY
                self.qty = abs(int(self.position_quantity))
            elif self.order == "SELL":
                trans_type = self.kite.TRANSACTION_TYPE_SELL
                self.qty = abs(int(self.position_quantity))
            else:
                trans_type = 0
            self.save_position_pickle(0)
        else:
            # Open new position using budget-derived quantity
            self.find_quantity()
            if self.order == "BUY":
                trans_type = self.kite.TRANSACTION_TYPE_BUY
                self.qty = abs(int(self.buy_quantity))
                self.save_position_pickle(1)
            elif self.order == "SELL":
                trans_type = self.kite.TRANSACTION_TYPE_SELL
                self.qty = abs(int(self.sell_quantity))
                self.save_position_pickle(-1)
            else:
                trans_type = 0

        print(f"Placing order: {self.order}  qty={self.qty}  signal={self.new_signal}")

        try:
            order_id = self.kite.place_order(
                tradingsymbol=self.symbol,
                exchange=self.kite.EXCHANGE_NSE,
                transaction_type=trans_type,
                quantity=self.qty,
                variety=self.kite.VARIETY_REGULAR,
                order_type="MARKET",
                product=self.kite.PRODUCT_CNC,
                validity=self.kite.VALIDITY_DAY,
            )
            print(f"Order placed successfully. Order ID: {order_id}")
        except Exception as e:
            print(f"Order placement failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# EMAIL NOTIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def send_email(sender_email, sender_password, receiver_email, subject, body):
    """
    Send a plain-text email via Gmail SMTP (TLS on port 587).

    Parameters
    ----------
    sender_email    : Gmail address used to send
    sender_password : Gmail app password
    receiver_email  : Recipient address
    subject         : Email subject line
    body            : Plain-text body
    """
    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        print("Email sent successfully.")
    except Exception as e:
        print(f"Email error: {e}")
    finally:
        server.quit()


# ══════════════════════════════════════════════════════════════════════════════
# MARKET CALENDAR HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def is_trading_day(check_date):
    """Return True if `check_date` is a NYSE trading day."""
    nyse = mcal.get_calendar("NYSE")
    return not nyse.valid_days(start_date=check_date, end_date=check_date).empty


def is_weekend(check_date):
    """Return True if `check_date` falls on a Saturday or Sunday."""
    return check_date.weekday() >= 5


# ══════════════════════════════════════════════════════════════════════════════
# MAIN SCHEDULER TASK
# ══════════════════════════════════════════════════════════════════════════════

# Session-level globals (persist across task() invocations within the process)
last_date = None
access_token = None
kite = None


def task():
    """
    Main per-tick execution function.

    1. Load (or refresh) the Zerodha access token from access_token.csv.
    2. Snapshot current broker positions to today's pickle file.
    3. Download fresh 1-hour OHLCV data for all tickers in paramSRin.csv.
    4. Wait until the next 1-minute boundary + 20 seconds (avoids partial candles).
    5. Instantiate Strategy for each ticker, triggering indicator computation
       and order placement.
    """
    global last_date, access_token, kite

    now_utc = datetime.now(pytz.utc)
    today = now_utc.strftime("%Y-%m-%d")
    now = datetime.now()

    # ── Load access token once per calendar day ───────────────────────────────
    if last_date != today or access_token is None:
        last_date = today
        try:
            with open("access_token.csv", mode="r") as file:
                reader = csv.reader(file)
                for row in reader:
                    if row:
                        access_token = row[0]
                        print(f"Access token loaded: {access_token[:8]}…")
        except FileNotFoundError:
            print("access_token.csv not found — please generate a token first.")

        api_key = os.getenv("KITE_API_KEY", "")
        kite = KiteConnect(api_key)
        kite.set_access_token(access_token)

    if access_token is None:
        print("Access token unavailable — skipping this tick.")
        return

    # ── Snapshot broker positions to pickle ───────────────────────────────────
    bb = kite.positions()
    aa = kite.trades()
    position = pd.DataFrame(bb["net"])

    today_date = datetime.today().strftime("%Y-%m-%d")
    pickle_file = f"live2/position_{today_date}.pkl"

    saved_data = {}
    pnl_data = {}
    close_data = {}

    if not position.empty:
        for _, row in position.iterrows():
            symbol = row["tradingsymbol"]
            qty = row["quantity"]
            if pd.notnull(qty) and qty != 0:
                saved_data[symbol] = 1 if qty > 0 else -1
                pnl = row.get("pnl", 0.0) or 0.0
                avg_price = row.get("average_price", 0.0) or 0.0
                pnl_data[symbol] = {"pnl": pnl}
                close_data[symbol] = {"close": avg_price}

    with open(pickle_file, "wb") as f:
        pickle.dump({"positions": saved_data, "pnl": pnl_data, "close": close_data}, f)

    print(f"Position snapshot saved → {pickle_file}")
    print(f"  Positions : {saved_data}")
    print(f"  PnL       : {pnl_data}")
    print(f"  Avg prices: {close_data}")

    # ── Load ticker universe ──────────────────────────────────────────────────
    filtered_df = pd.read_csv("paramSRin.csv")
    tics = filtered_df["ticker"].unique().tolist()

    # ── Wait for the next 1-minute candle close + 20-second buffer ───────────
    next_minute = (now.minute // 1) * 1 + 1
    if next_minute >= 60:
        next_run = now.replace(
            hour=now.hour + 1 if now.hour < 23 else 0,
            minute=0, second=20, microsecond=0,
        )
    else:
        next_run = now.replace(minute=next_minute, second=20, microsecond=0)

    if next_run <= now:
        next_run += timedelta(minutes=1)

    wait_seconds = max((next_run - now).total_seconds(), 0)
    print(f"Waiting {int(wait_seconds)}s until {next_run.strftime('%H:%M:%S')} …")
    time.sleep(wait_seconds)
    print(f"Running strategy tick at {datetime.now()}")

    # ── Download fresh data ───────────────────────────────────────────────────
    try:
        df = downloadtic(tics)
    except Exception as e:
        print(f"Data download failed: {e}")
        return

    # ── Run strategy for each instrument ─────────────────────────────────────
    for _, row in filtered_df.iterrows():
        instrument_name = row["ticker"]
        symbol = instrument_name.replace(".NS", "")
        try:
            Strategy(symbol, instrument_name, access_token, df[instrument_name])
        except Exception as e:
            print(f"Strategy error for {instrument_name}: {e}")
        print(f"Tick complete: {instrument_name}  {datetime.now().strftime('%H:%M:%S')}")
        print("─" * 80)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT — CONTINUOUS SCHEDULER
# ══════════════════════════════════════════════════════════════════════════════

# Trading window in UTC (03:00–09:59 corresponds to IST 08:30–15:29)
START_TIME = "03:00:00"
END_TIME = "09:59:00"


def schedule_task(start_time, end_time):
    """
    Execute task() if the current UTC time falls within [start_time, end_time]
    and today is not a weekend.
    """
    try:
        now_utc = datetime.now(pytz.utc)
        current_time = now_utc.time()
        start_time_c = datetime.strptime(start_time, "%H:%M:%S").time()
        end_time_c = datetime.strptime(end_time, "%H:%M:%S").time()

        if start_time_c <= current_time <= end_time_c and not is_weekend(now_utc):
            task()
    except Exception as e:
        print(f"Scheduler error: {e}")


if __name__ == "__main__":
    print("Starting algorithmic trading scheduler …")
    while True:
        schedule_task(START_TIME, END_TIME)
        time.sleep(60)