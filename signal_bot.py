"""
FAST signal bot (5-minute candles). Signal-only: it NEVER places trades.
Separate from signal_bot.py, so both can run side by side.

  python signal_fast.py --test   -> sends a test message
  python signal_fast.py          -> scans all markets once

Rules (last CLOSED 5m candle):
  BUY : close > EMA50, EMA9 crosses above EMA21, RSI 45-70
  SELL: close < EMA50, EMA9 crosses below EMA21, RSI 30-55
  Skipped when ATR is below 0.8 x its 50-bar average (dead market).
  SL = 1.0 x ATR, TP = 1.5 x ATR
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

SYMBOLS = {
    "XAUUSD": "GC=F",
    "BTCUSD": "BTC-USD",
    "GBPUSD": "GBPUSD=X",
    "EURUSD": "EURUSD=X",
    "ETHUSD": "ETH-USD",
}

INTERVAL = "5m"
PERIOD = "5d"
TREND_EMA, FAST_EMA, SLOW_EMA = 50, 9, 21
RSI_N = 14
RSI_BUY = (45, 70)
RSI_SELL = (30, 55)
ATR_N, ATR_AVG = 14, 50
MIN_ATR_RATIO = 0.8
SL_ATR, TP_ATR = 1.0, 1.5
MAX_SIGNAL_AGE_MIN = 10  # runs are 5 min apart, so each candle is alerted about once


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(df, n):
    pc = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def fmt(x):
    return f"{x:.5f}" if x < 10 else f"{x:.2f}"


def send(text):
    print(text, flush=True)
    if not TOKEN or not CHAT_ID:
        print("(Telegram secrets missing: printed only)")
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            data={"chat_id": CHAT_ID, "text": text},
            timeout=15,
        )
        if not r.ok:
            print("Telegram error:", r.text)
    except requests.RequestException as e:
        print("Telegram request failed:", e)


def evaluate(name, ticker):
    df = yf.download(ticker, period=PERIOD, interval=INTERVAL, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    if len(df) < TREND_EMA + ATR_AVG + 5:
        print(f"{name}: not enough data")
        return None

    c = df["Close"]
    trend, fast, slow = ema(c, TREND_EMA), ema(c, FAST_EMA), ema(c, SLOW_EMA)
    r, a = rsi(c, RSI_N), atr(df, ATR_N)

    # The final row is the candle still forming; -2 is the last CLOSED candle.
    close1 = float(c.iloc[-2])
    atr1 = float(a.iloc[-2])
    rsi1 = float(r.iloc[-2])
    ratio = atr1 / float(a.iloc[-2 - ATR_AVG : -1].mean())
    ts = df.index[-2]
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")

    up = close1 > float(trend.iloc[-2])
    down = close1 < float(trend.iloc[-2])
    cross_up = fast.iloc[-3] <= slow.iloc[-3] and fast.iloc[-2] > slow.iloc[-2]
    cross_down = fast.iloc[-3] >= slow.iloc[-3] and fast.iloc[-2] < slow.iloc[-2]

    print(f"{name}: trend {'UP' if up else 'DOWN' if down else 'FLAT'} | RSI {rsi1:.0f} | ATR x{ratio:.2f}")

    buy = up and cross_up and RSI_BUY[0] <= rsi1 <= RSI_BUY[1]
    sell = down and cross_down and RSI_SELL[0] <= rsi1 <= RSI_SELL[1]
    if not (buy or sell) or ratio < MIN_ATR_RATIO or atr1 <= 0:
        return None

    age_min = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
    if age_min > MAX_SIGNAL_AGE_MIN:
        print(f"{name}: setup is old ({age_min:.0f} min), skipped")
        return None

    side = "BUY" if buy else "SELL"
    sign = 1 if buy else -1
    sl = close1 - sign * SL_ATR * atr1
    tp = close1 + sign * TP_ATR * atr1
    return (
        f"FAST {side} {name} (M5)\n"
        f"Entry ~ {fmt(close1)}\n"
        f"SL {fmt(sl)} | TP {fmt(tp)}\n"
        f"RSI {rsi1:.0f} | ATR x{ratio:.2f}\n"
        f"Very short-lived signal. Check the live price and spread on your broker first."
    )


def main():
    if "--test" in sys.argv:
        send("Fast signal bot test: Telegram is working.")
        return
    for name, ticker in SYMBOLS.items():
        try:
            msg = evaluate(name, ticker)
            if msg:
                send(msg)
                time.sleep(1)
        except Exception as e:
            print(f"[{name}] Error: {e}")


if __name__ == "__main__":
    main()
