"""
Signal-only trading bot: sends BUY/SELL alerts to Telegram. It NEVER places trades.

Rules (same as SignalScanner.mq5), evaluated on the last CLOSED 15m candle:
  BUY : close > EMA200, EMA9 crosses above EMA21, RSI between 40 and 70
  SELL: close < EMA200, EMA9 crosses below EMA21, RSI between 30 and 60
  Skipped when volatility is dead (ATR < 0.8 x its 50-bar average).
  SL = 1.5 x ATR, TP = 2.25 x ATR.

Setup:
  pip install yfinance pandas requests
  export TELEGRAM_TOKEN="123456:ABC..."     (from @BotFather)
  export TELEGRAM_CHAT_ID="123456789"       (your chat id)
  python signal_bot.py --test               (sends a test message)
  python signal_bot.py                      (runs forever)
"""
import os
import sys
import time

import pandas as pd
import requests
import yfinance as yf

# Display name -> Yahoo Finance ticker. Gold uses futures (GC=F), so prices
# differ slightly from your broker's XAUUSD spot price.
SYMBOLS = {
    "XAUUSD": "GC=F",
    "BTCUSD": "BTC-USD",
    "GBPUSD": "GBPUSD=X",
    "EURUSD": "EURUSD=X",
    "ETHUSD": "ETH-USD",
}

INTERVAL = "15m"
PERIOD = "10d"
TREND_EMA, FAST_EMA, SLOW_EMA = 200, 9, 21
RSI_N = 14
RSI_BUY = (40, 70)
RSI_SELL = (30, 60)
ATR_N, ATR_AVG = 14, 50
MIN_ATR_RATIO = 0.8
SL_ATR, TP_ATR = 1.5, 2.25
POLL_SECONDS = 60
MAX_SIGNAL_AGE_MIN = 30  # ignore signals from stale bars (e.g. after weekend gaps)

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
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
        print("(Telegram not configured: printed only)")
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


def evaluate(name, df):
    """Return (bar_time, signal_or_None, status_text). Uses the last closed bar."""
    df = df.dropna(subset=["Close"]).iloc[:-1]  # drop the still-forming candle
    if len(df) < TREND_EMA + ATR_AVG:
        return None, None, "not enough data"

    c = df["Close"]
    trend, fast, slow = ema(c, TREND_EMA), ema(c, FAST_EMA), ema(c, SLOW_EMA)
    r, a = rsi(c, RSI_N), atr(df, ATR_N)

    close1 = float(c.iloc[-1])
    atr1 = float(a.iloc[-1])
    rsi1 = float(r.iloc[-1])
    ratio = atr1 / float(a.tail(ATR_AVG).mean())
    bar_time = df.index[-1]

    cross_up = fast.iloc[-2] <= slow.iloc[-2] and fast.iloc[-1] > slow.iloc[-1]
    cross_down = fast.iloc[-2] >= slow.iloc[-2] and fast.iloc[-1] < slow.iloc[-1]
    up = close1 > float(trend.iloc[-1])
    down = close1 < float(trend.iloc[-1])

    buy = up and cross_up and RSI_BUY[0] <= rsi1 <= RSI_BUY[1]
    sell = down and cross_down and RSI_SELL[0] <= rsi1 <= RSI_SELL[1]
    status = f"{name}: trend {'UP' if up else 'DOWN' if down else 'FLAT'} | RSI {rsi1:.0f} | ATR x{ratio:.2f}"

    if not (buy or sell):
        return bar_time, None, status + " | no signal"
    if ratio < MIN_ATR_RATIO:
        return bar_time, None, status + " | setup blocked: low volatility"

    side = "BUY" if buy else "SELL"
    sign = 1 if buy else -1
    sl = close1 - sign * SL_ATR * atr1
    tp = close1 + sign * TP_ATR * atr1
    msg = (
        f"{side} {name} M15\n"
        f"Entry ~ {fmt(close1)}\n"
        f"SL {fmt(sl)} | TP {fmt(tp)}\n"
        f"RSI {rsi1:.0f} | ATR x{ratio:.2f}\n"
        f"Price is from Yahoo (may differ from your broker). Check before trading."
    )
    return bar_time, msg, status + f" | {side} signal"


def run_once():
    """One scan of all symbols, then exit. Used by the scheduled GitHub run."""
    for name, ticker in SYMBOLS.items():
        try:
            df = yf.Ticker(ticker).history(
                period=PERIOD, interval=INTERVAL, auto_adjust=False
            )
            bar_time, msg, status = evaluate(name, df)
        except Exception as e:
            print(f"{name}: data error: {e}")
            continue
        print(status, flush=True)
        if msg and bar_time is not None:
            age_min = (pd.Timestamp.now(tz=bar_time.tzinfo) - bar_time).total_seconds() / 60
            if age_min <= 29:  # runs are 15 min apart, so each bar is alerted about once
                send(msg)


def main():
    if "--test" in sys.argv:
        send("Signal bot test: Telegram is working.")
        return
    if "--once" in sys.argv:
        run_once()
        return

    last_bar = {}
    print("Signal bot running. Ctrl+C to stop.")
    while True:
        for name, ticker in SYMBOLS.items():
            try:
                df = yf.Ticker(ticker).history(
                    period=PERIOD, interval=INTERVAL, auto_adjust=False
                )
                bar_time, msg, status = evaluate(name, df)
            except Exception as e:  # network/data hiccup: try again next loop
                print(f"{name}: data error: {e}")
                continue

            if bar_time is None or last_bar.get(name) == bar_time:
                continue
            first_pass = name not in last_bar
            last_bar[name] = bar_time
            print(status, flush=True)

            if msg:
                age_min = (pd.Timestamp.now(tz=bar_time.tzinfo) - bar_time).total_seconds() / 60
                if age_min <= MAX_SIGNAL_AGE_MIN + 15:
                    send(msg)
                elif first_pass:
                    print(f"{name}: skipped stale signal on startup")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
