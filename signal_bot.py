"""
Signal-only bot (no trading). Sends BUY/SELL alerts to Telegram.
Works with the existing GitHub workflow (signals.yml):
  python signal_bot.py --test   -> sends a test message
  python signal_bot.py --once   -> scans all markets once (also the default)

Rules (last CLOSED 15m candle):
  BUY : EMA50 > EMA200, RSI crosses up through 42, ADX >= 23
  SELL: EMA50 < EMA200, RSI crosses down through 58, ADX >= 23
  SL = 1.5 x ATR, TP = 3.0 x ATR (1:2)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# Secrets (the old name TELEGRAM_BOT_TOKEN also works)
TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()  # optional

YF_SYMBOLS = {
    "XAUUSD": "GC=F",
    "BTCUSD": "BTC-USD",
    "GBPUSD": "GBPUSD=X",
    "EURUSD": "EURUSD=X",
    "ETHUSD": "ETH-USD",
}

TD_SYMBOLS = {
    "XAUUSD": "XAU/USD",
    "BTCUSD": "BTC/USD",
    "GBPUSD": "GBP/USD",
    "EURUSD": "EUR/USD",
    "ETHUSD": "ETH/USD",
}

TIMEFRAME = "15m"
TD_INTERVAL = "15min"
LOOKBACK = "15d"
MIN_ADX = 23.0
ATR_SL_MULT = 1.5
ATR_TP_MULT = 3.0  # 1 : 2 risk-to-reward
MAX_SIGNAL_AGE_MIN = 29  # runs are 15 min apart, so each candle is alerted about once


def fetch_from_twelvedata(pair: str):
    symbol = TD_SYMBOLS.get(pair)
    if not TWELVEDATA_API_KEY or not symbol:
        return None
    params = {
        "symbol": symbol,
        "interval": TD_INTERVAL,
        "outputsize": 260,
        "timezone": "UTC",
        "apikey": TWELVEDATA_API_KEY,
    }
    resp = requests.get("https://api.twelvedata.com/time_series", params=params, timeout=15)
    resp.raise_for_status()
    values = resp.json().get("values")
    if not values:
        return None
    df = pd.DataFrame(values)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize("UTC")
    df = df.sort_values("datetime").set_index("datetime")
    for col in ("Open", "High", "Low", "Close"):
        df[col] = pd.to_numeric(df[col.lower()], errors="coerce")
    return df[["Open", "High", "Low", "Close"]].dropna()


def fetch_ohlcv(pair: str) -> pd.DataFrame:
    if TWELVEDATA_API_KEY:
        try:
            td_df = fetch_from_twelvedata(pair)
            if td_df is not None and len(td_df) >= 215:
                return td_df
        except Exception as exc:
            print(f"[{pair}] TwelveData failed, using Yahoo: {exc}")
    df = yf.download(YF_SYMBOLS[pair], period=LOOKBACK, interval=TIMEFRAME, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close"]].dropna()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA_200"] = out["Close"].ewm(span=200, adjust=False).mean()

    delta = out["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))

    high, low = out["High"], out["Low"]
    prev_close = out["Close"].shift()
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = out["ATR"].replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    minus_di = 100 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).abs()
    out["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    return out


def evaluate_pair(pair: str):
    df = fetch_ohlcv(pair)
    if df.empty or len(df) < 215:
        print(f"{pair}: not enough data")
        return None

    df = add_indicators(df)
    prev = df.iloc[-3]
    curr = df.iloc[-2]  # last CLOSED candle (the final row is still forming)
    candle_ts = df.index[-2]
    if candle_ts.tzinfo is None:
        candle_ts = candle_ts.tz_localize("UTC")

    close = float(curr["Close"])
    ema50, ema200 = float(curr["EMA_50"]), float(curr["EMA_200"])
    rsi_prev, rsi_curr = float(prev["RSI"]), float(curr["RSI"])
    atr, adx = float(curr["ATR"]), float(curr["ADX"])

    if any(np.isnan(x) for x in (close, ema50, ema200, rsi_prev, rsi_curr, atr, adx)):
        print(f"{pair}: indicator data incomplete")
        return None

    trend = "UP" if ema50 > ema200 else "DOWN"
    print(f"{pair}: trend {trend} | RSI {rsi_curr:.0f} | ADX {adx:.0f}")

    if atr <= 0 or adx < MIN_ADX:
        return None

    decimals = 2 if pair in ("XAUUSD", "BTCUSD", "ETHUSD") else 5
    signal = None
    if ema50 > ema200 and rsi_prev < 42 and rsi_curr >= 42:
        signal = "BUY"
        sl = close - ATR_SL_MULT * atr
        tp = close + ATR_TP_MULT * atr
    elif ema50 < ema200 and rsi_prev > 58 and rsi_curr <= 58:
        signal = "SELL"
        sl = close + ATR_SL_MULT * atr
        tp = close - ATR_TP_MULT * atr
    if not signal:
        return None

    age_min = (pd.Timestamp.now(tz="UTC") - candle_ts).total_seconds() / 60
    if age_min > MAX_SIGNAL_AGE_MIN:
        print(f"{pair}: {signal} setup is old ({age_min:.0f} min), skipped")
        return None

    risk, reward = abs(close - sl), abs(tp - close)
    return {
        "pair": pair,
        "signal": signal,
        "entry": round(close, decimals),
        "sl": round(sl, decimals),
        "tp": round(tp, decimals),
        "rr": round(reward / risk, 2) if risk > 0 else 0.0,
        "rsi": round(rsi_curr, 1),
        "adx": round(adx, 1),
        "candle_time": str(candle_ts),
    }


def send_text(text: str, markdown: bool = False) -> None:
    print(text, flush=True)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("(Telegram secrets missing: printed only)")
        return
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text}
    if markdown:
        payload["parse_mode"] = "Markdown"
    r = requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        json=payload,
        timeout=15,
    )
    if not r.ok:
        print("Telegram error:", r.text)


def send_alert(s: dict) -> None:
    badge = "🟢" if s["signal"] == "BUY" else "🔴"
    source = "TwelveData" if TWELVEDATA_API_KEY else "Yahoo"
    msg = (
        f"{badge} *{s['signal']} {s['pair']}* ({TIMEFRAME})\n\n"
        f"• *Entry:* `{s['entry']}`\n"
        f"• *SL:* `{s['sl']}`\n"
        f"• *TP:* `{s['tp']}` (1:{s['rr']} R:R)\n"
        f"• *RSI (14):* {s['rsi']} | *ADX (14):* {s['adx']}\n"
        f"• *Feed:* {source} | *Bar:* `{s['candle_time']}`\n\n"
        f"_Check the price, spread and session on your broker before entering._"
    )
    send_text(msg, markdown=True)


def main() -> None:
    if "--test" in sys.argv:
        send_text("Signal bot test: Telegram is working.")
        return

    for pair in YF_SYMBOLS:
        try:
            setup = evaluate_pair(pair)
            if setup:
                send_alert(setup)
                time.sleep(1)
        except Exception as exc:
            print(f"[{pair}] Error: {exc}")


if __name__ == "__main__":
    main()
