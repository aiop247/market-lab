"""F&O 5-minute / 15-minute EMA 15 x EMA 50 + ADX >= 25 scanner.

Merges cached multi-day 5m history (data/bars/5m/*.pkl) with today's live 5m
candles (sm.feed.TODAY_5M). Supports:
- Closed-candle confirmation (prevents mid-bar flickering in/out)
- 5m or 15m scan timeframe (aligned to 09:15 IST session boundaries)
- Strict F&O filters: DI alignment (+DI/-DI), ADX >= 25 and rising,
  intraday VWAP alignment, directional candle close, and 15m trend confirmation
- Live NIFTY and Sector % context on every signal"""
import threading
import time

import numpy as np
import pandas as pd

from sm import feed as F
from sm import market as M
from . import bars as B
from .features import ema, rma, shift

_HIST = {}          # sym -> (mtime, DataFrame tail)
_LOCK = threading.Lock()
_LAST = {}          # cache_key -> (ts, res)
_ORIGIN_IST = pd.Timestamp("2000-01-03 09:15:00", tz=M.IST)


def _hist_tail(sym, bars=450):
    p = B.path(sym, "5m")
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    with _LOCK:
        hit = _HIST.get(sym)
        if hit and hit[0] == mt:
            return hit[1]
    try:
        df = pd.read_pickle(p)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    if df.index.tz is None:
        df.index = df.index.tz_localize(M.IST)
    elif str(df.index.tz) != str(M.IST):
        df.index = df.index.tz_convert(M.IST)
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[cols].tail(bars)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    with _LOCK:
        _HIST[sym] = (mt, df)
    return df


def _merged_5m(sym, live_ltp=None):
    hist = _hist_tail(sym)
    today_b = F.TODAY_5M.get(sym)
    parts = []
    if hist is not None and len(hist):
        parts.append(hist)
    if today_b is not None and len(today_b):
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in today_b.columns]
        tb = today_b[cols].copy()
        if "volume" not in tb.columns:
            tb["volume"] = 0.0
        if tb.index.tz is None:
            tb.index = tb.index.tz_localize("UTC").tz_convert(M.IST)
        else:
            tb.index = tb.index.tz_convert(M.IST)
        if live_ltp is not None and len(tb):
            tb.iloc[-1, tb.columns.get_loc("close")] = float(live_ltp)
            hi_i = tb.columns.get_loc("high")
            lo_i = tb.columns.get_loc("low")
            tb.iloc[-1, hi_i] = max(float(tb.iloc[-1, hi_i]), float(live_ltp))
            tb.iloc[-1, lo_i] = min(float(tb.iloc[-1, lo_i]), float(live_ltp))
        parts.append(tb)
    if not parts:
        return None
    df = pd.concat(parts) if len(parts) > 1 else parts[0]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.tail(500)


def _resample_15m(df5):
    df15 = df5.resample("15min", origin=_ORIGIN_IST).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])
    return df15


def _indicators(df):
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float) if "volume" in df.columns else np.zeros_like(c)
    ema15 = ema(c, 15)
    ema50 = ema(c, 50)
    tr = np.maximum(h - l, np.maximum(np.abs(h - shift(c, 1, c[0])), np.abs(l - shift(c, 1, c[0]))))
    atr14 = np.maximum(rma(tr, 14), 1e-12)
    up = h - shift(h, 1, h[0])
    dn = shift(l, 1, l[0]) - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdi = 100.0 * rma(pdm, 14) / atr14
    mdi = 100.0 * rma(mdm, 14) / atr14
    adx = rma(100.0 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12), 14)
    # Intraday VWAP per trading date (equal-weight fallback when live tick volume is 0)
    day = pd.factorize(df.index.date)[0]
    w = np.where(v > 0, v, 1.0)
    tp = (h + l + c) / 3.0
    vwap = pd.Series(tp * w).groupby(day).cumsum().values / pd.Series(w).groupby(day).cumsum().values
    return o, h, l, c, ema15, ema50, adx, pdi, mdi, vwap


def _closed_end(df, tf_min, closed_only):
    n = len(df)
    if not closed_only or not M.is_open() or n < 2:
        return n - 1
    now = M.now_ist()
    now_m = now.hour * 60 + now.minute
    if now_m < 555:
        return n - 1
    cur_bucket_m = 555 + ((now_m - 555) // tf_min) * tf_min
    cur_start = now.replace(hour=cur_bucket_m // 60, minute=cur_bucket_m % 60, second=0, microsecond=0)
    if df.index[-1] >= cur_start:
        return n - 2
    return n - 1


def scan(tf="5m", lookback=3, min_adx=25.0, strict=True, mtf=True, closed_only=True, max_age_sec=8.0):
    tf = tf if tf in ("5m", "15m") else "5m"
    tf_min = 15 if tf == "15m" else 5
    cache_key = (tf, lookback, min_adx, bool(strict), bool(mtf), bool(closed_only))
    now_ts = time.time()
    with _LOCK:
        hit = _LAST.get(cache_key)
        if hit and now_ts - hit[0] < max_age_sec:
            return hit[1]

    snap = F.snapshot(paths=False)
    live_map = {r["sym"]: r for r in (snap.get("stocks") or [])}
    sec_map = {s["name"]: s.get("pct") for s in (snap.get("sectors") or [])}
    nifty = (snap.get("indices") or {}).get("NIFTY") or {}
    nifty_pct = nifty.get("pct")

    if F.STATE.get("meta"):
        syms = sorted(F.STATE["meta"])
    elif live_map:
        syms = sorted(live_map)
    else:
        syms = sorted(p.stem for p in (B.ROOT / "5m").glob("*.pkl") if p.stem not in B.INDICES)

    today_d = M.now_ist().date()
    rows = []
    scanned = 0
    latest_bar_t = None

    for sym in syms:
        live = live_map.get(sym) or {}
        df5 = _merged_5m(sym, live.get("ltp"))
        if df5 is None or len(df5) < 65:
            continue

        df15 = _resample_15m(df5) if (tf == "15m" or mtf) else None
        df = df15 if tf == "15m" else df5
        if df is None or len(df) < 60:
            continue

        end_idx = _closed_end(df, tf_min, closed_only)
        if end_idx < 55:
            continue

        scanned += 1
        o, h, l, c, ema15, ema50, adx, pdi, mdi, vwap = _indicators(df)

        trend_15m = None
        if mtf and df15 is not None and len(df15) >= 55:
            end15 = _closed_end(df15, 15, closed_only)
            c15 = df15["close"].values.astype(float)
            e15_15 = ema(c15, 15)[end15]
            e50_15 = ema(c15, 50)[end15]
            if np.isfinite(e15_15) and np.isfinite(e50_15):
                trend_15m = "UP" if e15_15 > e50_15 else "DOWN"

        last_t = df.index[end_idx]
        if latest_bar_t is None or last_t > latest_bar_t:
            latest_bar_t = last_t

        match = None
        for ago in range(lookback):
            i = end_idx - ago
            if i < 2:
                break
            if not (np.isfinite(ema15[i]) and np.isfinite(ema50[i]) and np.isfinite(adx[i]) and np.isfinite(adx[i - 1])):
                continue
            if adx[i] < min_adx:
                continue

            up = ema15[i - 1] <= ema50[i - 1] and ema15[i] > ema50[i] and ema15[end_idx] > ema50[end_idx]
            dn = ema15[i - 1] >= ema50[i - 1] and ema15[i] < ema50[i] and ema15[end_idx] < ema50[end_idx]
            if not (up or dn):
                continue

            d = "UP" if up else "DOWN"
            if strict:
                if d == "UP":
                    if not (pdi[i] > mdi[i] and adx[i] > adx[i - 1] and c[i] > vwap[i] and c[i] > o[i]):
                        continue
                else:
                    if not (mdi[i] > pdi[i] and adx[i] > adx[i - 1] and c[i] < vwap[i] and c[i] < o[i]):
                        continue
            if mtf and trend_15m is not None and trend_15m != d:
                continue

            ct = df.index[i]
            ct_str = ct.strftime("%H:%M") if ct.date() == today_d else ct.strftime("%d %b %H:%M")
            ltp = live.get("ltp") or float(c[end_idx])
            pct = live.get("pct")
            sec = live.get("sector") or ""
            sec_pct = sec_map.get(sec)
            aligned = (
                (d == "UP" and (sec_pct is None or sec_pct > 0) and (nifty_pct is None or nifty_pct >= 0))
                or (d == "DOWN" and (sec_pct is None or sec_pct < 0) and (nifty_pct is None or nifty_pct <= 0))
            )
            match = {
                "sym": sym,
                "name": live.get("name") or sym,
                "sector": sec,
                "sector_pct": round(float(sec_pct), 2) if sec_pct is not None else None,
                "nifty_pct": round(float(nifty_pct), 2) if nifty_pct is not None else None,
                "aligned": bool(aligned),
                "dir": d,
                "ltp": round(float(ltp), 2),
                "pct": round(float(pct), 2) if pct is not None else None,
                "ema15": round(float(ema15[end_idx]), 2),
                "ema50": round(float(ema50[end_idx]), 2),
                "vwap": round(float(vwap[end_idx]), 2),
                "above_vwap": bool(c[end_idx] > vwap[end_idx]),
                "adx": round(float(adx[end_idx]), 1),
                "adx_cross": round(float(adx[i]), 1),
                "pdi": round(float(pdi[end_idx]), 1),
                "mdi": round(float(mdi[end_idx]), 1),
                "trend_15m": trend_15m,
                "bars_ago": ago,
                "cross_time": ct_str,
                "cross_ts": int(ct.tz_convert("UTC").timestamp()),
                "bar_time": last_t.strftime("%H:%M") if last_t.date() == today_d else last_t.strftime("%d %b %H:%M"),
            }
            break
        if match:
            rows.append(match)

    rows.sort(key=lambda r: (r["bars_ago"], not r["aligned"], -r["adx"], r["sym"]))
    latest_bar_str = latest_bar_t.strftime("%d %b %H:%M") if latest_bar_t is not None else None
    res = {
        "tf": tf,
        "lookback": lookback,
        "min_adx": min_adx,
        "strict": bool(strict),
        "mtf": bool(mtf),
        "closed_only": bool(closed_only),
        "scanned": scanned,
        "up_count": sum(1 for r in rows if r["dir"] == "UP"),
        "down_count": sum(1 for r in rows if r["dir"] == "DOWN"),
        "nifty_pct": round(float(nifty_pct), 2) if nifty_pct is not None else None,
        "bar_time": latest_bar_str,
        "updated": M.now_ist().strftime("%H:%M:%S IST"),
        "market": M.market_status(),
        "rows": rows,
    }
    with _LOCK:
        _LAST[cache_key] = (now_ts, res)
    return res
