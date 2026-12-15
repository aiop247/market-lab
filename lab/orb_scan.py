"""ORB + VWAP + RVOL (DIX) live scanner for 5m and 15m F&O setups (1:1.5 R:R).

Pre-filters all F&O stocks in memory using daily trend (EMA20 > EMA50),
NIFTY 5m alignment, and OR15 breakout + VWAP, then pulls today's real 5m
volume bars for candidate stocks (cached 60s) to verify RVOL >= 1.5x."""
import threading
import time
import urllib.parse

import numpy as np
import pandas as pd

from sm import feed as F
from sm import market as M
from . import bars as B
from . import features as FT
from . import fno as FN
from .engine import cost_frac, trend_mask, windows
from .strategies import orb_vwap_rvol

_LOCK = threading.Lock()
_BUILD_LOCK = threading.Lock()
_VOL_CACHE = {}     # sym -> (ts, DataFrame)
_HIST_1D = {}       # sym -> (mtime, DataFrame)
_HIST_5M = {}       # sym -> (mtime, DataFrame)
_SCAN_CACHE = {}    # tf -> (ts, res)
_ORIGIN_IST = pd.Timestamp("2000-01-03 09:15:00", tz=M.IST)


def _load_tail(sym, tf, cache, n_bars):
    p = B.path(sym, tf)
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    with _LOCK:
        hit = cache.get(sym)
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
    df = df[["open", "high", "low", "close", "volume"]].tail(n_bars)
    with _LOCK:
        cache[sym] = (mt, df)
    return df


def _yahoo_today_5m(sym):
    now = time.time()
    with _LOCK:
        hit = _VOL_CACHE.get(sym)
        if hit and now - hit[0] < 60:
            return hit[1]
    try:
        y = urllib.parse.quote(B.yahoo(sym))
        d = M.get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{y}?interval=5m&range=5d", 12)["chart"]["result"][0]
        o = d["indicators"]["quote"][0]
        df = pd.DataFrame({k: o[k] for k in ("open", "high", "low", "close", "volume")},
                          index=pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert(M.IST)).dropna(subset=["open", "high", "low", "close"])
        df["volume"] = df["volume"].fillna(0)
        t = df.index.hour * 60 + df.index.minute
        df = df[(t >= 555) & (t < 930)]
        df = df[~df.index.duplicated(keep="last")]
    except Exception:
        df = None
    with _LOCK:
        _VOL_CACHE[sym] = (now, df)
    return df


def _resample(df5, tf):
    if tf != "15m":
        return df5
    return df5.resample("15min", origin=_ORIGIN_IST).agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])


def _closed_end(df, tf_min):
    n = len(df)
    if not M.is_open() or n < 2:
        return n - 1
    now = M.now_ist()
    now_m = now.hour * 60 + now.minute
    if now_m < 555:
        return n - 1
    cur_m = 555 + ((now_m - 555) // tf_min) * tf_min
    cur_start = now.replace(hour=cur_m // 60, minute=cur_m % 60, second=0, microsecond=0)
    return n - 2 if df.index[-1] >= cur_start else n - 1


def _daily_dir(sym):
    d = _load_tail(sym, "1d", _HIST_1D, 80)
    if d is None or len(d) < 55:
        return 0
    today = M.now_ist().date()
    past = d[d.index.date < today]
    if len(past) < 51:
        return 0
    c = past["close"]
    e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    last_c = float(c.iloc[-1])
    if last_c > e20 and e20 > e50:
        return 1
    if last_c < e20 and e20 < e50:
        return -1
    return 0


def _nifty_ctx(tf):
    tfm = 15 if tf == "15m" else 5
    hist = _load_tail("NIFTY", "5m", _HIST_5M, 1400)
    yt = _yahoo_today_5m("NIFTY")
    parts = [p for p in (hist, yt) if p is not None and len(p)]
    if not parts:
        return None, None
    df5 = pd.concat(parts)
    df5 = df5[~df5.index.duplicated(keep="last")].sort_index()
    df = _resample(df5, tf)
    nd = _load_tail("NIFTY", "1d", _HIST_1D, 120)
    fl = FT.build(df, nd, tfm, None, 1)
    fs = FT.build(FT.mirror(df), FT.mirror(nd) if nd is not None else None, tfm, None, -1)
    return FT.index_context(fl), FT.index_context(fs)


def _quick_pass(sym, d_dir, ix_up, ix_dn):
    """Fast pre-check using TODAY_5M (or cached 5m) so we only fetch Yahoo volume for likely candidates."""
    tb = F.TODAY_5M.get(sym)
    if tb is None or len(tb) < 4:
        return not M.is_open()   # during market hours wait for TODAY_5M rather than hitting Yahoo 160+ times
    tb_ist = tb.copy()
    if tb_ist.index.tz is None:
        tb_ist.index = tb_ist.index.tz_localize("UTC").tz_convert(M.IST)
    else:
        tb_ist.index = tb_ist.index.tz_convert(M.IST)
    mins = tb_ist.index.hour * 60 + tb_ist.index.minute
    or15 = tb_ist[(mins >= 555) & (mins < 570)]
    after = tb_ist[mins >= 570]
    if len(or15) == 0 or len(after) == 0:
        return False
    orh = float(or15["high"].max())
    orl = float(or15["low"].min())
    hi_after = float(after["high"].max())
    lo_after = float(after["low"].min())
    if d_dir == 1 and ix_up and hi_after > orh:
        return True
    if d_dir == -1 and ix_dn and lo_after < orl:
        return True
    return False


def scan(tf="15m", max_age_sec=20.0):
    tf = tf if tf in ("5m", "15m") else "15m"
    tfm = 15 if tf == "15m" else 5
    now_ts = time.time()
    with _LOCK:
        hit = _SCAN_CACHE.get(tf)
        if hit and now_ts - hit[0] < max_age_sec:
            return hit[1]

    if M.is_open() and len(F.TODAY_5M) < 20:
        return {"tf": tf, "loading": True, "scanned": 0, "daily_trend_count": 0, "long_count": 0, "short_count": 0,
                "rows": [], "nifty_pct": None, "updated": M.now_ist().strftime("%H:%M:%S IST")}

    with _BUILD_LOCK:
        now_ts = time.time()
        with _LOCK:
            hit = _SCAN_CACHE.get(tf)
            if hit and now_ts - hit[0] < max_age_sec:
                return hit[1]
        return _scan_uncached(tf, now_ts)


def _scan_uncached(tf, now_ts):
    tfm = 15 if tf == "15m" else 5

    snap = F.snapshot(paths=False)
    live_map = {r["sym"]: r for r in (snap.get("stocks") or [])}
    sec_map = {s["name"]: s.get("pct") for s in (snap.get("sectors") or [])}
    nifty = (snap.get("indices") or {}).get("NIFTY") or {}
    nifty_pct = nifty.get("pct")

    ix = _nifty_ctx(tf)
    if ix[0] is None:
        return {"tf": tf, "scanned": 0, "rows": [], "long_count": 0, "short_count": 0,
                "nifty_pct": nifty_pct, "updated": M.now_ist().strftime("%H:%M:%S IST")}

    ix_up_now = bool(ix[0]["up"][-1]) if len(ix[0]["up"]) else False
    ix_dn_now = bool(ix[1]["up"][-1]) if len(ix[1]["up"]) else False
    ix_up_today = bool(np.any(ix[0]["up"][-75:])) if len(ix[0]["up"]) else False
    ix_dn_today = bool(np.any(ix[1]["up"][-75:])) if len(ix[1]["up"]) else False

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
        d_dir = _daily_dir(sym)
        if d_dir == 0:
            continue
        scanned += 1
        # During live hours, skip pulling Yahoo volume if today's OR15 hasn't even been broken in daily direction
        if M.is_open() and not _quick_pass(sym, d_dir, ix_up_today, ix_dn_today):
            continue

        hist5 = _load_tail(sym, "5m", _HIST_5M, 1400)
        yt = _yahoo_today_5m(sym) if M.is_open() or (hist5 is not None and hist5.index[-1].date() < today_d) else None
        parts = [p for p in (hist5, yt) if p is not None and len(p)]
        if not parts:
            continue
        df5 = pd.concat(parts) if len(parts) > 1 else parts[0]
        df5 = df5[~df5.index.duplicated(keep="last")].sort_index()
        df = _resample(df5, tf)
        if len(df) < 65:
            continue

        end_idx = _closed_end(df, tfm)
        df_c = df.iloc[:end_idx + 1]
        if len(df_c) < 60:
            continue

        last_t = df_c.index[-1]
        if latest_bar_t is None or last_t > latest_bar_t:
            latest_bar_t = last_t

        target_day = last_t.date()
        dly = _load_tail(sym, "1d", _HIST_1D, 120)
        cost = cost_frac(sym)
        live = live_map.get(sym) or {}
        cur_ltp = live.get("ltp") or float(df["close"].iloc[-1])

        for side, frame, dframe, ixc in (
            (1, df_c, dly, ix[0]),
            (-1, FT.mirror(df_c), FT.mirror(dly) if dly is not None else None, ix[1]),
        ):
            if side != d_dir:
                continue
            g = FT.build(frame, dframe, tfm, ixc, side)
            entry_ok, exit_idx = windows(g)
            sg, st = orb_vwap_rvol(g)
            sig = np.asarray(sg, bool) & trend_mask(g, "DIX") & entry_ok
            idxs = np.nonzero(sig)[0]
            if not len(idxs):
                continue

            taken = set()
            for i in idxs:
                d_id = g["day"][i]
                if d_id in taken or g["date"][i] != target_day:
                    continue
                s = st[i]
                if not np.isfinite(s):
                    continue
                ie = i + 1
                if ie >= g["n"]:
                    e = g["c"][i]
                    r = e - s
                    if r <= 0 or r / e > 0.03 or cost * e / r > 0.2:
                        continue
                    taken.add(d_id)
                    tgt = e + 1.5 * r
                    status = "SIGNAL"
                    bars_ago = 0
                else:
                    if g["day"][ie] != d_id:
                        continue
                    e = g["o"][ie]
                    r = e - s
                    if r <= 0 or r / e > 0.03 or cost * e / r > 0.2:
                        continue
                    taken.add(d_id)
                    tgt = e + 1.5 * r
                    xe = min(int(exit_idx[d_id]), g["n"] - 1)
                    H, L, O = g["h"], g["l"], g["o"]
                    status = "ACTIVE"
                    for j in range(ie, xe + 1):
                        if L[j] <= s:
                            status = "STOPPED"
                            break
                        if H[j] >= tgt:
                            status = "TARGET HIT"
                            break
                    bars_ago = int((g["n"] - 1) - i)

                p_in = round(float(side * e), 2)
                sl = round(float(side * s), 2)
                tp = round(float(side * tgt), 2)
                rvol = round(float(g["rvol"][i]), 2) if np.isfinite(g["rvol"][i]) else None
                ct = df_c.index[i]
                ct_str = ct.strftime("%H:%M") if ct.date() == today_d else ct.strftime("%d %b %H:%M")
                sec = live.get("sector") or ""
                sec_pct = sec_map.get(sec)
                fn = FN.details(sym, p_in, side)
                lot = fn["lot"]
                fut_risk = round(abs(p_in - sl) * lot) if lot else None
                fut_reward = round(abs(tp - p_in) * lot) if lot else None
                rows.append({
                    "sym": sym,
                    "name": live.get("name") or sym,
                    "sector": sec,
                    "sector_pct": round(float(sec_pct), 2) if sec_pct is not None else None,
                    "nifty_pct": round(float(nifty_pct), 2) if nifty_pct is not None else None,
                    "dir": "LONG" if side == 1 else "SHORT",
                    "status": status,
                    "ltp": round(float(cur_ltp), 2),
                    "pct": round(float(live["pct"]), 2) if live.get("pct") is not None else None,
                    "entry": p_in,
                    "stop": sl,
                    "target": tp,
                    "risk_pct": round(float(r / abs(e) * 100), 2),
                    "lot": lot,
                    "strike": fn["strike"],
                    "expiry": fn["expiry"],
                    "fut_risk": fut_risk,
                    "fut_reward": fut_reward,
                    "rvol": rvol,
                    "bars_ago": bars_ago,
                    "sig_time": ct_str,
                    "sig_ts": int(ct.tz_convert("UTC").timestamp()),
                    "bar_time": last_t.strftime("%H:%M") if last_t.date() == today_d else last_t.strftime("%d %b %H:%M"),
                })

    order = {"SIGNAL": 0, "ACTIVE": 1, "TARGET HIT": 2, "STOPPED": 3}
    rows.sort(key=lambda r: (order.get(r["status"], 9), r["bars_ago"], r["sym"]))
    latest_bar_str = latest_bar_t.strftime("%d %b %H:%M") if latest_bar_t is not None else None
    res = {
        "tf": tf,
        "scanned": len(syms),
        "daily_trend_count": scanned,
        "long_count": sum(1 for r in rows if r["dir"] == "LONG"),
        "short_count": sum(1 for r in rows if r["dir"] == "SHORT"),
        "nifty_pct": round(float(nifty_pct), 2) if nifty_pct is not None else None,
        "nifty_dir": "BULL" if ix_up_now else ("BEAR" if ix_dn_now else "NEUTRAL"),
        "bar_time": latest_bar_str,
        "updated": M.now_ist().strftime("%H:%M:%S IST"),
        "market": M.market_status(),
        "rows": rows,
    }
    with _LOCK:
        _SCAN_CACHE[tf] = (now_ts, res)
    return res
