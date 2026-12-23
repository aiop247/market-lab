"""5-minute VWAP + Supertrend(10,4) + Order Block + Money Flow F&O scanner (1:1.5 R:R).

Pre-filters all F&O stocks in memory using merged 5m bars (data/bars/5m/*.pkl +
sm.feed.TODAY_5M) for Supertrend(10,4), VWAP, and active Order Blocks, then pulls
real intraday 5m volume bars for candidates (cached 60s) to verify Money Flow
(Buyers % and RVOL >= 1.2x) and attach Lot Size + ATM Strike."""
import threading
import time

import numpy as np
import pandas as pd

from sm import feed as F
from sm import market as M
from . import bars as B
from . import features as FT
from . import fno as FN
from . import orb_scan as OS
from .engine import cost_frac, windows

_LOCK = threading.Lock()
_BUILD_LOCK = threading.Lock()
_HIST_5M = {}       # sym -> (mtime, DataFrame)
_SCAN_CACHE = {}    # mode -> (ts, res)


def _fast_5m(sym):
    hist = OS._load_tail(sym, "5m", _HIST_5M, 400)
    tb = F.TODAY_5M.get(sym)
    parts = []
    if hist is not None and len(hist):
        parts.append(hist)
    if tb is not None and len(tb):
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in tb.columns]
        tdf = tb[cols].copy()
        if "volume" not in tdf.columns:
            tdf["volume"] = 0.0
        if tdf.index.tz is None:
            tdf.index = tdf.index.tz_localize("UTC").tz_convert(M.IST)
        else:
            tdf.index = tdf.index.tz_convert(M.IST)
        parts.append(tdf)
    if not parts:
        return None
    df = pd.concat(parts) if len(parts) > 1 else parts[0]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.tail(450)


def _st_vwap_ob(df, flips_only=True):
    """Run on normalized (or mirrored) OHLCV DataFrame: returns candidate indices and OB zones."""
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float)
    day = pd.factorize(df.index.date)[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - FT.shift(c, 1, c[0])), np.abs(l - FT.shift(c, 1, c[0]))))
    atr = FT.rma(tr, 14)
    st_dir, st_line = FT.supertrend(h, l, c, FT.rma(tr, 10), 4.0)

    w = np.where(v > 0, v, 1.0)
    tp = (h + l + c) / 3.0
    vwap = pd.Series(tp * w).groupby(day).cumsum().values / pd.Series(w).groupby(day).cumsum().values

    swh, _ = FT.swings(h, l, 2)
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    bos = ((c > swh) & (FT.shift(c) <= FT.shift(swh))) & (body > 0.5 * rng)

    n = len(c)
    ob_active = np.zeros(n, bool)
    ob_lo = np.full(n, np.nan)
    ob_hi = np.full(n, np.nan)
    zone = None
    born = -1
    for i in range(1, n):
        if zone is not None:
            if day[i] != day[born] or i - born > 40 or c[i] < zone[1]:
                zone = None
        if zone is not None:
            ob_active[i] = True
            ob_hi[i], ob_lo[i] = zone[0], zone[1]
        if bos[i]:
            for j in range(i - 1, max(i - 15, 0), -1):
                if c[j] < o[j] and day[j] == day[i]:
                    zone = (h[j], l[j])
                    born = i
                    break

    st_flip = (st_dir > 0) & (FT.shift(st_dir) < 0)
    cond = (st_flip if flips_only else (st_dir > 0)) & (c > vwap) & ob_active & (c > o)
    return {
        "o": o, "h": h, "l": l, "c": c, "v": v, "day": day, "atr": atr,
        "st_dir": st_dir, "st_line": st_line, "vwap": vwap,
        "ob_lo": ob_lo, "ob_hi": ob_hi, "cond": cond,
    }


def scan(flips_only=True, max_age_sec=20.0):
    flips_only = bool(flips_only)
    now_ts = time.time()
    with _LOCK:
        hit = _SCAN_CACHE.get(flips_only)
        if hit and now_ts - hit[0] < max_age_sec:
            return hit[1]

    if M.is_open() and len(F.TODAY_5M) < 20:
        return {"tf": "5m", "flips_only": flips_only, "loading": True, "scanned": 0,
                "long_count": 0, "short_count": 0, "rows": [], "nifty_pct": None,
                "updated": M.now_ist().strftime("%H:%M:%S IST")}

    with _BUILD_LOCK:
        now_ts = time.time()
        with _LOCK:
            hit = _SCAN_CACHE.get(flips_only)
            if hit and now_ts - hit[0] < max_age_sec:
                return hit[1]
        return _scan_uncached(flips_only, now_ts)


def _scan_uncached(flips_only, now_ts):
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
        fno_syms = sorted(FN.load())
        syms = fno_syms if fno_syms else sorted(p.stem for p in (B.ROOT / "5m").glob("*.pkl") if p.stem not in B.INDICES)

    today_d = M.now_ist().date()
    rows = []
    scanned = 0
    latest_bar_t = None

    for sym in syms:
        df5_fast = _fast_5m(sym)
        if df5_fast is None or len(df5_fast) < 65:
            continue
        end_fast = OS._closed_end(df5_fast, 5)
        df_fc = df5_fast.iloc[:end_fast + 1]
        if len(df_fc) < 60:
            continue
        scanned += 1
        target_day = df_fc.index[-1].date()

        # Quick in-memory pre-check before pulling Yahoo real 5m volume
        cand_sides = []
        for side, frame in ((1, df_fc), (-1, FT.mirror(df_fc))):
            pre = _st_vwap_ob(frame, flips_only=flips_only)
            day_mask = np.array([t.date() == target_day for t in frame.index])
            mins = frame.index.hour * 60 + frame.index.minute
            win = (mins >= 560) & (mins <= 870)
            if np.any(pre["cond"] & day_mask & win):
                cand_sides.append(side)
        if not cand_sides:
            continue

        # Merge cached 5m volume history with today's real 5m Yahoo volume bars (only during live market)
        hist5 = OS._load_tail(sym, "5m", _HIST_5M, 1400)
        yt = OS._yahoo_today_5m(sym) if M.is_open() else None
        parts = [p for p in (hist5, yt) if p is not None and len(p)]
        if not parts:
            continue
        df = pd.concat(parts) if len(parts) > 1 else parts[0]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        end_idx = OS._closed_end(df, 5)
        df_c = df.iloc[:end_idx + 1]
        if len(df_c) < 65:
            continue

        last_t = df_c.index[-1]
        if latest_bar_t is None or last_t > latest_bar_t:
            latest_bar_t = last_t
        target_day = last_t.date()
        cost = cost_frac(sym)
        live = live_map.get(sym) or {}
        cur_ltp = live.get("ltp") or float(df["close"].iloc[-1])

        for side, frame in ((1, df_c), (-1, FT.mirror(df_c))):
            if side not in cand_sides:
                continue
            g = FT.build(frame, None, 5, None, side)
            entry_ok, exit_idx = windows(g)
            res = _st_vwap_ob(frame, flips_only=flips_only)
            v, o, c, day = g["v"], g["o"], g["c"], g["day"]
            up_v = np.where(c >= o, v, 0.0)
            tot_v = np.maximum(FT.group_cum(v, day, "cumsum"), 1e-9)
            mf_pct = FT.group_cum(up_v, day, "cumsum") / tot_v * 100.0
            rvol = np.nan_to_num(g["rvol"], nan=1.0)

            sig = res["cond"] & entry_ok & (mf_pct >= 55.0) & (rvol >= 1.2)
            idxs = np.nonzero(sig)[0]
            if not len(idxs):
                continue

            taken = set()
            for i in idxs:
                d_id = day[i]
                if d_id in taken or g["date"][i] != target_day:
                    continue
                s = max(float(res["ob_lo"][i] - 0.1 * res["atr"][i]), float(res["st_line"][i]))
                ie = i + 1
                if ie >= g["n"]:
                    e = float(c[i])
                    r = e - s
                    if r <= 0 or r / e > 0.03 or cost * e / r > 0.2:
                        continue
                    taken.add(d_id)
                    tgt = e + 1.5 * r
                    status = "SIGNAL"
                    bars_ago = 0
                else:
                    if day[ie] != d_id:
                        continue
                    e = float(o[ie])
                    r = e - s
                    if r <= 0 or r / e > 0.03 or cost * e / r > 0.2:
                        continue
                    taken.add(d_id)
                    tgt = e + 1.5 * r
                    xe = min(int(exit_idx[d_id]), g["n"] - 1)
                    H, L = g["h"], g["l"]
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
                ob_z1 = round(float(side * res["ob_lo"][i]), 2)
                ob_z2 = round(float(side * res["ob_hi"][i]), 2)
                ob_lo_val, ob_hi_val = min(ob_z1, ob_z2), max(ob_z1, ob_z2)
                buyers_raw = round(float(mf_pct[i] if side == 1 else (100.0 - mf_pct[i])), 0)
                rv_val = round(float(rvol[i]), 2)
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
                    "st_line": round(float(side * res["st_line"][i]), 2),
                    "ob_lo": ob_lo_val,
                    "ob_hi": ob_hi_val,
                    "buyers_pct": int(buyers_raw),
                    "rvol": rv_val,
                    "bars_ago": bars_ago,
                    "sig_time": ct_str,
                    "sig_ts": int(ct.tz_convert("UTC").timestamp()),
                    "bar_time": last_t.strftime("%H:%M") if last_t.date() == today_d else last_t.strftime("%d %b %H:%M"),
                })

    order = {"SIGNAL": 0, "ACTIVE": 1, "TARGET HIT": 2, "STOPPED": 3}
    rows.sort(key=lambda r: (order.get(r["status"], 9), r["bars_ago"], r["sym"]))
    latest_bar_str = latest_bar_t.strftime("%d %b %H:%M") if latest_bar_t is not None else None
    out = {
        "tf": "5m",
        "flips_only": flips_only,
        "scanned": scanned,
        "long_count": sum(1 for r in rows if r["dir"] == "LONG"),
        "short_count": sum(1 for r in rows if r["dir"] == "SHORT"),
        "nifty_pct": round(float(nifty_pct), 2) if nifty_pct is not None else None,
        "bar_time": latest_bar_str,
        "updated": M.now_ist().strftime("%H:%M:%S IST"),
        "market": M.market_status(),
        "rows": rows,
    }
    with _LOCK:
        _SCAN_CACHE[flips_only] = (now_ts, out)
    return out
