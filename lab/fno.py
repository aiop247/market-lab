"""NSE F&O lot sizes and nearest active monthly option strikes (cached in data/fno_meta.json).

Uses Angel One's public OpenAPIScripMaster.json (no login required) with NSE's
fo_mktlots.csv as a lightweight fallback for lot sizes."""
import csv
import io
import json
import threading
import time
import urllib.request
from datetime import datetime

from sm import market as M

CACHE_PATH = M.DATA / "fno_meta.json"
SCRIP_URL = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
NSE_LOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
_LOCK = threading.Lock()
_MEM = {"t": 0.0, "data": None, "refreshing": False}


def _build_from_scrip():
    req = urllib.request.Request(SCRIP_URL, headers={"User-Agent": "Mozilla/5.0"})
    raw = json.loads(urllib.request.urlopen(req, timeout=30).read())
    today = M.now_ist().date()
    by = {}
    for r in raw:
        if r.get("exch_seg") != "NFO" or r.get("instrumenttype") not in ("OPTSTK", "FUTSTK"):
            continue
        sym = (r.get("name") or "").strip().upper()
        exp = (r.get("expiry") or "").strip().upper()
        if not sym or not exp:
            continue
        try:
            ed = datetime.strptime(exp, "%d%b%Y").date()
        except Exception:
            continue
        if ed < today:
            continue
        lot = int(float(r.get("lotsize") or 0))
        if lot <= 0:
            continue
        ent = by.setdefault(sym, {"exps": {}})
        ex = ent["exps"].setdefault(ed.isoformat(), {"label": ed.strftime("%d %b"), "lot": lot, "strikes": set()})
        if r.get("instrumenttype") == "OPTSTK":
            try:
                st = round(float(r["strike"]) / 100.0, 2)
                if st > 0:
                    ex["strikes"].add(st)
            except Exception:
                pass
    out = {}
    for sym, ent in by.items():
        if not ent["exps"]:
            continue
        near_d = sorted(ent["exps"])[0]
        ex = ent["exps"][near_d]
        out[sym] = {
            "lot": ex["lot"],
            "expiry": ex["label"],
            "exp_iso": near_d,
            "strikes": sorted(ex["strikes"]),
        }
    return out


def _build_from_nse_csv():
    b = M.get(NSE_LOTS_URL, 15).decode("utf-8", errors="replace")
    out = {}
    for row in csv.reader(io.StringIO(b)):
        if len(row) < 3:
            continue
        sym = row[1].strip().upper()
        if not sym or sym == "SYMBOL":
            continue
        for cell in row[2:]:
            val = cell.strip()
            if val.isdigit() and int(val) > 0:
                out[sym] = {"lot": int(val), "expiry": "", "exp_iso": "", "strikes": []}
                break
    return out


def _refresh_sync():
    data = None
    try:
        data = _build_from_scrip()
    except Exception:
        try:
            data = _build_from_nse_csv()
        except Exception:
            pass
    if data:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(CACHE_PATH)
        with _LOCK:
            _MEM.update(t=time.time(), data=data)
    return data


def _bg_refresh():
    try:
        _refresh_sync()
    finally:
        with _LOCK:
            _MEM["refreshing"] = False


def load(force=False):
    with _LOCK:
        if not force and _MEM["data"] is not None and time.time() - _MEM["t"] < 3600:
            return _MEM["data"]
        if not force and CACHE_PATH.exists():
            try:
                data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    _MEM.update(t=time.time(), data=data)
                    if time.time() - CACHE_PATH.stat().st_mtime >= 24 * 3600 and not _MEM["refreshing"]:
                        _MEM["refreshing"] = True
                        threading.Thread(target=_bg_refresh, daemon=True).start()
                    return data
            except Exception:
                pass
    return _refresh_sync() or _MEM["data"] or {}


def _fmt_strike(v):
    return str(int(v)) if abs(v - round(v)) < 1e-6 else f"{v:g}"


def details(sym, price, side):
    """Return lot size, nearest ATM strike (CE/PE), and expiry for sym at price."""
    meta = load().get(sym.upper())
    if not meta:
        return {"lot": None, "strike": None, "expiry": None}
    lot = meta.get("lot")
    strikes = meta.get("strikes") or []
    opt = "CE" if side in (1, "LONG", "UP") else "PE"
    atm = None
    if strikes and price:
        k = min(strikes, key=lambda x: abs(x - price))
        atm = f"{_fmt_strike(k)} {opt}"
    return {"lot": lot, "strike": atm, "expiry": meta.get("expiry") or None}
