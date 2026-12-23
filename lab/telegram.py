"""Telegram alerts for Top 3 Gainers and Top 3 Losers from Market Lab's live feed.

Settings live in data/telegram.json (kept on this computer only; data/ is gitignored).
Uses Python's standard library urllib.request — no extra dependencies required."""
import html
import json
import os
import threading
import time
import urllib.error
import urllib.request

from sm import feed as F
from sm import market as M

CONFIG_PATH = M.DATA / "telegram.json"
DEFAULTS = {
    "enabled": False,
    "bot_token": "",
    "chat_id": "",
    "rank_by": "pct",       # "pct" (vs previous close) or "from_open" (vs today's open)
    "top_n": 3,
    "cooldown_sec": 180,    # minimum seconds between change-triggered alerts
    "summary_sec": 900,     # periodic summary every 15 minutes during market hours
    "ema_alerts": False,    # off by default (ORB+VWAP+RVOL DIX is primary)
    "orb_alerts": True,     # send ORB+VWAP+RVOL (DIX) 1:1.5 alerts
    "st_alerts": True,      # send 5m VWAP + ST(10,4) + OB + Money Flow alerts
}

STATUS = {
    "state": "idle",
    "last_sent": None,
    "last_error": None,
    "sent_count": 0,
    "last_gainers": [],
    "last_losers": [],
}
_LOCK = threading.Lock()
_WAKE = threading.Event()


def load_config():
    cfg = dict(DEFAULTS)
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k in DEFAULTS:
                if k in raw and raw[k] is not None:
                    cfg[k] = raw[k]
    except Exception:
        pass
    cfg["enabled"] = bool(cfg.get("enabled"))
    cfg["bot_token"] = str(cfg.get("bot_token") or "").strip()
    cfg["chat_id"] = str(cfg.get("chat_id") or "").strip()
    cfg["rank_by"] = cfg["rank_by"] if cfg.get("rank_by") in ("pct", "from_open") else "pct"
    cfg["top_n"] = max(1, min(10, int(cfg.get("top_n") or 3)))
    cfg["cooldown_sec"] = max(30, int(cfg.get("cooldown_sec") or 180))
    cfg["summary_sec"] = max(60, int(cfg.get("summary_sec") or 900))
    cfg["ema_alerts"] = bool(cfg.get("ema_alerts", False))
    cfg["orb_alerts"] = bool(cfg.get("orb_alerts", True))
    cfg["st_alerts"] = bool(cfg.get("st_alerts", True))
    return cfg


def save_config(patch):
    with _LOCK:
        cfg = load_config()
        for k in DEFAULTS:
            if k in patch and patch[k] is not None:
                val = patch[k]
                if k in ("bot_token", "chat_id"):
                    val = str(val).strip()
                    if not val and cfg.get(k) and patch.get("keep_existing", True):
                        continue
                cfg[k] = val
        cfg = {k: cfg[k] for k in DEFAULTS}
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CONFIG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except Exception:
            pass
        os.replace(tmp, CONFIG_PATH)
    _WAKE.set()
    return public_status()


def public_status():
    cfg = load_config()
    return {
        "enabled": cfg["enabled"],
        "has_token": bool(cfg["bot_token"]),
        "chat_id": cfg["chat_id"],
        "rank_by": cfg["rank_by"],
        "top_n": cfg["top_n"],
        "cooldown_sec": cfg["cooldown_sec"],
        "summary_sec": cfg["summary_sec"],
        "ema_alerts": cfg["ema_alerts"],
        "orb_alerts": cfg["orb_alerts"],
        "st_alerts": cfg["st_alerts"],
        "state": STATUS["state"],
        "last_sent": STATUS["last_sent"],
        "last_error": STATUS["last_error"],
        "sent_count": STATUS["sent_count"],
        "last_gainers": list(STATUS["last_gainers"]),
        "last_losers": list(STATUS["last_losers"]),
    }


def _top_movers(cfg):
    snap = F.snapshot(paths=False)
    stocks = snap.get("stocks") or []
    key = cfg["rank_by"]
    valid = [r for r in stocks if r.get("ltp") and r.get(key) is not None]
    n = cfg["top_n"]
    gainers = sorted((r for r in valid if r[key] > 0), key=lambda r: -r[key])[:n]
    losers = sorted((r for r in valid if r[key] < 0), key=lambda r: r[key])[:n]
    return snap, gainers, losers


def _fmt_row(idx, r, prev_syms, rank_by):
    sym = html.escape(str(r["sym"]))
    ltp = f"{r['ltp']:,.2f}"
    pct = r.get("pct")
    fo = r.get("from_open")
    pct_s = f"{pct:+.2f}%" if pct is not None else "n/a"
    fo_s = f"{fo:+.2f}%" if fo is not None else "n/a"
    sec = html.escape(str(r.get("sector") or ""))
    badge = " 🆕" if prev_syms and r["sym"] not in prev_syms else ""
    primary = pct_s if rank_by == "pct" else f"Open {fo_s} ({pct_s})"
    secondary = f"Open {fo_s}" if rank_by == "pct" else f"Prev {pct_s}"
    return f"{idx}. <b>{sym}</b>  ₹{ltp}  <b>{primary}</b>  ({secondary}) · {sec}{badge}"


def format_message(snap, gainers, losers, cfg, prev_g=None, prev_l=None, tag="Live"):
    now = M.now_ist().strftime("%H:%M IST")
    nifty = (snap.get("indices") or {}).get("NIFTY") or {}
    n_ltp = nifty.get("ltp")
    n_pct = nifty.get("pct")
    n_txt = f"NIFTY: {n_ltp:,.2f} ({n_pct:+.2f}%)" if n_ltp is not None and n_pct is not None else "NIFTY: --"
    basis = "vs Prev Close" if cfg["rank_by"] == "pct" else "Since Open"
    lines = [
        f"📊 <b>Market Lab — Top {cfg['top_n']} Movers ({html.escape(tag)})</b>",
        f"🕒 {now} | {n_txt} | F&amp;O ({basis})",
        "",
        f"🟢 <b>TOP {cfg['top_n']} GAINERS</b>",
    ]
    if gainers:
        lines.extend(_fmt_row(i + 1, r, prev_g, cfg["rank_by"]) for i, r in enumerate(gainers))
    else:
        lines.append("No positive movers yet.")
    lines.append("")
    lines.append(f"🔴 <b>TOP {cfg['top_n']} LOSERS</b>")
    if losers:
        lines.extend(_fmt_row(i + 1, r, prev_l, cfg["rank_by"]) for i, r in enumerate(losers))
    else:
        lines.append("No negative movers yet.")
    return "\n".join(lines)


def send_telegram(bot_token, chat_id, text):
    if not bot_token or not chat_id:
        raise ValueError("Bot token and chat ID are required.")
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            desc = json.loads(body).get("description") or body
        except Exception:
            desc = body
        raise ValueError(f"Telegram API error ({e.code}): {desc[:160]}")
    except Exception as e:
        raise ValueError(f"Could not reach Telegram: {str(e)[:120]}")
    if not data.get("ok"):
        raise ValueError(f"Telegram rejected message: {data.get('description') or 'unknown error'}")
    return data


def format_ema_message(rows, tag="5m F&O", nifty_pct=None):
    now = M.now_ist().strftime("%H:%M IST")
    n_s = f" · NIFTY: {nifty_pct:+.2f}%" if nifty_pct is not None else ""
    ups = [r for r in rows if r["dir"] == "UP"]
    dns = [r for r in rows if r["dir"] == "DOWN"]
    lines = [
        f"⚡ <b>EMA 15/50 + ADX ≥ 25 ({html.escape(tag)})</b>",
        f"🕒 {now}{n_s} · Closed Candles (DI + VWAP + 15m)",
    ]
    def _line(r):
        sym = html.escape(r["sym"])
        pct_s = f" ({r['pct']:+.2f}%)" if r.get("pct") is not None else ""
        op = "&gt;" if r["dir"] == "UP" else "&lt;"
        ago = "closed" if r["bars_ago"] == 0 else f"{r['bars_ago']} bar{'s' if r['bars_ago'] > 1 else ''} ago"
        sec = html.escape(r.get("sector") or "")
        sp = f" {r['sector_pct']:+.2f}%" if r.get("sector_pct") is not None else ""
        sec_txt = f" · {sec}{sp}" if sec else ""
        vw = "Above VWAP" if r.get("above_vwap") else "Below VWAP"
        mtf = f" · 15m {r['trend_15m']}" if r.get("trend_15m") else ""
        al = " ✅" if r.get("aligned") else ""
        return (
            f"• <b>{sym}</b>  ₹{r['ltp']:,.2f}{pct_s}{sec_txt}{al}\n"
            f"  EMA15: {r['ema15']:,.2f} {op} EMA50: {r['ema50']:,.2f} · <b>ADX: {r['adx']:.1f}</b> (+DI {r['pdi']:.0f}/-DI {r['mdi']:.0f})\n"
            f"  {vw}{mtf} · {html.escape(r['cross_time'])} ({ago})"
        )
    if ups:
        lines.append("")
        lines.append(f"🟢 <b>CROSS UP ({len(ups)})</b>")
        lines.extend(_line(r) for r in ups[:12])
    if dns:
        lines.append("")
        lines.append(f"🔴 <b>CROSS DOWN ({len(dns)})</b>")
        lines.extend(_line(r) for r in dns[:12])
    return "\n".join(lines)


def send_ema_now(tag="5m F&O Test"):
    cfg = load_config()
    if not cfg["bot_token"] or not cfg["chat_id"]:
        raise ValueError("Configure your Telegram bot token and chat ID first.")
    from . import ema_scan
    res = ema_scan.scan(tf="5m", lookback=3, min_adx=25.0, strict=True, mtf=True, closed_only=True)
    rows = res.get("rows") or []
    if not rows:
        return {"ok": True, "count": 0, "message": "No confirmed F&O EMA 15/50 + ADX >= 25 crossovers right now.", **public_status()}
    msg = format_ema_message(rows, tag=tag, nifty_pct=res.get("nifty_pct"))
    send_telegram(cfg["bot_token"], cfg["chat_id"], msg)
    STATUS["last_sent"] = M.now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    STATUS["last_error"] = None
    STATUS["sent_count"] += 1
    return {"ok": True, "count": len(rows), "symbols": [r["sym"] for r in rows], **public_status()}


def format_orb_message(rows, tf="15m", tag="1:1.5", nifty_pct=None):
    now = M.now_ist().strftime("%H:%M IST")
    n_s = f" · NIFTY: {nifty_pct:+.2f}%" if nifty_pct is not None else ""
    longs = [r for r in rows if r["dir"] == "LONG"]
    shorts = [r for r in rows if r["dir"] == "SHORT"]
    lines = [
        f"🎯 <b>ORB + VWAP + RVOL (DIX · {html.escape(tf)} · {html.escape(tag)})</b>",
        f"🕒 {now}{n_s} · Target 1:1.5 R:R",
    ]
    def _line(r):
        sym = html.escape(r["sym"])
        pct_s = f" ({r['pct']:+.2f}%)" if r.get("pct") is not None else ""
        sec = html.escape(r.get("sector") or "")
        sp = f" {r['sector_pct']:+.2f}%" if r.get("sector_pct") is not None else ""
        sec_txt = f" · {sec}{sp}" if sec else ""
        rv = f"{r['rvol']:.1f}×" if r.get("rvol") is not None else "n/a"
        lot_txt = f"Lot {r['lot']}" if r.get("lot") else ""
        st_txt = f" · ATM: <b>{html.escape(r['strike'])}</b>" + (f" ({html.escape(r['expiry'])})" if r.get("expiry") else "") if r.get("strike") else ""
        pnl_txt = f" · 1-Lot: -₹{r['fut_risk']:,} / +₹{r['fut_reward']:,}" if r.get("fut_risk") is not None else ""
        fno_line = f"\n  {lot_txt}{st_txt}{pnl_txt}" if (lot_txt or st_txt) else ""
        return (
            f"• <b>{sym}</b>  ₹{r['ltp']:,.2f}{pct_s}{sec_txt}\n"
            f"  Entry ₹{r['entry']:,.2f} · SL ₹{r['stop']:,.2f} · <b>T ₹{r['target']:,.2f}</b> (Risk {r['risk_pct']:.2f}%)"
            f"{fno_line}\n"
            f"  RVOL: {rv} · {html.escape(r['sig_time'])} · {html.escape(r['status'])}"
        )
    if longs:
        lines.append("")
        lines.append(f"🟢 <b>LONG ({len(longs)})</b>")
        lines.extend(_line(r) for r in longs[:10])
    if shorts:
        lines.append("")
        lines.append(f"🔴 <b>SHORT ({len(shorts)})</b>")
        lines.extend(_line(r) for r in shorts[:10])
    return "\n".join(lines)


def send_orb_now(tf="15m", tag="1:1.5 Test"):
    cfg = load_config()
    if not cfg["bot_token"] or not cfg["chat_id"]:
        raise ValueError("Configure your Telegram bot token and chat ID first.")
    from . import orb_scan
    res = orb_scan.scan(tf=tf)
    rows = res.get("rows") or []
    if not rows:
        return {"ok": True, "count": 0, "message": f"No {tf} ORB+VWAP+RVOL (DIX) signals today.", **public_status()}
    msg = format_orb_message(rows, tf=tf, tag=tag, nifty_pct=res.get("nifty_pct"))
    send_telegram(cfg["bot_token"], cfg["chat_id"], msg)
    STATUS["last_sent"] = M.now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    STATUS["last_error"] = None
    STATUS["sent_count"] += 1
    return {"ok": True, "count": len(rows), "symbols": [r["sym"] for r in rows], **public_status()}


def format_st_message(rows, tag="5m ST(10,4)", nifty_pct=None):
    now = M.now_ist().strftime("%H:%M IST")
    n_s = f" · NIFTY: {nifty_pct:+.2f}%" if nifty_pct is not None else ""
    longs = [r for r in rows if r["dir"] == "LONG"]
    shorts = [r for r in rows if r["dir"] == "SHORT"]
    lines = [
        f"🔥 <b>VWAP + ST(10,4) + OB + Money Flow ({html.escape(tag)})</b>",
        f"🕒 {now}{n_s} · 5m · Target 1:1.5 R:R",
    ]
    def _line(r):
        sym = html.escape(r["sym"])
        pct_s = f" ({r['pct']:+.2f}%)" if r.get("pct") is not None else ""
        sec = html.escape(r.get("sector") or "")
        sp = f" {r['sector_pct']:+.2f}%" if r.get("sector_pct") is not None else ""
        sec_txt = f" · {sec}{sp}" if sec else ""
        lot_txt = f"Lot {r['lot']}" if r.get("lot") else ""
        st_txt = f" · ATM: <b>{html.escape(r['strike'])}</b>" + (f" ({html.escape(r['expiry'])})" if r.get("expiry") else "") if r.get("strike") else ""
        pnl_txt = f" · 1-Lot: -₹{r['fut_risk']:,} / +₹{r['fut_reward']:,}" if r.get("fut_risk") is not None else ""
        fno_line = f"\n  {lot_txt}{st_txt}{pnl_txt}" if (lot_txt or st_txt) else ""
        return (
            f"• <b>{sym}</b>  ₹{r['ltp']:,.2f}{pct_s}{sec_txt}\n"
            f"  Entry ₹{r['entry']:,.2f} · SL ₹{r['stop']:,.2f} · <b>T ₹{r['target']:,.2f}</b> (Risk {r['risk_pct']:.2f}%)"
            f"{fno_line}\n"
            f"  ST(10,4) ₹{r['st_line']:,.2f} · OB ₹{r['ob_lo']:,.2f}–{r['ob_hi']:,.2f} · Buyers {r['buyers_pct']}% · RVOL {r['rvol']:.1f}× · {html.escape(r['sig_time'])}"
        )
    if longs:
        lines.append("")
        lines.append(f"🟢 <b>LONG ({len(longs)})</b>")
        lines.extend(_line(r) for r in longs[:10])
    if shorts:
        lines.append("")
        lines.append(f"🔴 <b>SHORT ({len(shorts)})</b>")
        lines.extend(_line(r) for r in shorts[:10])
    return "\n".join(lines)


def send_st_now(tag="5m ST(10,4) Test"):
    cfg = load_config()
    if not cfg["bot_token"] or not cfg["chat_id"]:
        raise ValueError("Configure your Telegram bot token and chat ID first.")
    from . import st_scan
    res = st_scan.scan(flips_only=True)
    rows = res.get("rows") or []
    if not rows:
        return {"ok": True, "count": 0, "message": "No 5m VWAP + ST(10,4) + OB + Money Flow flips today.", **public_status()}
    msg = format_st_message(rows, tag=tag, nifty_pct=res.get("nifty_pct"))
    send_telegram(cfg["bot_token"], cfg["chat_id"], msg)
    STATUS["last_sent"] = M.now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    STATUS["last_error"] = None
    STATUS["sent_count"] += 1
    return {"ok": True, "count": len(rows), "symbols": [r["sym"] for r in rows], **public_status()}


def send_now(tag="Manual Test"):
    cfg = load_config()
    if not cfg["bot_token"] or not cfg["chat_id"]:
        raise ValueError("Configure your Telegram bot token and chat ID first.")
    snap, gainers, losers = _top_movers(cfg)
    if not gainers and not losers:
        raise ValueError("Market stock data is still loading. Try again in a few seconds.")
    msg = format_message(snap, gainers, losers, cfg, tag=tag)
    send_telegram(cfg["bot_token"], cfg["chat_id"], msg)
    STATUS["last_sent"] = M.now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    STATUS["last_error"] = None
    STATUS["sent_count"] += 1
    STATUS["last_gainers"] = [r["sym"] for r in gainers]
    STATUS["last_losers"] = [r["sym"] for r in losers]
    return {"ok": True, "gainers": STATUS["last_gainers"], "losers": STATUS["last_losers"], **public_status()}


def run(log=print):
    prev_g, prev_l = set(), set()
    seen_crosses = set()
    seen_orb = set()
    seen_st = set()
    first_ema_scan = True
    first_orb_scan = True
    first_st_scan = True
    last_sent_ts = 0.0
    last_day = None
    close_sent_day = None

    while True:
        _WAKE.clear()
        cfg = load_config()
        if not cfg["enabled"] or not cfg["bot_token"] or not cfg["chat_id"]:
            STATUS["state"] = "disabled"
            _WAKE.wait(15)
            continue

        try:
            now = M.now_ist()
            today = now.date()
            if last_day != today:
                last_day = today
                prev_g, prev_l = set(), set()
                seen_crosses = set()
                seen_orb = set()
                seen_st = set()
                first_ema_scan = True
                first_orb_scan = True
                first_st_scan = True
                last_sent_ts = 0.0

            is_open = M.is_open()
            trading_day = M.is_trading_day(today, M.holidays())
            mins = now.hour * 60 + now.minute
            is_close_window = trading_day and (15 * 60 + 30 <= mins <= 15 * 60 + 40) and close_sent_day != today

            if not is_open and not is_close_window:
                STATUS["state"] = "waiting for market"
                _WAKE.wait(20)
                continue

            snap, gainers, losers = _top_movers(cfg)
            if not gainers and not losers:
                STATUS["state"] = "waiting for data"
                _WAKE.wait(10)
                continue

            cur_g = [r["sym"] for r in gainers]
            cur_l = [r["sym"] for r in losers]
            now_ts = time.time()
            changed = (set(cur_g) != prev_g) or (set(cur_l) != prev_l)
            due_first = last_sent_ts == 0.0
            due_change = changed and (now_ts - last_sent_ts >= cfg["cooldown_sec"])
            due_summary = now_ts - last_sent_ts >= cfg["summary_sec"]

            if is_close_window or due_first or due_change or due_summary:
                tag = "Market Close" if is_close_window else ("Market Open" if due_first else ("New Top Mover" if due_change else "Update"))
                msg = format_message(snap, gainers, losers, cfg, prev_g=prev_g or None, prev_l=prev_l or None, tag=tag)
                send_telegram(cfg["bot_token"], cfg["chat_id"], msg)
                prev_g, prev_l = set(cur_g), set(cur_l)
                last_sent_ts = now_ts
                if is_close_window:
                    close_sent_day = today
                STATUS["state"] = "active"
                STATUS["last_sent"] = now.strftime("%Y-%m-%d %H:%M:%S IST")
                STATUS["last_error"] = None
                STATUS["sent_count"] += 1
                STATUS["last_gainers"] = cur_g
                STATUS["last_losers"] = cur_l
                log(f"telegram: sent {tag} ({', '.join(cur_g)} / {', '.join(cur_l)})")
            else:
                STATUS["state"] = "active"

            if is_open and cfg["ema_alerts"]:
                from . import ema_scan
                es = ema_scan.scan(tf="5m", lookback=3, min_adx=25.0, strict=True, mtf=True, closed_only=True)
                today_start = now.replace(hour=9, minute=15, second=0, microsecond=0).timestamp()
                fresh = []
                for r in es.get("rows") or []:
                    key = (r["sym"], r["dir"], r["cross_ts"])
                    if key in seen_crosses:
                        continue
                    seen_crosses.add(key)
                    if r["cross_ts"] < today_start:
                        continue
                    if first_ema_scan and (now_ts - r["cross_ts"] > 900):
                        continue
                    fresh.append(r)
                first_ema_scan = False
                if fresh:
                    send_telegram(cfg["bot_token"], cfg["chat_id"], format_ema_message(fresh, tag="5m F&O", nifty_pct=es.get("nifty_pct")))
                    STATUS["last_sent"] = now.strftime("%Y-%m-%d %H:%M:%S IST")
                    STATUS["last_error"] = None
                    STATUS["sent_count"] += 1
                    log(f"telegram: sent EMA 15/50 + ADX ({', '.join(r['sym'] + ' ' + r['dir'] for r in fresh)})")

            if is_open and cfg["orb_alerts"]:
                from . import orb_scan
                today_start = now.replace(hour=9, minute=15, second=0, microsecond=0).timestamp()
                for tf_orb in ("15m", "5m"):
                    osr = orb_scan.scan(tf=tf_orb)
                    fresh_orb = []
                    for r in osr.get("rows") or []:
                        key = (tf_orb, r["sym"], r["dir"], r["sig_ts"])
                        if key in seen_orb:
                            continue
                        seen_orb.add(key)
                        if r["sig_ts"] < today_start or r["status"] not in ("SIGNAL", "ACTIVE"):
                            continue
                        if first_orb_scan and (now_ts - r["sig_ts"] > 1200):
                            continue
                        fresh_orb.append(r)
                    if fresh_orb:
                        send_telegram(cfg["bot_token"], cfg["chat_id"], format_orb_message(fresh_orb, tf=tf_orb, tag="1:1.5 Live", nifty_pct=osr.get("nifty_pct")))
                        STATUS["last_sent"] = now.strftime("%Y-%m-%d %H:%M:%S IST")
                        STATUS["last_error"] = None
                        STATUS["sent_count"] += 1
                        log(f"telegram: sent ORB {tf_orb} ({', '.join(r['sym'] + ' ' + r['dir'] for r in fresh_orb)})")
                first_orb_scan = False

            if is_open and cfg["st_alerts"]:
                from . import st_scan
                today_start = now.replace(hour=9, minute=15, second=0, microsecond=0).timestamp()
                str_res = st_scan.scan(flips_only=True)
                fresh_st = []
                for r in str_res.get("rows") or []:
                    key = (r["sym"], r["dir"], r["sig_ts"])
                    if key in seen_st:
                        continue
                    seen_st.add(key)
                    if r["sig_ts"] < today_start or r["status"] not in ("SIGNAL", "ACTIVE"):
                        continue
                    if first_st_scan and (now_ts - r["sig_ts"] > 900):
                        continue
                    fresh_st.append(r)
                first_st_scan = False
                if fresh_st:
                    send_telegram(cfg["bot_token"], cfg["chat_id"], format_st_message(fresh_st, tag="5m Live", nifty_pct=str_res.get("nifty_pct")))
                    STATUS["last_sent"] = now.strftime("%Y-%m-%d %H:%M:%S IST")
                    STATUS["last_error"] = None
                    STATUS["sent_count"] += 1
                    log(f"telegram: sent ST(10,4) ({', '.join(r['sym'] + ' ' + r['dir'] for r in fresh_st)})")
        except Exception as e:
            STATUS["state"] = "error"
            STATUS["last_error"] = str(e)[:160]
            log(f"telegram: {e}")

        _WAKE.wait(10)


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv or "--test-ema" in sys.argv or "--test-orb" in sys.argv:
        F.STATE["industry"], F.STATE["meta"] = F.industries(), F.fno_list()
        F.cycle(True, False)
        if "--test-ema" in sys.argv:
            print(json.dumps(send_ema_now(tag="5m Test"), indent=2))
        elif "--test-orb" in sys.argv:
            print(json.dumps(send_orb_now(tf="15m", tag="1:1.5 Test"), indent=2))
        else:
            print(json.dumps(send_now(tag="Test Alert"), indent=2))
