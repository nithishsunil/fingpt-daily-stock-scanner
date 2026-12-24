"""Place the scanner's option picks at TradeStation, then attach the exit ladder.

The mode comes from TS_TRADE_TYPE in the properties files or environment (default sim):
    dry-run   preview with /orderconfirm only, nothing is placed
    sim       SIM account: entries and exits
    manage    only finish pending entries (place exits / cancel stale), SIM and LIVE orders
    live      LIVE account; also needs CONFIRM_LIVE=YES
Command-line flags --dry-run, --manage, --live override the property.

Flow: re-quote -> preview -> limit entry (BUYTOOPEN) -> wait for fill -> OCO exits per target
(limit sell at +50% / +100% of the premium, linked to a stop-limit at -70%) -> state saved.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from ts_client import TradeStation, load_properties

load_properties(os.getenv("AUTH_CONFIG", "auth.properties"))
load_properties(os.getenv("SCANNER_CONFIG", "scanner_perplexity.properties"))

ET = ZoneInfo("America/New_York")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output"))
CSV_STEM = os.getenv("CSV_STEM", "fin_perplexity")
STATE_FILE = OUTPUT_DIR / "orders_state.json"
LOG_FILE = OUTPUT_DIR / "orders_log.csv"
KILL_FILE = Path(os.getenv("KILL_FILE", "STOP_TRADING"))

MAX_ORDERS_PER_DAY = int(os.getenv("AUTO_MAX_ORDERS_PER_DAY", "3"))
MAX_TOTAL_RISK = float(os.getenv("AUTO_MAX_TOTAL_RISK", "1500"))  # sum of planned max losses per day
ENTRY_SLIPPAGE_PCT = float(os.getenv("AUTO_ENTRY_SLIPPAGE_PCT", "0.05"))
ENTRY_WAIT_SECONDS = int(os.getenv("AUTO_ENTRY_WAIT_SECONDS", "240"))
STOP_LIMIT_BUFFER = float(os.getenv("AUTO_STOP_LIMIT_BUFFER", "0.15"))  # stop-limit price sits this far below the stop
ENABLE_SPREADS = os.getenv("AUTO_ENABLE_SPREADS", "0") == "1"  # multi-leg schema is untested; keep off until SIM-verified
EXIT_TP1_SHARE = float(os.getenv("EXIT_TP1_SHARE", "0.50"))
TRADE_FROM = datetime.time(9, 35)
TRADE_UNTIL = datetime.time(15, 30)


def tick(x: float) -> float:
    return round(round(x / 0.05) * 0.05, 2) if x >= 0.05 else round(x, 2)


def fnum(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def log(event: str, **kw) -> None:
    stamp = datetime.datetime.now(ET).isoformat(timespec="seconds")
    print(f"[{stamp}] {event} " + " ".join(f"{k}={v}" for k, v in kw.items()))
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "event", "detail"])
        w.writerow([stamp, event, json.dumps(kw, default=str)])


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"orders": []}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def latest_picks() -> list:
    """Rows of the newest scan run in today's picks CSV that carry an option plan."""
    day = datetime.datetime.now(ET).strftime("%Y-%m-%d")
    paths = glob.glob(str(OUTPUT_DIR / f"{CSV_STEM}_picks_{day}.csv"))
    if not paths:
        log("NO_PICKS_FILE", day=day)
        return []
    with open(paths[0], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    last = max(r["run"] for r in rows)
    return [r for r in rows if r["run"] == last and r.get("opt_symbol") and fnum(r.get("limit_price")) > 0
            and int(fnum(r.get("qty"))) >= 1]


# ---------------- order bodies ----------------
def entry_body(ts: TradeStation, row: dict, limit: float, qty: int) -> dict:
    base = {"AccountID": ts.account, "Quantity": str(qty), "OrderType": "Limit", "LimitPrice": f"{limit:.2f}",
            "TimeInForce": {"Duration": "DAY"}, "Route": "Intelligent"}
    if row.get("short_symbol"):
        return {**base, "Symbol": row["symbol"], "Legs": [
            {"Symbol": row["opt_symbol"], "Quantity": "1", "TradeAction": "BUYTOOPEN"},
            {"Symbol": row["short_symbol"], "Quantity": "1", "TradeAction": "SELLTOOPEN"}]}
    return {**base, "Symbol": row["opt_symbol"], "TradeAction": "BUYTOOPEN"}


def close_order(ts: TradeStation, entry: dict, qty: int, order_type: str, price: float) -> dict:
    body = {"AccountID": ts.account, "Quantity": str(qty), "OrderType": order_type,
            "TimeInForce": {"Duration": "GTC"}, "Route": "Intelligent"}
    if order_type == "Limit":
        body["LimitPrice"] = f"{price:.2f}"
    else:  # StopLimit: the limit sits a little below the stop so a fast move still fills
        body["StopPrice"] = f"{price:.2f}"
        body["LimitPrice"] = f"{tick(max(0.05, price * (1 - STOP_LIMIT_BUFFER))):.2f}"
    if entry.get("short_symbol"):
        body["Symbol"] = entry["symbol"]
        body["Legs"] = [
            {"Symbol": entry["opt_symbol"], "Quantity": "1", "TradeAction": "SELLTOCLOSE"},
            {"Symbol": entry["short_symbol"], "Quantity": "1", "TradeAction": "BUYTOCLOSE"}]
    else:
        body["Symbol"] = entry["opt_symbol"]
        body["TradeAction"] = "SELLTOCLOSE"
    return body


def split_qty(filled: int, planned_tp1: int, planned_tp2: int) -> tuple:
    if filled < 2 or planned_tp2 == 0:
        return filled, 0
    tp1 = max(1, min(filled - 1, int(round(filled * EXIT_TP1_SHARE))))
    return tp1, filled - tp1


def place_exits(ts: TradeStation, entry: dict, filled: int, dry: bool) -> list:
    tp1_qty, tp2_qty = split_qty(filled, int(entry["tp1_qty"]), int(entry["tp2_qty"]))
    groups = [(tp1_qty, float(entry["tp1_price"]))] + ([(tp2_qty, float(entry["tp2_price"]))] if tp2_qty else [])
    ids = []
    for qty, target in groups:
        orders = [close_order(ts, entry, qty, "Limit", target),
                  close_order(ts, entry, qty, "StopLimit", float(entry["stop_price"]))]
        if dry:
            log("DRY_EXIT_GROUP", symbol=entry["opt_symbol"], qty=qty, target=target, stop=entry["stop_price"])
            continue
        ids += ts.place_group("OCO", orders)
        log("EXIT_OCO", symbol=entry["opt_symbol"], qty=qty, target=target, stop=entry["stop_price"])
    return ids


# ---------------- entry ----------------
def enter(ts: TradeStation, state: dict, dry: bool) -> None:
    today = datetime.datetime.now(ET).date().isoformat()
    todays = [o for o in state["orders"] if o["date"] == today]
    risk_used = sum(float(o.get("max_loss", 0)) for o in todays)
    slots = MAX_ORDERS_PER_DAY - len(todays)
    if slots <= 0:
        log("DAILY_ORDER_LIMIT", limit=MAX_ORDERS_PER_DAY)
        return
    held = {p.get("Symbol") for p in ts.positions()}
    try:
        bp = fnum(ts.balances().get("BuyingPower"), -1)
    except Exception as exc:
        bp = -1
        log("BALANCE_UNAVAILABLE", error=str(exc)[:120])

    for row in latest_picks():
        if slots <= 0:
            break
        todays = [o for o in state["orders"] if o["date"] == today]
        sym = row["opt_symbol"]
        if any(o["opt_symbol"] == sym and o["date"] == today for o in todays) or row["symbol"] in {o["symbol"] for o in todays}:
            continue
        if row.get("short_symbol") and not ENABLE_SPREADS:
            log("SKIP_SPREAD_DISABLED", ticker=row["symbol"], symbol=sym)
            continue
        if sym in held:
            log("SKIP_ALREADY_HELD", symbol=sym)
            continue
        planned = fnum(row["limit_price"])
        qty = int(fnum(row["qty"]))
        quote_syms = [sym] + ([row["short_symbol"]] if row.get("short_symbol") else [])
        q = ts.quotes(quote_syms)
        try:
            def mid(s):
                bid, ask = fnum(q[s].get("Bid")), fnum(q[s].get("Ask"))
                if bid <= 0 or ask < bid:
                    raise ValueError("no live quote")
                return (bid + ask) / 2
            now_mid = mid(sym) - (mid(row["short_symbol"]) if row.get("short_symbol") else 0)
        except Exception as exc:
            log("SKIP_NO_QUOTE", symbol=sym, error=str(exc)[:100])
            continue
        if now_mid > planned * (1 + ENTRY_SLIPPAGE_PCT):
            log("SKIP_PRICE_MOVED", symbol=sym, planned=planned, now=round(now_mid, 2))
            continue
        limit = tick(min(now_mid, planned * (1 + ENTRY_SLIPPAGE_PCT)))
        cost = limit * 100 * qty
        planned_loss = float(fnum(row.get("max_loss")))
        if bp >= 0 and cost > bp:
            log("SKIP_BUYING_POWER", symbol=sym, cost=round(cost), buying_power=round(bp))
            continue
        if risk_used + planned_loss > MAX_TOTAL_RISK:
            log("SKIP_TOTAL_RISK", symbol=sym, used=round(risk_used), add=round(planned_loss), cap=MAX_TOTAL_RISK)
            continue
        body = entry_body(ts, row, limit, qty)
        try:
            ts.confirm(body)  # preview: raises when the broker would reject it
        except Exception as exc:
            log("CONFIRM_FAILED", symbol=sym, error=str(exc)[:300])
            continue
        if dry:
            log("DRY_RUN_OK", symbol=sym, qty=qty, limit=limit, exits=row.get("exit"))
            place_exits(ts, row, qty, dry=True)
            continue
        order_id = ts.place(body)
        log("ENTRY_PLACED", symbol=sym, qty=qty, limit=limit, order_id=order_id, env="LIVE" if ts.live else "SIM")
        state["orders"].append({
            "date": today, "symbol": row["symbol"], "opt_symbol": sym, "short_symbol": row.get("short_symbol", ""),
            "strategy": row.get("strategy"), "qty": qty, "limit": limit, "entry_id": order_id, "max_loss": planned_loss,
            "tp1_price": row["tp1_price"], "tp2_price": row["tp2_price"], "stop_price": row["stop_price"],
            "tp1_qty": row["tp1_qty"], "tp2_qty": row["tp2_qty"], "placed_at": time.time(),
            "exits_done": False, "exit_ids": [], "filled": 0, "env": "LIVE" if ts.live else "SIM",
        })
        risk_used += planned_loss
        slots -= 1
        save_state(state)


# ---------------- follow-up: exits for fills, cancel stale entries ----------------
def manage(get_ts, state: dict, wait: int, dry: bool) -> None:
    deadline = time.time() + wait
    while True:
        pending = [o for o in state["orders"] if not o["exits_done"]]
        for o in pending:
            live = o.get("env") == "LIVE"
            if live and os.getenv("CONFIRM_LIVE") != "YES":
                log("SKIP_LIVE_ORDER_NO_CONFIRM", order_id=o["entry_id"])
                continue
            ts = get_ts(live)
            try:
                info = ts.order(o["entry_id"])
            except Exception as exc:
                log("STATUS_ERROR", order_id=o["entry_id"], error=str(exc)[:120])
                continue
            status = str(info.get("Status", ""))
            legs = info.get("Legs") or [{}]
            filled = int(fnum(legs[0].get("ExecQuantity"), fnum(info.get("FilledQuantity"))))
            o["filled"] = filled
            stale = time.time() - o["placed_at"] > ENTRY_WAIT_SECONDS
            if status in {"FLL"} or (filled > 0 and stale):
                if status not in {"FLL", "CAN", "OUT", "EXP"}:
                    try:
                        ts.cancel(o["entry_id"])  # stop the remainder from filling after exits are set
                    except Exception as exc:
                        log("CANCEL_FAILED", order_id=o["entry_id"], error=str(exc)[:120])
                o["exit_ids"] = place_exits(ts, o, filled, dry)
                o["exits_done"] = True
                log("ENTRY_FILLED", symbol=o["opt_symbol"], filled=filled, of=o["qty"])
            elif status in {"REJ", "CAN", "OUT", "EXP", "UCN"} or (stale and filled == 0):
                if status not in {"REJ", "CAN", "OUT", "EXP", "UCN"}:
                    try:
                        ts.cancel(o["entry_id"])
                    except Exception as exc:
                        log("CANCEL_FAILED", order_id=o["entry_id"], error=str(exc)[:120])
                o["exits_done"] = True
                log("ENTRY_NOT_FILLED", symbol=o["opt_symbol"], status=status)
        save_state(state)
        if not [o for o in state["orders"] if not o["exits_done"]] or time.time() >= deadline:
            break
        time.sleep(10)


MODES = {"dry-run", "sim", "manage", "live"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manage", action="store_true", help="only process pending entries")
    ap.add_argument("--force", action="store_true", help="ignore the trading-hours window")
    args = ap.parse_args()

    mode = "manage" if args.manage else "dry-run" if args.dry_run else "live" if args.live \
        else os.getenv("TS_TRADE_TYPE", "sim").strip().lower()
    if mode not in MODES:
        raise SystemExit(f"TS_TRADE_TYPE must be one of {sorted(MODES)}, got {mode!r}")

    if KILL_FILE.exists():
        log("KILL_SWITCH", file=str(KILL_FILE))
        return 0
    if mode == "live" and os.getenv("CONFIRM_LIVE") != "YES":
        raise SystemExit("Live trading needs CONFIRM_LIVE=YES in the environment.")

    clients = {}

    def get_ts(live: bool) -> TradeStation:
        if live not in clients:
            clients[live] = TradeStation(live=live)
        return clients[live]

    now = datetime.datetime.now(ET)
    in_window = now.weekday() < 5 and TRADE_FROM <= now.time() <= TRADE_UNTIL
    state = load_state()
    log("START", mode=mode)

    if mode in {"sim", "live", "dry-run"}:
        if in_window or args.force:
            ts = get_ts(mode == "live")
            enter(ts, state, dry=(mode == "dry-run"))
        else:
            log("OUTSIDE_TRADING_WINDOW", now=now.strftime("%H:%M"), window="09:35-15:30 ET")
    if mode != "dry-run":
        manage(get_ts, state, 0 if mode == "manage" else ENTRY_WAIT_SECONDS, False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
