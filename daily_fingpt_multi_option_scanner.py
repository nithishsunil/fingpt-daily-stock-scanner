import csv
import datetime
import html as html_lib
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------- CONFIGURATION ----------------
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "AMD", "AVGO", "JPM", "BAC", "XOM", "UNH", "COST", "NFLX",
]
MIN_PRICE = float(os.getenv("MIN_PRICE", "5.0"))
MIN_AVG_VOL = int(os.getenv("MIN_AVG_VOL", "500000"))
TOP_N = int(os.getenv("TOP_N", "5"))
ACCOUNT_SIZE = float(os.getenv("ACCOUNT_SIZE", "25000"))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", "0.01"))

ENABLE_OPTIONS = os.getenv("ENABLE_OPTIONS", "1") == "1"
OPTION_BUDGET = float(os.getenv("OPTION_BUDGET", str(ACCOUNT_SIZE * RISK_PER_TRADE_PCT)))
MIN_OI = int(os.getenv("MIN_OI", "50"))
MAX_BA_PCT = float(os.getenv("MAX_BA_PCT", "0.15"))
MAX_DEBIT_PCT = float(os.getenv("MAX_DEBIT_PCT", "0.50"))

EQUITY_REPORT_DIR = os.getenv("EQUITY_REPORT_DIR", "reports_equity")
OPTIONS_REPORT_DIR = os.getenv("OPTIONS_REPORT_DIR", "reports_options")
COMBINED_REPORT_DIR = os.getenv("COMBINED_REPORT_DIR", "reports")

ENABLE_FINBERT = os.getenv("ENABLE_FINBERT", "1") == "1"
SENTIMENT_MODEL_ID = os.getenv("SENTIMENT_MODEL_ID", "ProsusAI/finbert")

LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "auto")

PREFERRED_LLM_CANDIDATES = [
    "openrouter/free",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "gpt-4o-mini",
]
OPTION_WIDTHS = [1.0, 2.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0]

ET_TZ = ZoneInfo("America/New_York")
PT_TZ = ZoneInfo("America/Los_Angeles")
REPORT_TZ = PT_TZ


def _report_date() -> datetime.date:
    return datetime.datetime.now(REPORT_TZ).date()


def _num(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _series_1d(df: pd.DataFrame, col: str) -> pd.Series:
    obj = df[col]
    if isinstance(obj, pd.DataFrame):
        obj = obj.iloc[:, 0]
    return pd.to_numeric(obj, errors="coerce")


# ---------------- TECHNICAL INDICATORS ----------------
def compute_technicals(df: pd.DataFrame) -> Dict[str, float]:
    close = _series_1d(df, "Close")
    high = _series_1d(df, "High")
    low = _series_1d(df, "Low")
    vol = _series_1d(df, "Volume")

    aligned = pd.DataFrame(
        {"Close": close, "High": high, "Low": low, "Volume": vol}
    ).dropna(subset=["Close", "High", "Low", "Volume"])
    if len(aligned) < 2:
        raise ValueError("Insufficient valid OHLCV rows")

    c = aligned["Close"]
    h = aligned["High"]
    l = aligned["Low"]
    v = aligned["Volume"]

    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14 = 100 - (100 / (1 + rs))

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(min(14, len(tr))).mean()

    vol_hist = v.iloc[-21:-1] if len(v) > 21 else v.iloc[:-1]
    avg_vol20 = float(vol_hist.mean()) if len(vol_hist) > 0 else 0.0
    last_vol = float(v.iloc[-1])
    rel_vol = (last_vol / avg_vol20) if avg_vol20 > 0 else 0.0
    rv20 = float(c.pct_change().dropna().tail(20).std() * math.sqrt(252)) if len(c) > 2 else 0.0

    price_val = float(c.iloc[-1])
    prev_val = float(c.iloc[-2]) if len(c) >= 2 else price_val
    ema20_val = float(ema20.iloc[-1])
    ema50_val = float(ema50.iloc[-1])
    rsi_val = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0
    macd_val = float(macd.iloc[-1]) if pd.notna(macd.iloc[-1]) else 0.0
    sig_val = float(signal.iloc[-1]) if pd.notna(signal.iloc[-1]) else 0.0
    raw_atr = float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) else 0.0
    atr_val = raw_atr if raw_atr > 0 else max(0.25, round(price_val * 0.02, 2))

    return {
        "price": round(price_val, 2),
        "prev_close": round(prev_val, 2),
        "ema20": round(ema20_val, 2),
        "ema50": round(ema50_val, 2),
        "rsi14": round(rsi_val, 2),
        "macd": round(macd_val, 3),
        "macd_signal": round(sig_val, 3),
        "atr14": round(atr_val, 2),
        "avg_vol20": int(avg_vol20),
        "rel_vol": round(rel_vol, 2),
        "rv20": round(rv20 if math.isfinite(rv20) else 0.0, 4),
    }


def fetch_headlines(ticker: str, max_items: int = 5) -> List[str]:
    try:
        items = yf.Ticker(ticker).news or []
    except Exception:
        return []
    headlines = []
    for item in items[:max_items]:
        title = item.get("title") or item.get("content", {}).get("title")
        if title:
            headlines.append(str(title))
    return headlines


# ---------------- SENTIMENT SCORER ----------------
class SentimentScorer:
    def __init__(self):
        self.pipe = None
        self.engine_name = "fast-keyword"
        self.model_id = "fast-keyword"

        if ENABLE_FINBERT:
            try:
                import torch
                from transformers import pipeline

                device = 0 if torch.cuda.is_available() else -1
                self.pipe = pipeline(
                    "sentiment-analysis",
                    model=SENTIMENT_MODEL_ID,
                    tokenizer=SENTIMENT_MODEL_ID,
                    device=device,
                    truncation=True,
                    max_length=512,
                )
                self.engine_name = f"finbert ({SENTIMENT_MODEL_ID})"
                self.model_id = SENTIMENT_MODEL_ID
            except Exception as exc:
                print(f"Warning: FinBERT unavailable ({exc}). Falling back to keyword scorer.")
                self.pipe = None
                self.engine_name = "fast-keyword (fallback)"
                self.model_id = "fast-keyword (fallback)"

    def _classify_headline_lightweight(self, headline: str) -> str:
        text = headline.lower()
        pos_words = (
            "beat", "beats", "surge", "surges", "upgrade", "bullish",
            "record", "growth", "profit", "outperform",
        )
        neg_words = (
            "miss", "misses", "drop", "drops", "plunge", "downgrade",
            "bearish", "lawsuit", "probe", "cut", "loss",
        )
        p_hits = sum(w in text for w in pos_words)
        n_hits = sum(w in text for w in neg_words)
        if p_hits > n_hits:
            return "positive"
        if n_hits > p_hits:
            return "negative"
        return "neutral"

    def _classify_headlines_finbert(self, headlines: List[str]) -> List[str]:
        results = self.pipe(headlines)
        labels = []
        for item in results:
            lbl = str(item.get("label", "neutral")).lower()
            labels.append(lbl if lbl in {"positive", "negative", "neutral"} else "neutral")
        return labels

    def score_headlines(self, headlines: List[str]) -> Dict[str, object]:
        if not headlines:
            return {
                "raw_score": 0.0,
                "labels": [],
                "summary": "No recent headlines.",
                "engine": "none",
                "model_id": "none",
                "code": "NONE",
            }

        score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        if self.pipe is not None:
            labels = self._classify_headlines_finbert(headlines)
        else:
            labels = [self._classify_headline_lightweight(h) for h in headlines]

        avg_score = sum(score_map[lbl] for lbl in labels) / len(labels)
        pos = labels.count("positive")
        neu = labels.count("neutral")
        neg = labels.count("negative")
        if avg_score >= 0.25:
            news_code = "BULLISH"
        elif avg_score <= -0.25:
            news_code = "BEARISH"
        else:
            news_code = "MIXED"
        return {
            "raw_score": round(avg_score, 2),
            "labels": labels,
            "summary": f"{pos} Positive / {neu} Neutral / {neg} Negative",
            "engine": self.engine_name,
            "model_id": self.model_id,
            "code": news_code,
        }


# ---------------- MULTI-DIRECTION SCORING & RISK RULES ----------------
def _score_direction(
    direction: str,
    tech: Dict[str, float],
    sent: Dict[str, object],
) -> Tuple[float, List[str]]:
    is_bull = direction == "bull"
    raw_sent = float(sent["raw_score"])
    reasons: List[str] = []
    score = 0.0

    aligned_sent = raw_sent if is_bull else -raw_sent
    sent_pts = ((aligned_sent + 1.0) / 2.0) * 30.0
    score += sent_pts
    reasons.append(f"Sentiment ({sent['engine']}): {sent['summary']} ({sent_pts:.1f}/30)")

    trend_pts = 0.0
    if (tech["price"] > tech["ema20"]) if is_bull else (tech["price"] < tech["ema20"]):
        trend_pts += 12.0
        reasons.append("Price above 20 EMA" if is_bull else "Price below 20 EMA")
    if (tech["ema20"] > tech["ema50"]) if is_bull else (tech["ema20"] < tech["ema50"]):
        trend_pts += 12.0
        reasons.append("20 EMA > 50 EMA (bullish trend)" if is_bull else "20 EMA < 50 EMA (bearish trend)")
    if (tech["macd"] > tech["macd_signal"]) if is_bull else (tech["macd"] < tech["macd_signal"]):
        trend_pts += 11.0
        reasons.append("MACD above Signal line" if is_bull else "MACD below Signal line")
    score += trend_pts

    rsi = tech["rsi14"]
    if is_bull:
        if 45 <= rsi <= 68:
            rsi_pts = 20.0
            reasons.append(f"Constructive bull RSI ({rsi})")
        elif 35 <= rsi < 45 or 68 < rsi <= 75:
            rsi_pts = 10.0
            reasons.append(f"Neutral/Extended bull RSI ({rsi})")
        else:
            rsi_pts = 4.0
            reasons.append(f"Extreme RSI caution ({rsi})")
    else:
        if 32 <= rsi <= 55:
            rsi_pts = 20.0
            reasons.append(f"Constructive bear RSI ({rsi})")
        elif 25 <= rsi < 32 or 55 < rsi <= 65:
            rsi_pts = 10.0
            reasons.append(f"Neutral/Extended bear RSI ({rsi})")
        else:
            rsi_pts = 4.0
            reasons.append(f"Extreme RSI caution ({rsi})")
    score += rsi_pts

    rel_vol = tech["rel_vol"]
    vol_pts = min(15.0, max(0.0, (rel_vol / 1.5) * 15.0))
    score += vol_pts
    if rel_vol >= 1.2:
        reasons.append(f"Elevated relative volume ({rel_vol}x)")

    return round(score, 1), reasons


def build_trade_plan(
    ticker: str,
    tech: Dict[str, float],
    sent: Dict[str, object],
    headlines: List[str],
) -> Dict[str, object]:
    bull_score, bull_reasons = _score_direction("bull", tech, sent)
    bear_score, bear_reasons = _score_direction("bear", tech, sent)

    if bull_score >= bear_score:
        chosen_dir = "bull"
        side = "BULL"
        score = bull_score
        reasons = bull_reasons
        bias = "LONG" if score >= 60 else "WATCH"
    else:
        chosen_dir = "bear"
        side = "BEAR"
        score = bear_score
        reasons = bear_reasons
        bias = "SHORT" if score >= 60 else "WATCH"

    sign = 1.0 if chosen_dir == "bull" else -1.0
    entry = tech["price"]
    atr_val = tech["atr14"] if tech["atr14"] > 0 else max(0.25, round(entry * 0.02, 2))
    risk_per_share = max(0.01, round(1.5 * atr_val, 2))
    trigger = round(entry + sign * (0.25 * atr_val), 2)
    stop = round(entry - sign * risk_per_share, 2)
    target1 = round(entry + sign * (2.0 * risk_per_share), 2)
    target2 = round(entry + sign * (3.0 * risk_per_share), 2)
    max_risk_dollars = ACCOUNT_SIZE * RISK_PER_TRADE_PCT
    shares = int(max_risk_dollars // risk_per_share)
    conviction = max(1, min(10, int(round(score / 10.0))))

    return {
        "ticker": ticker,
        "direction": chosen_dir,
        "side": side,
        "confidence_score": score,
        "conviction": conviction,
        "bull_score": bull_score,
        "bear_score": bear_score,
        "bias": bias,
        "price": entry,
        "trigger": trigger,
        "entry": entry,
        "stop_loss": stop,
        "target_1": target1,
        "target_2": target2,
        "risk_reward": "1:2 / 1:3",
        "suggested_shares": shares,
        "technicals": tech,
        "sentiment": sent["summary"],
        "sentiment_model": sent.get("model_id", "none"),
        "news_code": sent.get("code", "MIXED"),
        "headlines": headlines[:3],
        "reasons": reasons,
        "ai_research": "",
        "research_model_used": "deterministic-fallback",
        "research_models_attempted": [],
        "option_trade": None,
        "option_status": "Disabled" if not ENABLE_OPTIONS else "Pending",
    }


# ---------------- OPTION EXECUTION PLANNER ----------------
def _choose_expiry(expirations: Tuple[str, ...]) -> Optional[str]:
    today = _report_date()
    candidates = []
    for exp in expirations:
        try:
            day = datetime.date.fromisoformat(exp)
        except ValueError:
            continue
        dte = (day - today).days
        if 28 <= dte <= 80:
            is_monthly = day.weekday() == 4 and 15 <= day.day <= 21
            candidates.append((not is_monthly, abs(dte - 45), exp))
    return min(candidates)[2] if candidates else None


def _option_mid(row: pd.Series) -> Tuple[Optional[float], Optional[str]]:
    bid = _num(row.get("bid"))
    ask = _num(row.get("ask"))
    oi = int(_num(row.get("openInterest")))
    if bid <= 0 or ask < bid:
        return None, "NO_LIVE_QUOTE"
    mid = (bid + ask) / 2.0
    if oi < MIN_OI:
        return None, f"LOW_OI({oi})"
    spread = ask - bid
    if spread > 0.10 and (spread / mid) > MAX_BA_PCT:
        return None, f"WIDE_BA({spread / mid:.0%})"
    return mid, None


def build_option_plan(pick: Dict[str, object], budget: float) -> Tuple[Optional[Dict[str, object]], str]:
    if not ENABLE_OPTIONS:
        return None, "OPTIONS_DISABLED"
    if budget <= 0:
        return None, "NO_OPTION_BUDGET"

    is_bull = pick["direction"] == "bull"
    price = float(pick["entry"])
    atr = float(pick["technicals"].get("atr14") or max(0.25, price * 0.02))
    rv20 = float(pick["technicals"].get("rv20") or 0.0)
    sign = 1.0 if is_bull else -1.0
    opt_tag = "C" if is_bull else "P"

    try:
        tk = yf.Ticker(str(pick["ticker"]).replace(".", "-"))
        expiry = _choose_expiry(tk.options or ())
        if not expiry:
            return None, "NO_EXPIRY_28_80_DTE"
        chain = tk.option_chain(expiry)
        df = chain.calls if is_bull else chain.puts
        if df is None or df.empty:
            return None, "EMPTY_CHAIN"
        df = df[((df["strike"] * 2) % 1).abs() < 1e-4]
        if df.empty:
            return None, "NO_STANDARD_STRIKES"
    except Exception as exc:
        return None, f"CHAIN_ERR:{exc}"

    rows = {float(r["strike"]): r for _, r in df.iterrows()}
    atm = min(rows.keys(), key=lambda s: abs(s - price))
    long_mid, bad = _option_mid(rows[atm])
    if bad or long_mid is None:
        return None, bad or "ATM_QUOTE_ERR"

    iv = _num(rows[atm].get("impliedVolatility"))
    iv_rv = round(iv / rv20, 2) if (iv > 0 and rv20 > 0) else None
    if iv_rv is None:
        return None, "IV_UNKNOWN"

    stock_sl = round(price - sign * 1.5 * atr, 2)
    stock_tp = round(price + sign * 3.0 * atr, 2)

    single_cost = long_mid * 100.0
    if price < 75.0 and iv_rv <= 1.2 and single_cost <= budget:
        qty = int(budget // single_cost)
        if qty >= 1:
            strategy = "Long Call" if is_bull else "Long Put"
            max_profit = "Unlimited" if is_bull else round((atm - long_mid) * 100.0 * qty)
            return {
                "ticker": pick["ticker"],
                "direction": pick["direction"],
                "bias": pick["bias"],
                "strategy": strategy,
                "expiry": expiry,
                "qty": qty,
                "entry": f"BTO {atm:g}{opt_tag} @ <=${long_mid:.2f}",
                "max_loss": round(single_cost * qty),
                "max_profit": max_profit,
                "iv_rv": iv_rv,
                "exit": f"opt <=${long_mid * 0.5:.2f} or stock stop ${stock_sl:.2f} / target ${stock_tp:.2f}",
            }, "READY"

    if iv_rv > 2.0:
        return None, f"IV_TOO_RICH({iv_rv:.1f}x)"

    strategy = "Bull Call Spread" if is_bull else "Bear Put Spread"
    target_width = max(1.5 * atr, 0.03 * price)
    nearest_idx = min(range(len(OPTION_WIDTHS)), key=lambda i: abs(OPTION_WIDTHS[i] - target_width))
    fail_reason = "NO_SHORT_STRIKE"

    for width in OPTION_WIDTHS[nearest_idx::-1]:
        shorts = [
            s for s in rows
            if sign * (s - atm) > 0 and abs(abs(s - atm) - width) <= max(0.5, width * 0.25)
        ]
        if not shorts:
            continue
        short = min(shorts, key=lambda s: abs(abs(s - atm) - width))
        short_mid, short_bad = _option_mid(rows[short])
        if short_bad or short_mid is None:
            fail_reason = short_bad or "SHORT_QUOTE_ERR"
            continue
        real_width = abs(short - atm)
        debit = long_mid - short_mid
        if debit <= 0.10 or debit > real_width * MAX_DEBIT_PCT:
            fail_reason = f"DEBIT({debit:.2f}/{real_width:g})"
            continue
        cost_per_spread = debit * 100.0
        if cost_per_spread > budget:
            fail_reason = f"OVER_BUDGET(${cost_per_spread:.0f})"
            continue
        qty = int(budget // cost_per_spread)
        if qty < 1:
            fail_reason = "QTY_ZERO"
            continue
        capped_tp = min(stock_tp, short) if is_bull else max(stock_tp, short)
        return {
            "ticker": pick["ticker"],
            "direction": pick["direction"],
            "bias": pick["bias"],
            "strategy": strategy,
            "expiry": expiry,
            "qty": qty,
            "entry": f"BTO {atm:g}{opt_tag} / STO {short:g}{opt_tag} @ <=${debit:.2f}",
            "max_loss": round(cost_per_spread * qty),
            "max_profit": round((real_width - debit) * 100.0 * qty),
            "iv_rv": iv_rv,
            "exit": (
                f"spread >=${debit + 0.6 * (real_width - debit):.2f} or <=${debit * 0.5:.2f}; "
                f"stock stop ${stock_sl:.2f} or target ${capped_tp:.2f}"
            ),
        }, "READY"

    return None, fail_reason


# ---------------- DYNAMIC MODEL RESOLVER & AI RESEARCH ----------------
def _derive_models_url(chat_completions_url: str) -> str:
    parsed = urllib.parse.urlparse(chat_completions_url.strip())
    path = parsed.path
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")] + "/models"
    elif not path.endswith("/models"):
        path = path.rstrip("/") + "/models"
    return urllib.parse.urlunparse(parsed._replace(path=path, query="", fragment=""))


def resolve_model_candidates(api_url: str, api_key: str, configured_model: str) -> List[str]:
    cleaned = (configured_model or "").strip()
    if cleaned and cleaned.lower() != "auto":
        return [cleaned] + [m for m in PREFERRED_LLM_CANDIDATES if m != cleaned]

    candidates: List[str] = []
    models_url = _derive_models_url(api_url)
    req = urllib.request.Request(
        models_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "fingpt-daily-stock-scanner/1.0",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            raw_items = payload.get("data") or payload.get("models") or []
            available_ids = [
                str(item.get("id") or item.get("name"))
                for item in raw_items
                if isinstance(item, dict) and (item.get("id") or item.get("name"))
            ]

            for pref in PREFERRED_LLM_CANDIDATES:
                if pref in available_ids and pref not in candidates:
                    candidates.append(pref)

            skip_tokens = (
                "embed", "rerank", "whisper", "tts",
                "audio", "transcribe", "image", "moderation",
            )
            for mid in available_ids:
                low = mid.lower()
                if not any(tok in low for tok in skip_tokens) and mid not in candidates:
                    candidates.append(mid)
                    if len(candidates) >= 6:
                        break
    except Exception:
        pass

    for pref in PREFERRED_LLM_CANDIDATES:
        if pref not in candidates:
            candidates.append(pref)

    return candidates


def _fallback_research_note(pick: Dict[str, object], note_prefix: str = "") -> str:
    tech = pick["technicals"]
    headlines_list = pick.get("headlines") or []
    hl_text = "; ".join(headlines_list) if headlines_list else "No recent headlines."
    prefix = f"{note_prefix} " if note_prefix else ""
    opt = pick.get("option_trade") or {}
    opt_text = (
        f" Option Plan: {opt.get('strategy')} ({opt.get('entry')}, exp {opt.get('expiry')}, "
        f"qty {opt.get('qty')}, max loss ${opt.get('max_loss')})."
        if isinstance(opt, dict)
        else f" Option Status: {pick.get('option_status')}."
    )
    return (
        f"{prefix}Bias {pick['bias']} ({pick['confidence_score']}/100). "
        f"Catalyst & News: {pick['sentiment']} across recent headlines ({hl_text}). "
        f"Technicals: Price ${tech['price']} vs EMA20 ${tech['ema20']} / EMA50 ${tech['ema50']}, "
        f"RSI {tech['rsi14']}, MACD {tech['macd']}/{tech['macd_signal']}, RelVol {tech['rel_vol']}x. "
        f"Risk Plan: Stop ${pick['stop_loss']} (1.5x ATR ${tech['atr14']}), "
        f"T1 ${pick['target_1']}, T2 ${pick['target_2']}.{opt_text}"
    )


def generate_ai_research(
    pick: Dict[str, object],
    model_candidates: Optional[List[str]] = None,
) -> Tuple[str, str, List[str]]:
    if not LLM_API_URL or not LLM_API_KEY:
        return _fallback_research_note(pick), "deterministic-fallback", []

    candidates = model_candidates or resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
    attempted = candidates[:4]
    tech = pick["technicals"]
    headlines_list = pick.get("headlines") or []
    opt = pick.get("option_trade") or {}
    opt_summary = (
        f"{opt.get('strategy')} {opt.get('entry')} exp {opt.get('expiry')} qty {opt.get('qty')}"
        if isinstance(opt, dict)
        else str(pick.get("option_status") or "None")
    )
    prompt = (
        f"Write a concise 3-bullet research note (Catalyst/News, Technical Setup, Key Risk) "
        f"for {pick['ticker']} ({pick['bias']}, score {pick['confidence_score']}/100). "
        f"Price ${pick['price']}, Trigger ${pick['trigger']}, Stop ${pick['stop_loss']}, T1 ${pick['target_1']}, T2 ${pick['target_2']}, "
        f"EMA20 ${tech['ema20']}, EMA50 ${tech['ema50']}, RSI {tech['rsi14']}, "
        f"RelVol {tech['rel_vol']}x, ATR ${tech['atr14']}, Sentiment: {pick['sentiment']}, "
        f"Option Plan: {opt_summary}. "
        f"Headlines: {'; '.join(headlines_list)}"
    )

    last_error = ""
    for model_id in attempted:
        payload = json.dumps({
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a concise, objective equity & options research assistant. Keep it factual and brief.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 240,
        }).encode("utf-8")

        req = urllib.request.Request(
            LLM_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {LLM_API_KEY}",
                "User-Agent": "fingpt-daily-stock-scanner/1.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                if content:
                    return f"[{model_id}] {content}", model_id, attempted
                last_error = f"{model_id}: empty response"
        except urllib.error.HTTPError as exc:
            last_error = f"{model_id}: HTTP {exc.code}"
        except Exception as exc:
            last_error = f"{model_id}: {exc}"

    return (
        _fallback_research_note(pick, f"[LLM fallback ({last_error})]"),
        f"deterministic-fallback ({last_error})",
        attempted,
    )


# ---------------- REPORTING (JSON, CSV, COMBINED TABLE HTML) ----------------
def _format_run_timestamp() -> str:
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_et = now_utc.astimezone(ET_TZ)
    now_pt = now_utc.astimezone(PT_TZ)
    return f"Run {now_et.strftime('%Y-%m-%d %H:%M:%S')} ET ({now_pt.strftime('%H:%M:%S')} PT)"


def _short_reason(pick: Dict[str, object]) -> str:
    headlines = pick.get("headlines") or []
    if headlines:
        return str(headlines[0])
    reasons = pick.get("reasons") or []
    return "; ".join(str(r) for r in reasons[:2])


def _option_cell_text(pick: Dict[str, object]) -> str:
    opt = pick.get("option_trade")
    if isinstance(opt, dict):
        return (
            f"{opt.get('strategy')}: {opt.get('entry')} "
            f"(exp {opt.get('expiry')}, x{opt.get('qty')}, max loss ${opt.get('max_loss')})"
        )
    status = str(pick.get("option_status") or "NONE")
    return f"no option trade: {status}"


def save_combined_html_report(
    picks: List[Dict[str, object]],
    out_dir: str = COMBINED_REPORT_DIR,
    universe_count: int = len(UNIVERSE),
    shortlisted_count: int = 0,
    sentiment_model_label: str = "none",
    research_models_label: str = "deterministic-fallback",
) -> Path:
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    date_str = _report_date().isoformat()
    run_label = _format_run_timestamp()

    ready_options = [
        p["option_trade"] for p in picks if isinstance(p.get("option_trade"), dict)
    ]

    pills = [
        f"risk/trade ${ACCOUNT_SIZE * RISK_PER_TRADE_PCT:.0f}, budget/opt ${OPTION_BUDGET:.0f}",
        f"sentiment model: {html_lib.escape(sentiment_model_label)}",
        f"research model: {html_lib.escape(research_models_label)}",
        f"scanned {universe_count}, shortlisted {shortlisted_count}",
        f"min OI {MIN_OI}, max B/A {MAX_BA_PCT * 100:.0f}%",
    ]
    pills_html = "".join(f'<span class="pill">{p}</span>' for p in pills)

    rows_html_list = []
    for p in picks:
        ticker_esc = html_lib.escape(str(p.get("ticker", "")))
        side_str = str(p.get("side") or ("BULL" if p.get("direction") == "bull" else "BEAR"))
        side_cls = "side-bull" if side_str == "BULL" else "side-bear"
        price_val = _num(p.get("price", p.get("entry")))
        trig_val = _num(p.get("trigger", p.get("entry")))
        stop_val = _num(p.get("stop_loss"))
        targ_val = _num(p.get("target_1"))
        score_val = _num(p.get("confidence_score"))
        news_esc = html_lib.escape(str(p.get("news_code") or "MIXED"))
        conv_val = int(_num(p.get("conviction"), 5))
        reason_esc = html_lib.escape(_short_reason(p))
        opt_text = _option_cell_text(p)
        opt_cls = "opt-ready" if isinstance(p.get("option_trade"), dict) else "opt-none"
        opt_esc = html_lib.escape(opt_text)
        model_esc = html_lib.escape(str(p.get("research_model_used") or "deterministic-fallback"))

        rows_html_list.append(
            "<tr>"
            f'<td class="mono bold">{ticker_esc}</td>'
            f'<td><span class="{side_cls}">{html_lib.escape(side_str)}</span></td>'
            f'<td class="num">{price_val:.2f}</td>'
            f'<td class="num">{trig_val:.2f}</td>'
            f'<td class="num">{stop_val:.2f}</td>'
            f'<td class="num">{targ_val:.2f}</td>'
            f'<td class="num bold">{score_val:.1f}</td>'
            f'<td><span class="news-tag">{news_esc}</span></td>'
            f'<td class="num">{conv_val}</td>'
            f'<td class="reason-col">{reason_esc}<div class="model-sub">AI model: {model_esc}</div></td>'
            f'<td class="{opt_cls}">{opt_esc}</td>'
            "</tr>"
        )

    if ready_options:
        opt_items = []
        for o in ready_options:
            opt_items.append(
                "<li><strong>"
                + html_lib.escape(str(o.get("ticker", "")))
                + "</strong> — "
                + html_lib.escape(str(o.get("strategy", "")))
                + " | Entry: <code>"
                + html_lib.escape(str(o.get("entry", "")))
                + "</code> | Exp: <code>"
                + html_lib.escape(str(o.get("expiry", "")))
                + f"</code> | Qty: <strong>{o.get('qty')}</strong> | Max Loss: <strong>${o.get('max_loss')}</strong> | Max Profit: <strong>${o.get('max_profit')}</strong></li>"
            )
        options_section_html = "<ul>" + "".join(opt_items) + "</ul>"
    else:
        options_section_html = '<p class="empty-note">None built.</p>'

    rows_joined = "\n".join(rows_html_list)
    title_esc = html_lib.escape(f"Scanner report {date_str}")
    run_esc = html_lib.escape(run_label)

    html_doc = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px; background: #f1f5f9; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    .wrap { max-width: 1280px; margin: 0 auto; }
    h1 { margin: 0 0 4px; font-size: 1.55rem; font-weight: 700; color: #0f172a; }
    .tz-note { margin: 0 0 18px; font-size: 0.78rem; color: #64748b; }
    .panel { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
    .run-title { margin: 0 0 10px; font-size: 1.05rem; font-weight: 700; color: #0f172a; }
    .pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
    .pill { background: #f8fafc; border: 1px solid #e2e8f0; color: #475569; border-radius: 999px; padding: 3px 9px; font-size: 0.73rem; }
    h2.sec { margin: 0 0 10px; font-size: 0.95rem; font-weight: 700; color: #0f172a; }
    .tbl-wrap { overflow-x: auto; border-radius: 6px; border: 1px solid #e2e8f0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; background: #ffffff; }
    thead th { background: #0f172a; color: #f8fafc; font-weight: 600; text-align: left; padding: 9px 10px; white-space: nowrap; }
    tbody td { padding: 9px 10px; border-top: 1px solid #e2e8f0; vertical-align: top; color: #1e293b; }
    tbody tr:hover { background: #f8fafc; }
    .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; }
    .bold { font-weight: 700; }
    .side-bull { color: #15803d; font-weight: 700; font-size: 0.76rem; }
    .side-bear { color: #b91c1c; font-weight: 700; font-size: 0.76rem; }
    .news-tag { background: #f1f5f9; border: 1px solid #cbd5e1; color: #334155; border-radius: 4px; padding: 2px 6px; font-size: 0.7rem; font-weight: 600; white-space: nowrap; }
    .reason-col { min-width: 240px; line-height: 1.38; color: #334155; }
    .model-sub { margin-top: 4px; font-size: 0.72rem; color: #64748b; }
    .opt-none { color: #c2410c; font-style: italic; font-size: 0.78rem; }
    .opt-ready { color: #15803d; font-weight: 600; font-size: 0.78rem; }
    .opt-box { margin-top: 16px; }
    .empty-note { margin: 0; font-size: 0.84rem; color: #64748b; }
    .opt-box ul { margin: 0; padding-left: 18px; font-size: 0.84rem; line-height: 1.5; }
    .footer-note { margin-top: 14px; font-size: 0.76rem; color: #64748b; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>__TITLE__</h1>
    <p class="tz-note">Times: New York (ET) with Pacific (PT) in brackets. Combined stock &amp; option execution report.</p>
    <section class="panel">
      <div class="run-title">__RUN_LABEL__</div>
      <div class="pills">__PILLS__</div>
      <h2 class="sec">Stock picks (__PICKS_COUNT__)</h2>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>ticker</th>
              <th>side</th>
              <th class="num">price</th>
              <th class="num">trigger</th>
              <th class="num">stop</th>
              <th class="num">target</th>
              <th class="num">score</th>
              <th>news</th>
              <th class="num">conv</th>
              <th>reason</th>
              <th>option trade</th>
            </tr>
          </thead>
          <tbody>
__ROWS__
          </tbody>
        </table>
      </div>
      <div class="opt-box">
        <h2 class="sec">Option trades (__OPTS_COUNT__)</h2>
        __OPTIONS_SECTION__
      </div>
    </section>
    <p class="footer-note">Disclaimer: Automated scans, multi-direction scores, option plans, and AI research notes are for research and informational purposes only and are not financial or investment advice.</p>
  </div>
</body>
</html>"""

    html_doc = (
        html_doc.replace("__TITLE__", title_esc)
        .replace("__RUN_LABEL__", run_esc)
        .replace("__PILLS__", pills_html)
        .replace("__ROWS__", rows_joined)
        .replace("__OPTIONS_SECTION__", options_section_html)
        .replace("__PICKS_COUNT__", str(len(picks)))
        .replace("__OPTS_COUNT__", str(len(ready_options)))
    )
    out_path = target_dir / f"combined_scan_{date_str}.html"
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def save_equity_report(picks: List[Dict[str, object]], out_dir: str = EQUITY_REPORT_DIR) -> Tuple[Path, Path]:
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    date_str = _report_date().isoformat()
    equity_records = [
        {k: v for k, v in p.items() if k not in ("option_trade", "option_status")}
        for p in picks
    ]
    json_path = target_dir / f"equity_scan_{date_str}.json"
    json_path.write_text(json.dumps(equity_records, indent=2), encoding="utf-8")

    csv_path = target_dir / f"equity_scan_{date_str}.csv"
    fieldnames = [
        "rank",
        "ticker",
        "side",
        "bias",
        "confidence_score",
        "conviction",
        "bull_score",
        "bear_score",
        "price",
        "trigger",
        "stop_loss",
        "target_1",
        "target_2",
        "suggested_shares",
        "news_code",
        "sentiment",
        "sentiment_model",
        "research_model_used",
        "rsi14",
        "rel_vol",
        "atr14",
        "ema20",
        "ema50",
        "headline_1",
        "ai_research",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, p in enumerate(equity_records, 1):
            tech = p.get("technicals") or {}
            headlines = p.get("headlines") or []
            writer.writerow({
                "rank": i,
                "ticker": p.get("ticker", ""),
                "side": p.get("side", ""),
                "bias": p.get("bias", ""),
                "confidence_score": p.get("confidence_score", ""),
                "conviction": p.get("conviction", ""),
                "bull_score": p.get("bull_score", ""),
                "bear_score": p.get("bear_score", ""),
                "price": p.get("price", ""),
                "trigger": p.get("trigger", ""),
                "stop_loss": p.get("stop_loss", ""),
                "target_1": p.get("target_1", ""),
                "target_2": p.get("target_2", ""),
                "suggested_shares": p.get("suggested_shares", ""),
                "news_code": p.get("news_code", ""),
                "sentiment": p.get("sentiment", ""),
                "sentiment_model": p.get("sentiment_model", ""),
                "research_model_used": p.get("research_model_used", ""),
                "rsi14": tech.get("rsi14", ""),
                "rel_vol": tech.get("rel_vol", ""),
                "atr14": tech.get("atr14", ""),
                "ema20": tech.get("ema20", ""),
                "ema50": tech.get("ema50", ""),
                "headline_1": headlines[0] if headlines else "",
                "ai_research": p.get("ai_research", ""),
            })
    return json_path, csv_path


def save_options_report(picks: List[Dict[str, object]], out_dir: str = OPTIONS_REPORT_DIR) -> Tuple[Path, Path]:
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    date_str = _report_date().isoformat()
    option_records = []
    for p in picks:
        opt = p.get("option_trade")
        option_records.append({
            "ticker": p.get("ticker"),
            "side": p.get("side"),
            "bias": p.get("bias"),
            "confidence_score": p.get("confidence_score"),
            "price": p.get("price"),
            "trigger": p.get("trigger"),
            "stop_loss": p.get("stop_loss"),
            "target_1": p.get("target_1"),
            "target_2": p.get("target_2"),
            "sentiment_model": p.get("sentiment_model"),
            "research_model_used": p.get("research_model_used"),
            "option_status": p.get("option_status") or "NO_OPTION",
            "option_trade": opt if isinstance(opt, dict) else None,
        })
    json_path = target_dir / f"options_execution_{date_str}.json"
    json_path.write_text(json.dumps(option_records, indent=2), encoding="utf-8")

    csv_path = target_dir / f"options_execution_{date_str}.csv"
    fieldnames = [
        "rank",
        "ticker",
        "side",
        "bias",
        "confidence_score",
        "stock_price",
        "trigger",
        "stop_loss",
        "target_1",
        "target_2",
        "sentiment_model",
        "research_model_used",
        "option_status",
        "strategy",
        "expiry",
        "qty",
        "option_entry",
        "max_loss",
        "max_profit",
        "iv_rv",
        "exit_rule",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, rec in enumerate(option_records, 1):
            opt = rec.get("option_trade")
            is_opt = isinstance(opt, dict)
            writer.writerow({
                "rank": i,
                "ticker": rec.get("ticker", ""),
                "side": rec.get("side", ""),
                "bias": rec.get("bias", ""),
                "confidence_score": rec.get("confidence_score", ""),
                "stock_price": rec.get("price", ""),
                "trigger": rec.get("trigger", ""),
                "stop_loss": rec.get("stop_loss", ""),
                "target_1": rec.get("target_1", ""),
                "target_2": rec.get("target_2", ""),
                "sentiment_model": rec.get("sentiment_model", ""),
                "research_model_used": rec.get("research_model_used", ""),
                "option_status": "READY" if is_opt else (rec.get("option_status") or "NO_OPTION"),
                "strategy": opt.get("strategy", "") if is_opt else "",
                "expiry": opt.get("expiry", "") if is_opt else "",
                "qty": opt.get("qty", "") if is_opt else "",
                "option_entry": opt.get("entry", "") if is_opt else "",
                "max_loss": opt.get("max_loss", "") if is_opt else "",
                "max_profit": opt.get("max_profit", "") if is_opt else "",
                "iv_rv": opt.get("iv_rv", "") if is_opt else "",
                "exit_rule": opt.get("exit", "") if is_opt else "",
            })
    return json_path, csv_path


def save_reports(
    picks: List[Dict[str, object]],
    universe_count: int = len(UNIVERSE),
    shortlisted_count: int = 0,
    sentiment_model_label: str = "none",
    research_models_label: str = "deterministic-fallback",
) -> None:
    eq_json, eq_csv = save_equity_report(picks, EQUITY_REPORT_DIR)
    opt_json, opt_csv = save_options_report(picks, OPTIONS_REPORT_DIR)
    comb_html = save_combined_html_report(
        picks,
        out_dir=COMBINED_REPORT_DIR,
        universe_count=universe_count,
        shortlisted_count=shortlisted_count,
        sentiment_model_label=sentiment_model_label,
        research_models_label=research_models_label,
    )
    print(f"Saved Combined HTML report: {comb_html}")
    print(f"Saved Equity reports: {eq_csv}, {eq_json}")
    print(f"Saved Options reports: {opt_csv}, {opt_json}")


def run_daily_scan() -> None:
    candidates = []
    for ticker in UNIVERSE:
        try:
            df = yf.download(ticker, period="3mo", interval="1d", progress=False, auto_adjust=True)
            if df is None or len(df) < 10:
                continue
            tech = compute_technicals(df)
            if tech["price"] < MIN_PRICE or tech["avg_vol20"] < MIN_AVG_VOL:
                continue
            candidates.append((ticker, tech, fetch_headlines(ticker)))
        except Exception as exc:
            print(f"Warning: skipping {ticker} during market scan: {exc}")

    scorer = SentimentScorer()
    plans = [
        build_trade_plan(t, tech, scorer.score_headlines(hl), hl)
        for t, tech, hl in candidates
    ]
    plans.sort(key=lambda x: x["confidence_score"], reverse=True)
    top_picks = plans[:TOP_N]

    for pick in top_picks:
        try:
            opt_plan, opt_status = build_option_plan(pick, OPTION_BUDGET)
        except Exception as exc:
            opt_plan, opt_status = None, f"OPT_ERR:{exc}"
        pick["option_trade"] = opt_plan
        pick["option_status"] = opt_status

    model_candidates = (
        resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
        if (LLM_API_URL and LLM_API_KEY)
        else []
    )
    used_models: List[str] = []
    for pick in top_picks:
        note, model_used, attempted = generate_ai_research(pick, model_candidates=model_candidates)
        pick["ai_research"] = note
        pick["research_model_used"] = model_used
        pick["research_models_attempted"] = attempted
        if model_used not in used_models:
            used_models.append(model_used)

    research_models_label = ", ".join(used_models) if used_models else "deterministic-fallback"
    save_reports(
        top_picks,
        universe_count=len(UNIVERSE),
        shortlisted_count=len(candidates),
        sentiment_model_label=scorer.model_id,
        research_models_label=research_models_label,
    )
    print(f"AI Models Used -> Sentiment: {scorer.model_id} | Research: {research_models_label}")
    for p in top_picks:
        opt_str = (
            f"{p['option_trade']['strategy']} ({p['option_trade']['entry']})"
            if isinstance(p.get("option_trade"), dict)
            else f"NoOpt:{p.get('option_status')}"
        )
        print(
            f"[{p['side']}] {p['ticker']} | Score: {p['confidence_score']} | "
            f"Price: ${p['price']} | Trig: ${p['trigger']} | Stop: ${p['stop_loss']} | "
            f"T1: ${p['target_1']} | AI: {p['research_model_used']} | {opt_str}"
        )


if __name__ == "__main__":
    run_daily_scan()
