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


def _num(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


# ---------------- TECHNICAL INDICATORS ----------------
def compute_technicals(df: pd.DataFrame) -> Dict[str, float]:
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    vol = df["Volume"].squeeze()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14 = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    avg_vol20 = vol.iloc[-21:-1].mean()
    last_vol = float(vol.iloc[-1])
    rel_vol = last_vol / float(avg_vol20) if avg_vol20 > 0 else 0.0
    rv20 = float(close.pct_change().tail(20).std() * math.sqrt(252))

    return {
        "price": round(float(close.iloc[-1]), 2),
        "prev_close": round(float(close.iloc[-2]), 2),
        "ema20": round(float(ema20.iloc[-1]), 2),
        "ema50": round(float(ema50.iloc[-1]), 2),
        "rsi14": round(float(rsi14.iloc[-1]), 2),
        "macd": round(float(macd.iloc[-1]), 3),
        "macd_signal": round(float(signal.iloc[-1]), 3),
        "atr14": round(float(atr14.iloc[-1]), 2),
        "avg_vol20": int(avg_vol20),
        "rel_vol": round(rel_vol, 2),
        "rv20": round(rv20, 4),
    }


def fetch_headlines(ticker: str, max_items: int = 5) -> List[str]:
    items = yf.Ticker(ticker).news or []
    headlines = []
    for item in items[:max_items]:
        title = item.get("title") or item.get("content", {}).get("title")
        if title:
            headlines.append(title)
    return headlines


# ---------------- SENTIMENT SCORER ----------------
class SentimentScorer:
    def __init__(self):
        self.pipe = None
        self.engine_name = "fast-keyword"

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
            except Exception as exc:
                print(f"Warning: FinBERT unavailable ({exc}). Falling back to keyword scorer.")
                self.pipe = None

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
        return {
            "raw_score": round(avg_score, 2),
            "labels": labels,
            "summary": f"{pos} Positive / {neu} Neutral / {neg} Negative",
            "engine": self.engine_name,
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
        score = bull_score
        reasons = bull_reasons
        bias = "LONG" if score >= 60 else "WATCH"
    else:
        chosen_dir = "bear"
        score = bear_score
        reasons = bear_reasons
        bias = "SHORT" if score >= 60 else "WATCH"

    sign = 1.0 if chosen_dir == "bull" else -1.0
    entry = tech["price"]
    atr_val = tech["atr14"] if tech["atr14"] > 0 else max(0.25, round(entry * 0.02, 2))
    risk_per_share = max(0.01, round(1.5 * atr_val, 2))
    stop = round(entry - sign * risk_per_share, 2)
    target1 = round(entry + sign * (2.0 * risk_per_share), 2)
    target2 = round(entry + sign * (3.0 * risk_per_share), 2)
    max_risk_dollars = ACCOUNT_SIZE * RISK_PER_TRADE_PCT
    shares = int(max_risk_dollars // risk_per_share)

    return {
        "ticker": ticker,
        "direction": chosen_dir,
        "confidence_score": score,
        "bull_score": bull_score,
        "bear_score": bear_score,
        "bias": bias,
        "entry": entry,
        "stop_loss": stop,
        "target_1": target1,
        "target_2": target2,
        "risk_reward": "1:2 / 1:3",
        "suggested_shares": shares,
        "technicals": tech,
        "sentiment": sent["summary"],
        "headlines": headlines[:3],
        "reasons": reasons,
        "ai_research": "",
        "option_trade": None,
        "option_status": "Disabled" if not ENABLE_OPTIONS else "Pending",
    }


# ---------------- OPTION EXECUTION PLANNER ----------------
def _choose_expiry(expirations: Tuple[str, ...]) -> Optional[str]:
    today = datetime.date.today()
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
) -> str:
    if not LLM_API_URL or not LLM_API_KEY:
        return _fallback_research_note(pick)

    candidates = model_candidates or resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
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
        f"Entry ${pick['entry']}, Stop ${pick['stop_loss']}, T1 ${pick['target_1']}, T2 ${pick['target_2']}, "
        f"EMA20 ${tech['ema20']}, EMA50 ${tech['ema50']}, RSI {tech['rsi14']}, "
        f"RelVol {tech['rel_vol']}x, ATR ${tech['atr14']}, Sentiment: {pick['sentiment']}, "
        f"Option Plan: {opt_summary}. "
        f"Headlines: {'; '.join(headlines_list)}"
    )

    last_error = ""
    for model_id in candidates[:4]:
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
                    return f"[{model_id}] {content}"
                last_error = f"{model_id}: empty response"
        except urllib.error.HTTPError as exc:
            last_error = f"{model_id}: HTTP {exc.code}"
        except Exception as exc:
            last_error = f"{model_id}: {exc}"

    return _fallback_research_note(pick, f"[LLM fallback ({last_error})]")


# ---------------- REPORTING (JSON, MD, HTML) ----------------
def _badge_class(bias: str) -> str:
    low = bias.lower()
    if low == "long":
        return "long"
    if low == "short":
        return "short"
    return "watch"


def _write_html(title: str, subtitle: str, cards_html: str, out_path: Path) -> None:
    page = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.75rem; }
    .sub { color: #94a3b8; margin-bottom: 24px; font-size: 0.9rem; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 18px; }
    .card-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .card-header > div:first-child { display: flex; align-items: center; gap: 10px; }
    .card-header h2 { margin: 0; font-size: 1.3rem; }
    .rank { color: #94a3b8; font-weight: 600; }
    .badge { padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
    .badge.long { background: #14532d; color: #86efac; }
    .badge.short { background: #7f1d1d; color: #fca5a5; }
    .badge.watch { background: #713f12; color: #fde047; }
    .score { font-size: 0.95rem; color: #cbd5e1; }
    .levels { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; background: #0f172a; padding: 12px; border-radius: 8px; margin-bottom: 14px; }
    .levels div span { display: block; font-size: 0.75rem; color: #94a3b8; }
    .levels div strong { font-size: 1rem; color: #f8fafc; }
    .metrics { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 14px; }
    .section { margin-top: 12px; }
    .section h3 { margin: 0 0 6px; font-size: 0.95rem; color: #93c5fd; }
    .section p, .section ul { margin: 0; font-size: 0.9rem; line-height: 1.45; }
    .section ul { padding-left: 18px; }
    .disclaimer { margin-top: 24px; font-size: 0.8rem; color: #94a3b8; }
  </style>
</head>
<body>
  <div class="container">
    <h1>__TITLE__</h1>
    <div class="sub">__SUBTITLE__</div>
    __CARDS__
    <p class="disclaimer">Disclaimer: Automated scans, multi-direction scores, option plans, and AI research notes are for research and informational purposes only and are not financial advice.</p>
  </div>
</body>
</html>"""
    page = page.replace("__TITLE__", html_lib.escape(title)).replace("__SUBTITLE__", html_lib.escape(subtitle)).replace("__CARDS__", cards_html)
    out_path.write_text(page, encoding="utf-8")


def save_equity_report(picks: List[Dict[str, object]], out_dir: str = EQUITY_REPORT_DIR) -> Tuple[Path, Path, Path]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    date_str = datetime.date.today().isoformat()

    equity_records = [
        {k: v for k, v in p.items() if k not in ("option_trade", "option_status")}
        for p in picks
    ]
    json_path = Path(out_dir) / f"equity_scan_{date_str}.json"
    json_path.write_text(json.dumps(equity_records, indent=2), encoding="utf-8")

    md_lines = [f"# FinGPT Multi-Direction Equity Report — {date_str}", ""]
    cards = []
    for i, p in enumerate(equity_records, 1):
        tech = p["technicals"]
        headlines_md = "\n".join(f"  - {h}" for h in (p.get("headlines") or [])) or "  - None"
        md_lines.append(f"## {i}. {p['ticker']} — {p['bias']} (Score: {p['confidence_score']}/100 | Bull {p.get('bull_score')} / Bear {p.get('bear_score')})")
        md_lines.append(f"- **Entry:** ${p['entry']} | **Stop:** ${p['stop_loss']} | **Targets:** ${p['target_1']} (T1) / ${p['target_2']} (T2) | **R:R:** {p['risk_reward']} | **Stock Size:** {p['suggested_shares']} sh")
        md_lines.append(f"- **Sentiment:** {p['sentiment']} | **RSI:** {tech['rsi14']} | **RelVol:** {tech['rel_vol']}x | **ATR:** ${tech['atr14']}")
        md_lines.append("- **Reasons:** " + "; ".join(p["reasons"]))
        md_lines.append(f"- **AI Research:** {p['ai_research']}")
        md_lines.append("- **Recent Headlines:**")
        md_lines.append(headlines_md)
        md_lines.append("")

        headlines_html = "".join(
            f'<li>{html_lib.escape(str(h))}</li>' for h in (p.get("headlines") or [])
        ) or "<li>No recent headlines.</li>"
        reasons_html = "".join(
            f'<li>{html_lib.escape(str(r))}</li>' for r in (p.get("reasons") or [])
        )
        t_esc = html_lib.escape(str(p["ticker"]))
        b_esc = html_lib.escape(str(p["bias"]))
        b_cls = _badge_class(str(p["bias"]))
        s_esc = html_lib.escape(str(p["sentiment"]))
        ai_esc = html_lib.escape(str(p.get("ai_research", "")))
        card = (
            '<article class="card">'
            '<div class="card-header"><div>'
            f'<span class="rank">#{i}</span>'
            f'<h2>{t_esc}</h2>'
            f'<span class="badge {b_cls}">{b_esc}</span>'
            '</div>'
            f'<div class="score">Score: <strong>{p["confidence_score"]}</strong>/100 (Bull {p.get("bull_score")} / Bear {p.get("bear_score")})</div>'
            '</div>'
            '<div class="levels">'
            f'<div><span>Entry</span><strong>${p["entry"]}</strong></div>'
            f'<div><span>Stop</span><strong>${p["stop_loss"]}</strong></div>'
            f'<div><span>Target 1</span><strong>${p["target_1"]}</strong></div>'
            f'<div><span>Target 2</span><strong>${p["target_2"]}</strong></div>'
            f'<div><span>Stock Size</span><strong>{p["suggested_shares"]} sh</strong></div>'
            '</div>'
            '<div class="metrics">'
            f'<span><strong>Sentiment:</strong> {s_esc}</span>'
            f'<span><strong>RSI-14:</strong> {tech["rsi14"]}</span>'
            f'<span><strong>RelVol:</strong> {tech["rel_vol"]}x</span>'
            f'<span><strong>ATR-14:</strong> ${tech["atr14"]}</span>'
            f'<span><strong>EMA20 / EMA50:</strong> ${tech["ema20"]} / ${tech["ema50"]}</span>'
            '</div>'
            f'<div class="section"><h3>AI Research</h3><p>{ai_esc}</p></div>'
            f'<div class="section"><h3>Signal Breakdown</h3><ul>{reasons_html}</ul></div>'
            f'<div class="section"><h3>Recent Headlines</h3><ul>{headlines_html}</ul></div>'
            '</article>'
        )
        cards.append(card)

    md_path = Path(out_dir) / f"equity_scan_{date_str}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    html_path = Path(out_dir) / f"equity_scan_{date_str}.html"
    _write_html(
        title=f"FinGPT Multi-Direction Equity Report — {date_str}",
        subtitle=(
            f"Account: ${ACCOUNT_SIZE:,.0f} | Max Risk/Trade: {RISK_PER_TRADE_PCT*100:.1f}% "
            f"(${ACCOUNT_SIZE*RISK_PER_TRADE_PCT:,.0f}) | Stop: 1.5x ATR | Targets: 2x / 3x Risk"
        ),
        cards_html="".join(cards) or "<p>No equity setups found.</p>",
        out_path=html_path,
    )
    return json_path, md_path, html_path


def save_options_report(picks: List[Dict[str, object]], out_dir: str = OPTIONS_REPORT_DIR) -> Tuple[Path, Path, Path]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    date_str = datetime.date.today().isoformat()

    option_records = []
    for p in picks:
        opt = p.get("option_trade")
        option_records.append({
            "ticker": p["ticker"],
            "direction": p["direction"],
            "bias": p["bias"],
            "confidence_score": p["confidence_score"],
            "stock_entry": p["entry"],
            "stock_stop": p["stop_loss"],
            "stock_target_1": p["target_1"],
            "stock_target_2": p["target_2"],
            "option_status": p.get("option_status"),
            "option_trade": opt if isinstance(opt, dict) else None,
        })

    json_path = Path(out_dir) / f"options_execution_{date_str}.json"
    json_path.write_text(json.dumps(option_records, indent=2), encoding="utf-8")

    md_lines = [f"# FinGPT Option Execution Report — {date_str}", ""]
    cards = []
    for i, rec in enumerate(option_records, 1):
        opt = rec.get("option_trade")
        if isinstance(opt, dict):
            st_esc = html_lib.escape(str(opt["strategy"]))
            ex_esc = html_lib.escape(str(opt["expiry"]))
            mp_esc = html_lib.escape(str(opt["max_profit"]))
            en_esc = html_lib.escape(str(opt["entry"]))
            xit_esc = html_lib.escape(str(opt["exit"]))
            opt_md = (
                f"**{opt['strategy']}** | Entry: `{opt['entry']}` | Exp: `{opt['expiry']}` | "
                f"Qty: **{opt['qty']}** | Max Loss: **${opt['max_loss']}** | "
                f"Max Profit: **{opt['max_profit']}** | IV/RV: **{opt['iv_rv']}x**\n"
                f"- **Exit Rules:** {opt['exit']}"
            )
            opt_body = (
                '<div class="levels">'
                f'<div><span>Strategy</span><strong>{st_esc}</strong></div>'
                f'<div><span>Expiry</span><strong>{ex_esc}</strong></div>'
                f'<div><span>Qty</span><strong>{opt["qty"]}</strong></div>'
                f'<div><span>Max Loss</span><strong>${opt["max_loss"]}</strong></div>'
                f'<div><span>Max Profit</span><strong>{mp_esc}</strong></div>'
                f'<div><span>IV / RV</span><strong>{opt["iv_rv"]}x</strong></div>'
                '</div>'
                '<div class="section"><h3>Order &amp; Exit Plan</h3>'
                f'<p><strong>Entry:</strong> {en_esc}</p>'
                f'<p><strong>Exit:</strong> {xit_esc}</p></div>'
            )
        else:
            ost_esc = html_lib.escape(str(rec["option_status"]))
            opt_md = f"No option trade built ({rec['option_status']})"
            opt_body = (
                '<div class="section"><h3>Option Execution Status</h3>'
                f'<p>No option trade built ({ost_esc}). '
                f'Underlying stock reference: Entry ${rec["stock_entry"]}, Stop ${rec["stock_stop"]}, '
                f'T1 ${rec["stock_target_1"]} / T2 ${rec["stock_target_2"]}.</p></div>'
            )

        md_lines.append(f"## {i}. {rec['ticker']} — {rec['bias']} (Score: {rec['confidence_score']}/100)")
        md_lines.append(f"- **Underlying Ref:** Entry ${rec['stock_entry']} | Stop ${rec['stock_stop']} | T1 ${rec['stock_target_1']} / T2 ${rec['stock_target_2']}")
        md_lines.append(f"- **Option Trade:** {opt_md}")
        md_lines.append("")

        rt_esc = html_lib.escape(str(rec["ticker"]))
        rb_esc = html_lib.escape(str(rec["bias"]))
        rb_cls = _badge_class(str(rec["bias"]))
        rost_esc = html_lib.escape(str(rec["option_status"]))
        card = (
            '<article class="card">'
            '<div class="card-header"><div>'
            f'<span class="rank">#{i}</span>'
            f'<h2>{rt_esc}</h2>'
            f'<span class="badge {rb_cls}">{rb_esc}</span>'
            '</div>'
            f'<div class="score">Score: <strong>{rec["confidence_score"]}</strong>/100 | Status: <strong>{rost_esc}</strong></div>'
            '</div>'
            f'{opt_body}'
            '</article>'
        )
        cards.append(card)

    md_path = Path(out_dir) / f"options_execution_{date_str}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    html_path = Path(out_dir) / f"options_execution_{date_str}.html"
    _write_html(
        title=f"FinGPT Option Execution Report — {date_str}",
        subtitle=(
            f"Option Budget/Pick: ${OPTION_BUDGET:,.0f} | DTE Window: 28–80d (Monthly Preferred) | "
            f"Min OI: {MIN_OI} | Max B/A Spread: {MAX_BA_PCT*100:.0f}% | Max Debit: {MAX_DEBIT_PCT*100:.0f}% of Width"
        ),
        cards_html="".join(cards) or "<p>No option plans generated.</p>",
        out_path=html_path,
    )
    return json_path, md_path, html_path


def save_reports(picks: List[Dict[str, object]]) -> None:
    eq_json, eq_md, eq_html = save_equity_report(picks, EQUITY_REPORT_DIR)
    opt_json, opt_md, opt_html = save_options_report(picks, OPTIONS_REPORT_DIR)
    print(f"Saved Equity reports: {eq_md}, {eq_json}, {eq_html}")
    print(f"Saved Options reports: {opt_md}, {opt_json}, {opt_html}")


def run_daily_scan() -> None:
    candidates = []
    for ticker in UNIVERSE:
        df = yf.download(ticker, period="3mo", interval="1d", progress=False, auto_adjust=True)
        if df is None or len(df) < 55:
            continue
        tech = compute_technicals(df)
        if tech["price"] < MIN_PRICE or tech["avg_vol20"] < MIN_AVG_VOL:
            continue
        candidates.append((ticker, tech, fetch_headlines(ticker)))

    scorer = SentimentScorer()
    plans = [
        build_trade_plan(t, tech, scorer.score_headlines(hl), hl)
        for t, tech, hl in candidates
    ]
    plans.sort(key=lambda x: x["confidence_score"], reverse=True)
    top_picks = plans[:TOP_N]

    for pick in top_picks:
        opt_plan, opt_status = build_option_plan(pick, OPTION_BUDGET)
        pick["option_trade"] = opt_plan
        pick["option_status"] = opt_status

    model_candidates = (
        resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
        if (LLM_API_URL and LLM_API_KEY)
        else []
    )
    for pick in top_picks:
        pick["ai_research"] = generate_ai_research(pick, model_candidates=model_candidates)

    save_reports(top_picks)
    for p in top_picks:
        opt_str = (
            f"{p['option_trade']['strategy']} ({p['option_trade']['entry']})"
            if isinstance(p.get("option_trade"), dict)
            else f"NoOpt:{p.get('option_status')}"
        )
        print(
            f"[{p['bias']}] {p['ticker']} | Score: {p['confidence_score']} | "
            f"Entry: ${p['entry']} | Stop: ${p['stop_loss']} | T1: ${p['target_1']} | "
            f"T2: ${p['target_2']} | {opt_str}"
        )


if __name__ == "__main__":
    run_daily_scan()