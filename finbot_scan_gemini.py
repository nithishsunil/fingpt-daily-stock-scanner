import argparse
import csv
import datetime
import html as htmllib
import io
import json
import math
import os
import random
import re
import time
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
MEGA_CAP = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "AMD", "AVGO", "JPM", "BAC", "XOM", "UNH", "COST", "NFLX",
]
UNIVERSE_SELECTION = os.getenv("UNIVERSE", "megacap")  # comma-separated group names
UNIVERSE_DIR = Path(os.getenv("UNIVERSE_DIR", "universes"))
UNIVERSE_CACHE_DAYS = int(os.getenv("UNIVERSE_CACHE_DAYS", "7"))
HEADLINE_SHORTLIST = int(os.getenv("HEADLINE_SHORTLIST", "50"))
CHUNK_SIZE = 100
MIN_PRICE = float(os.getenv("MIN_PRICE", "5.0"))
MIN_AVG_VOL = int(os.getenv("MIN_AVG_VOL", "500000"))
TOP_N = int(os.getenv("TOP_N", "5"))
MIN_TRADE_SCORE = float(os.getenv("MIN_TRADE_SCORE", "65.0"))
MIN_ENTRY_REL_VOL = float(os.getenv("MIN_ENTRY_REL_VOL", "0.90"))
SENTIMENT_CONFLICT_PENALTY = float(os.getenv("SENTIMENT_CONFLICT_PENALTY", "8.0"))
ACCOUNT_SIZE = float(os.getenv("ACCOUNT_SIZE", "25000"))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", "0.01"))

ENABLE_OPTIONS = os.getenv("ENABLE_OPTIONS", "1") == "1"
OPTION_BUDGET = float(os.getenv("OPTION_BUDGET", str(ACCOUNT_SIZE * RISK_PER_TRADE_PCT)))
MIN_OI = int(os.getenv("MIN_OI", "50"))
MAX_BA_PCT = float(os.getenv("MAX_BA_PCT", "0.15"))
MAX_DEBIT_PCT = float(os.getenv("MAX_DEBIT_PCT", "0.50"))

# Output directory and file stems (matching fingpt_scanner_claude.py / scangoo_ai-v15.py layout)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output")
CSV_STEM = os.getenv("CSV_STEM", "fingpt_scan")
HTML_STEM = os.getenv("HTML_STEM", "fingpt_scan_report")

ENABLE_FINBERT = os.getenv("ENABLE_FINBERT", "1") == "1"
SENTIMENT_MODEL_ID = os.getenv("SENTIMENT_MODEL_ID", "ProsusAI/finbert")

# FinRobot Multi-Agent Debate settings (runs on top TOP_N shortlist)
ENABLE_DEBATE = os.getenv("ENABLE_DEBATE", "1") == "1"
LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "auto")

PREFERRED_LLM_CANDIDATES = [
    "openrouter/free",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "gpt-4o-mini",
]
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "0.20"))
EARNINGS_BLOCK_DAYS = int(os.getenv("EARNINGS_BLOCK_DAYS", "7"))
OPTION_WIDTHS = [1.0, 2.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0]

ET_TZ = ZoneInfo("America/New_York")
PT_TZ = ZoneInfo("America/Los_Angeles")
REPORT_TZ = ET_TZ  # file date follows New York, as in v15


def _report_date() -> datetime.date:
    # Return current trading/report date in the configured report timezone (ET by default).
    return datetime.datetime.now(REPORT_TZ).date()


def _num(val, default: float = 0.0) -> float:
    # Safely coerce numeric values to float; fall back when NaN, Inf, or invalid.
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _series_1d(df: pd.DataFrame, col: str) -> pd.Series:
    # Extract a 1D numeric Series even if yfinance returns a single-column DataFrame.
    obj = df[col]
    if isinstance(obj, pd.DataFrame):
        obj = obj.iloc[:, 0]
    return pd.to_numeric(obj, errors="coerce")


# ---------------- TICKER UNIVERSE MANAGER (DATA AGENT) ----------------
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ100_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
RUSSELL2000_URL = (
    "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/"
    "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
)
INDEX_SOURCES = {
    "sp500": (SP500_URL, 450),
    "nasdaq100": (NASDAQ100_URL, 90),
    "russell2000": (RUSSELL2000_URL, 1500),
}


def _clean_tickers(raw) -> List[str]:
    # Normalize ticker symbols (uppercase, dot to hyphen) and deduplicate valid symbols.
    out = []
    for item in raw:
        t = str(item).strip().upper().replace(".", "-")
        if re.fullmatch(r"[A-Z]{1,5}(-[A-Z])?", t) and t not in out:
            out.append(t)
    return out


def _read_list(path: Path) -> List[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return _clean_tickers(re.split(r"[,\s]+", " ".join(l.split("#")[0] for l in lines)))


def _download_index(name: str) -> List[str]:
    url = INDEX_SOURCES[name][0]
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (stock-scanner)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8-sig")
    if name == "russell2000":
        lines = text.splitlines()
        start = next((i for i, l in enumerate(lines) if l.startswith("Ticker,")), None)
        if start is None:
            raise ValueError("holdings header not found")
        rows = csv.DictReader(io.StringIO("\n".join(lines[start:])))
        return _clean_tickers(r["Ticker"] for r in rows if r.get("Asset Class") == "Equity")
    for table in pd.read_html(io.StringIO(text)):
        for col in ("Symbol", "Ticker"):
            if col in table.columns and len(table) >= INDEX_SOURCES[name][1]:
                return _clean_tickers(table[col])
    raise ValueError("constituent table not found")


def _load_group(name: str) -> List[str]:
    if name == "megacap":
        return _read_list(UNIVERSE_DIR / "megacap.txt") or list(MEGA_CAP)
    if name == "custom":
        env = _clean_tickers(os.getenv("CUSTOM_TICKERS", "").split(","))
        return env or _read_list(UNIVERSE_DIR / "custom.txt")
    if name not in INDEX_SOURCES:
        return _read_list(UNIVERSE_DIR / f"{name}.txt")

    manual = _read_list(UNIVERSE_DIR / f"{name}.txt")
    if manual:
        return manual
    cache = UNIVERSE_DIR / "cache" / f"{name}.txt"
    cached = _read_list(cache)
    if cached and time.time() - cache.stat().st_mtime < UNIVERSE_CACHE_DAYS * 86400:
        return cached
    try:
        fresh = _download_index(name)
        if len(fresh) < INDEX_SOURCES[name][1]:
            raise ValueError(f"only {len(fresh)} tickers")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("\n".join(fresh), encoding="utf-8")
        return fresh
    except Exception as exc:
        print(f"Warning: could not refresh {name} ({exc}); using {len(cached)} cached tickers.")
        return cached


def load_universe(selection: str) -> List[str]:
    tickers: Dict[str, None] = {}
    for name in [n.strip().lower() for n in selection.split(",") if n.strip()]:
        group = _load_group(name)
        print(f"Universe {name}: {len(group)} tickers")
        if not group:
            print(f"Warning: no tickers for '{name}'. Add them to {UNIVERSE_DIR / (name + '.txt')}")
        tickers.update(dict.fromkeys(group))
    return list(tickers)


def download_history(tickers: List[str]) -> Dict[str, pd.DataFrame]:
    # Download 3-month daily OHLCV history in chunks to avoid oversized batch requests.
    frames: Dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i:i + CHUNK_SIZE]
        try:
            data = yf.download(
                chunk, period="3mo", interval="1d", progress=False,
                auto_adjust=True, group_by="ticker",
            )
        except Exception as exc:
            print(f"Warning: download failed for {chunk[0]}..{chunk[-1]}: {exc}")
            continue
        if data is None or getattr(data, "empty", True):
            continue
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = set(data.columns.get_level_values(0))
            for t in chunk:
                if t in lvl0:
                    df = data[t].dropna(how="all")
                    if len(df) >= 10:
                        frames[t] = df
        elif len(chunk) == 1:
            df = data.dropna(how="all")
            if len(df) >= 10:
                frames[chunk[0]] = df
    return frames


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


# ---------------- ANALYSIS AGENT (TECHNICALS + SENTIMENT) ----------------
def compute_technicals(df: pd.DataFrame) -> Dict[str, float]:
    # Compute trend EMAs, RSI-14, MACD, ATR-14, relative volume, and 20-day realized volatility.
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


class SentimentScorer:
    # Score news headlines using FinBERT when available, with a lightweight keyword fallback.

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
        pos_words = {
            "beat", "beats", "surge", "surges", "upgrade", "upgrades", "upgraded",
            "bullish", "record", "growth", "profit", "profits", "outperform", "outperforms",
        }
        neg_words = {
            "miss", "misses", "missed", "drop", "drops", "plunge", "plunges",
            "downgrade", "downgrades", "downgraded", "bearish", "lawsuit", "lawsuits",
            "probe", "probes", "cut", "cuts", "loss", "losses",
        }
        words = re.findall(r"[a-z]+", text)
        p_hits = sum(w in pos_words for w in words)
        n_hits = sum(w in neg_words for w in words)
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


# ---------------- MODELING AGENT (MULTI-DIRECTION SCORING & OPTION PLAN) ----------------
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
    # Score bull vs. bear setups, apply conflict/volume filters, and size ATR-based equity levels.
    bull_score, bull_reasons = _score_direction("bull", tech, sent)
    bear_score, bear_reasons = _score_direction("bear", tech, sent)

    raw_sent = float(sent.get("raw_score", 0.0))
    if bull_score >= bear_score:
        chosen_dir = "bull"
        side = "BULL"
        score = bull_score
        reasons = list(bull_reasons)
        if raw_sent <= -0.25 and SENTIMENT_CONFLICT_PENALTY > 0:
            score = round(max(0.0, score - SENTIMENT_CONFLICT_PENALTY), 1)
            reasons.append(f"Bearish headline conflict penalty (-{SENTIMENT_CONFLICT_PENALTY:.1f})")
    else:
        chosen_dir = "bear"
        side = "BEAR"
        score = bear_score
        reasons = list(bear_reasons)
        if raw_sent >= 0.25 and SENTIMENT_CONFLICT_PENALTY > 0:
            score = round(max(0.0, score - SENTIMENT_CONFLICT_PENALTY), 1)
            reasons.append(f"Bullish headline conflict penalty (-{SENTIMENT_CONFLICT_PENALTY:.1f})")

    has_vol_support = tech["rel_vol"] >= MIN_ENTRY_REL_VOL
    if not has_vol_support:
        reasons.append(f"Below min relative volume ({tech['rel_vol']}x < {MIN_ENTRY_REL_VOL}x) -> WATCH")

    qualifies_trade = (score >= MIN_TRADE_SCORE) and has_vol_support
    if chosen_dir == "bull":
        bias = "LONG" if qualifies_trade else "WATCH"
    else:
        bias = "SHORT" if qualifies_trade else "WATCH"

    sign = 1.0 if chosen_dir == "bull" else -1.0
    entry = tech["price"]
    atr_val = tech["atr14"] if tech["atr14"] > 0 else max(0.25, round(entry * 0.02, 2))
    risk_per_share = max(0.01, round(1.5 * atr_val, 2))
    trigger = round(entry + sign * (0.25 * atr_val), 2)
    stop = round(trigger - sign * risk_per_share, 2)
    target1 = round(trigger + sign * (2.0 * risk_per_share), 2)
    target2 = round(trigger + sign * (3.0 * risk_per_share), 2)
    max_risk_dollars = ACCOUNT_SIZE * RISK_PER_TRADE_PCT
    shares = min(
        int(max_risk_dollars // risk_per_share),
        int((ACCOUNT_SIZE * MAX_POSITION_PCT) // trigger),
    ) if qualifies_trade else 0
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
        "bull_reasons": bull_reasons,
        "bear_reasons": bear_reasons,
        "debate_verdict": "",
        "ai_conviction": "",
        "ai_research": "",
        "research_model_used": "deterministic-fallback",
        "research_models_attempted": [],
        "option_trade": None,
        "option_status": "Disabled" if not ENABLE_OPTIONS else "Pending",
    }


def _choose_expiry(expirations: Tuple[str, ...]) -> Optional[str]:
    # Pick an option expiration in the 28-80 DTE window, preferring standard monthly expiries near 45 DTE.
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


def _next_earnings(tk) -> Optional[datetime.date]:
    try:
        dates = (tk.calendar or {}).get("Earnings Date") or []
        upcoming = [d for d in dates if d >= _report_date()]
        return min(upcoming) if upcoming else None
    except Exception:
        return None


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
    # Build a debit spread or single-leg option trade within risk budget after liquidity, IV, and earnings checks.
    if not ENABLE_OPTIONS:
        return None, "OPTIONS_DISABLED"
    if budget <= 0:
        return None, "NO_OPTION_BUDGET"
    if pick.get("bias") == "WATCH":
        return None, "WATCH_NO_TRADE"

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
        earnings = _next_earnings(tk)
        if earnings and (earnings - _report_date()).days <= EARNINGS_BLOCK_DAYS:
            return None, f"EARNINGS_SOON({earnings.isoformat()})"
        if not earnings:
            earnings_note = "UNKNOWN"
        else:
            spans = earnings <= datetime.date.fromisoformat(expiry)
            earnings_note = f"{earnings.isoformat()}{' (before expiry)' if spans else ''}"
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
                "entry": f"BTO {atm:g}{opt_tag} @ <={long_mid:.2f}",
                "max_loss": round(single_cost * qty),
                "max_profit": max_profit,
                "iv_rv": iv_rv,
                "earnings": earnings_note,
                "exit": f"option <={long_mid * 0.5:.2f}; stock stop {stock_sl:.2f} or target {stock_tp:.2f}",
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
            "entry": f"BTO {atm:g}{opt_tag} / STO {short:g}{opt_tag} @ <={debit:.2f}",
            "max_loss": round(cost_per_spread * qty),
            "max_profit": round((real_width - debit) * 100.0 * qty),
            "iv_rv": iv_rv,
            "earnings": earnings_note,
            "exit": (
                f"spread >={debit + 0.6 * (real_width - debit):.2f} or <={debit * 0.5:.2f}; "
                f"stock stop {stock_sl:.2f} or target {capped_tp:.2f}"
            ),
        }, "READY"

    return None, fail_reason


# ---------------- SYNTHESIS AGENT: BULL <-> BEAR -> JUDGE DEBATE ----------------
def _derive_models_url(chat_completions_url: str) -> str:
    parsed = urllib.parse.urlparse(chat_completions_url.strip())
    path = parsed.path
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")] + "/models"
    elif not path.endswith("/models"):
        path = path.rstrip("/") + "/models"
    return urllib.parse.urlunparse(parsed._replace(path=path, query="", fragment=""))


def resolve_model_candidates(api_url: str, api_key: str, configured_model: str) -> List[str]:
    # Resolve chat model candidates from /models (skipping non-chat/guard/audio/vision models) or use pinned model.
    cleaned = (configured_model or "").strip()
    if cleaned and cleaned.lower() != "auto":
        return [cleaned] + [m for m in PREFERRED_LLM_CANDIDATES if m != cleaned]

    candidates: List[str] = []
    models_url = _derive_models_url(api_url)
    req = urllib.request.Request(
        models_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "finbot-daily-stock-scanner/1.0",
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
                "guard", "safeguard", "orpheus", "vision",
            )
            for mid in available_ids:
                low = mid.lower()
                if not any(tok in low for tok in skip_tokens) and mid not in candidates:
                    candidates.append(mid)
                    if len(candidates) >= 6:
                        break
    except Exception as exc:
        print(f"Warning: /models discovery failed ({exc}); using the built-in model list.")

    for pref in PREFERRED_LLM_CANDIDATES:
        if pref not in candidates:
            candidates.append(pref)
    return candidates


def _fallback_debate_note(pick: Dict[str, object], note_prefix: str = "") -> Dict[str, str]:
    tech = pick["technicals"]
    bull_s = pick.get("bull_score", 0.0)
    bear_s = pick.get("bear_score", 0.0)
    opt = pick.get("option_trade")
    opt_text = (
        f"{opt.get('strategy')} ({opt.get('entry')}, exp {opt.get('expiry')}, "
        f"qty {opt.get('qty')}, max loss ${opt.get('max_loss')})"
        if isinstance(opt, dict)
        else f"No option ({pick.get('option_status')})"
    )
    prefix = f"{note_prefix} " if note_prefix else ""
    bull_case = f"Bull ({bull_s}/100): " + ("; ".join(pick.get("bull_reasons", [])[:2]) or "neutral")
    bear_case = f"Bear ({bear_s}/100): " + ("; ".join(pick.get("bear_reasons", [])[:2]) or "neutral")
    spread = abs(float(bull_s) - float(bear_s))
    conviction = "HIGH" if spread >= 25 else ("MED" if spread >= 12 else "LOW")
    verdict = "KEEP" if pick.get("bias") != "WATCH" else "WATCH"
    summary = (
        f"{prefix}[Judge: {verdict}] {bull_case} | {bear_case} | "
        f"Price ${tech['price']} vs EMA20 ${tech['ema20']}/EMA50 ${tech['ema50']}, "
        f"RSI {tech['rsi14']}, RelVol {tech['rel_vol']}x | Option: {opt_text}"
    )
    return {"verdict": verdict, "conviction": conviction, "summary": summary}


def run_bull_bear_judge(
    pick: Dict[str, object],
    model_candidates: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], str, List[str]]:
    """FinRobot-style single-call structured Bull <-> Bear -> Judge debate with deterministic fallback."""
    if not ENABLE_DEBATE or not LLM_API_URL or not LLM_API_KEY:
        return _fallback_debate_note(pick), "deterministic-fallback", []

    candidates = model_candidates or resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
    attempted = candidates[:4]
    tech = pick["technicals"]
    headlines_list = pick.get("headlines") or []
    opt = pick.get("option_trade")
    opt_summary = (
        f"{opt.get('strategy')} {opt.get('entry')} exp {opt.get('expiry')} qty {opt.get('qty')}"
        if isinstance(opt, dict)
        else str(pick.get("option_status") or "None")
    )
    prompt = (
        f"Act as a 3-agent investment committee (Bull Agent, Bear Agent, Judge Agent) for "
        f"{pick['ticker']} ({pick['bias']}, composite score {pick['confidence_score']}/100). "
        f"Deterministic metrics: Price ${pick['price']}, Trigger ${pick['trigger']}, "
        f"Stop ${pick['stop_loss']}, T1 ${pick['target_1']}, T2 ${pick['target_2']}, "
        f"EMA20 ${tech['ema20']}, EMA50 ${tech['ema50']}, RSI {tech['rsi14']}, "
        f"RelVol {tech['rel_vol']}x, ATR ${tech['atr14']}, Sentiment: {pick['sentiment']}, "
        f"BullScore {pick.get('bull_score')}, BearScore {pick.get('bear_score')}, "
        f"Option Plan: {opt_summary}. Headlines: {'; '.join(headlines_list)}.\n"
        f"Respond in JSON with exact keys: "
        f"{{\"bull\": \"1 concise sentence\", \"bear\": \"1 concise sentence\", "
        f"\"verdict\": \"KEEP\" or \"WATCH\", \"conviction\": \"HIGH\" or \"MED\" or \"LOW\", "
        f"\"judge_reason\": \"1 concise sentence\"}}."
    )

    last_error = ""
    for model_id in attempted:
        payload = json.dumps({
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a concise, objective FinRobot equity & options debate committee. Output valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 260,
        }).encode("utf-8")

        req = urllib.request.Request(
            LLM_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {LLM_API_KEY}",
                "User-Agent": "finbot-daily-stock-scanner/1.0",
            },
            method="POST",
        )

        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    choices = data.get("choices") or []
                    raw_content = (
                        choices[0].get("message", {}).get("content")
                        if choices else None
                    )
                    content = raw_content.strip() if isinstance(raw_content, str) else ""
                if content:
                    try:
                        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
                        parsed = json.loads(cleaned)
                        bull = str(parsed.get("bull", "")).strip()
                        bear = str(parsed.get("bear", "")).strip()
                        verdict = str(parsed.get("verdict", "KEEP")).upper().strip()
                        conviction = str(parsed.get("conviction", "MED")).upper().strip()
                        j_reason = str(parsed.get("judge_reason", "")).strip()
                        summary = (
                            f"[{model_id}] [Judge: {verdict} ({conviction})] "
                            f"Bull: {bull} | Bear: {bear} | Verdict: {j_reason}"
                        )
                        return {"verdict": verdict, "conviction": conviction, "summary": summary}, model_id, attempted
                    except Exception:
                        # Plain-text fallback if model ignored JSON instruction
                        return {"verdict": "KEEP", "conviction": "MED", "summary": f"[{model_id}] {content}"}, model_id, attempted
                last_error = f"{model_id}: empty response"
            except urllib.error.HTTPError as exc:
                last_error = f"{model_id}: HTTP {exc.code}"
                if exc.code == 429 and attempt == 0:
                    delay = random.uniform(0.5, 1.5)
                    print(f"{pick['ticker']}: {last_error}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                    continue
            except Exception as exc:
                last_error = f"{model_id}: {exc}"
            break
        print(f"{pick['ticker']}: LLM candidate failed ({last_error})")

    return (
        _fallback_debate_note(pick, f"[LLM fallback ({last_error})]"),
        f"deterministic-fallback ({last_error})",
        attempted,
    )


# ---------------- REPORT AGENT (same files and layout as scangoo_ai-v15.py) ----------------
PICK_COLS = ["run", "ticker", "bias", "reason", "score", "news", "ai_conviction",
             "ai_reason", "strategy", "expiry", "qty", "entry", "exit", "max_loss",
             "max_profit", "price", "iv_rv", "sector", "stop", "target"]
REJ_COLS = PICK_COLS[:8]

HTML_MARKER = "<!-- APPEND_RUNS_HERE -->"
HTML_HEAD = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Scanner {day}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f1f5f9;color:#0f172a}}
h1{{font-size:1.3rem;margin:0 0 16px}} h2{{font-size:1.05rem;margin:0 0 8px}}
h3{{font-size:.9rem;margin:14px 0 6px}}
section{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:20px}}
.pill{{display:inline-block;background:#f8fafc;border:1px solid #e2e8f0;border-radius:999px;
padding:3px 10px;font-size:.78rem;margin:0 6px 6px 0}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;font-size:.78rem;width:100%}}
th{{background:#0f172a;color:#f8fafc;text-align:left;padding:6px 8px;white-space:nowrap}}
td{{border-bottom:1px solid #e2e8f0;padding:6px 8px;vertical-align:top}}
td.r{{max-width:360px;color:#334155}} td.m{{font-family:Consolas,monospace;white-space:nowrap}}
.bull{{color:#166534;font-weight:700}} .bear{{color:#991b1b;font-weight:700}}
.ok{{color:#065f46;font-weight:600}} .bad{{color:#b91c1c;font-weight:600}}
details{{margin-top:10px}} summary{{cursor:pointer;font-size:.85rem}}
</style></head><body><h1>Scanner report {day}</h1>
<p class="pill">Times: New York (ET) with Pacific (PT) in brackets. The report day follows New York.</p>
""" + HTML_MARKER + "</body></html>\n"


def _e(value):
    return htmllib.escape("" if value is None else str(value))


def _table(headers, rows):
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(cells) + "</tr>" for cells in rows)
    return f'<div class="wrap"><table><tr>{head}</tr>{body}</table></div>'


def _ensure_fingpt_stem(stem: str) -> str:
    return stem if "fingpt" in stem.lower() else f"fingpt_{stem}"


def dated_path(base, day, out_dir):
    # Build a dated output file path under out_dir while ensuring 'fingpt' is present in the stem.
    folder, name = os.path.split(base)
    stem, ext = os.path.splitext(name)
    stem = re.sub(r"_[0-9]{4}-[0-9]{2}-[0-9]{2}$", "", stem)
    stem = _ensure_fingpt_stem(stem)
    folder = folder or out_dir
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{stem}_{day}{ext}")


def write_html_report(base, run, out_dir="output", kind="picks"):
    day = run["day"]
    stem, ext = os.path.splitext(base or "fingpt_scan_report.html")
    path = dated_path(f"{stem}_{kind}{ext}", day, out_dir)

    pills = "".join(f'<span class="pill">{_e(x)}</span>' for x in run["pills"])
    pick_rows = []
    for c in run["picks"]:
        side = "bull" if c["bias"] == "bull" else "bear"
        bad = c["option_trade"] not in ("see below",)
        pick_rows.append([
            f'<td><b>{_e(c["ticker"])}</b></td>', f'<td class="{side}">{side.upper()}</td>',
            f'<td class="m">{c["price"]:.2f}</td>', f'<td class="m">{c["level"]:.2f}</td>',
            f'<td class="m">{c["stop"]}</td>', f'<td class="m">{c["target"]}</td>',
            f'<td>{c["score"]}</td>', f'<td>{_e(c["news"])}</td>',
            f'<td>{_e(c["ai_conviction"])}</td>', f'<td class="r">{_e(c["ai_reason"])}</td>',
            f'<td class="{"bad" if bad else "ok"}">{_e("no option trade: " + c["option_trade"] if bad else "trade built")}</td>'])
    trade_rows = [[
        f'<td><b>{_e(t["ticker"])}</b></td>', f'<td>{_e(t["strategy"])}</td>',
        f'<td>{t["qty"]}</td>', f'<td class="m">{_e(t["entry"])}</td>',
        f'<td>{_e(t["expiry"])}</td>', f'<td>{t["max_loss"]}</td>',
        f'<td>{t["max_profit"]}</td>', f'<td>{t["iv_rv"]}</td>',
        f'<td class="r">{_e(t["exit"])}</td>'] for t in run["trades"]]
    rej_rows = [[f'<td>{_e(r["ticker"])}</td>', f'<td>{_e(r["bias"])}</td>',
                 f'<td class="r">{_e(r["reason"])}</td>', f'<td>{_e(r.get("ai_conviction") or "")}</td>']
                for r in run["rejected"]]

    head = f'<section><h2>Run {_e(run["stamp"])}</h2>{pills}'
    if kind == "picks":
        section = (
            head + f'<h3>Stock picks ({len(run["picks"])})</h3>'
            + (_table(["ticker", "side", "price", "trigger", "stop", "target", "score", "news",
                       "conv", "reason", "option trade"], pick_rows) if pick_rows
               else "<p>No stock picks. That is a valid result.</p>")
            + f'<h3>Option trades ({len(run["trades"])})</h3>'
            + (_table(["ticker", "strategy", "qty", "entry", "expiry", "max loss", "max profit",
                       "iv/rv", "exits"], trade_rows) if trade_rows else "<p>None built.</p>")
            + "</section>\n")
    else:
        section = (
            head + f'<h3>Rejected ({len(run["rejected"])})</h3>'
            + _table(["ticker", "side", "reason", "conv"], rej_rows) + "</section>\n")

    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            doc = fh.read()
    else:
        doc = HTML_HEAD.format(day=day)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc.replace(HTML_MARKER, section + HTML_MARKER, 1))
    return path


def _broker_ticker(symbol: str) -> str:
    # Prefix symbol with exchange (NASDAQ/NYSE) from Ticker.info without triggering fast_info DeprecationWarning.
    code = ""
    try:
        tk = yf.Ticker(symbol)
        info = getattr(tk, "info", None) or {}
        code = str(info.get("exchange") or info.get("fullExchangeName") or "").upper()
    except Exception:
        code = ""
    exchange_map = {
        "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NASDAQ": "NASDAQ",
        "NYQ": "NYSE", "NYSE": "NYSE",
    }
    exchange = exchange_map.get(code)
    symbol = symbol.replace("-", ".")
    return f"{exchange}:{symbol}" if exchange else symbol


def save_reports(
    picks: List[Dict[str, object]],
    rejected: List[Dict[str, object]],
    pills: List[str],
) -> None:
    # Append scan results to dated picks/rejected CSVs and prepend/append run sections in dated HTML reports.
    now = datetime.datetime.now(ET_TZ)
    stamp = now.isoformat(timespec="seconds")
    day = now.strftime("%Y-%m-%d")

    rows, trades = [], []
    for p in picks:
        opt = p.get("option_trade") if isinstance(p.get("option_trade"), dict) else {}
        sign = 1 if p["direction"] == "bull" else -1
        price, atr = p["price"], p["technicals"]["atr14"]
        row = {
            **opt,
            "run": stamp,
            "ticker": _broker_ticker(p["ticker"]),
            "bias": p["direction"],
            "reason": "" if opt else p.get("option_status"),
            "score": p["confidence_score"],
            "news": p.get("news_code", "UNCHECKED"),
            "ai_conviction": p.get("ai_conviction", ""),
            "ai_reason": " ".join(str(p.get("ai_research", "")).split()),
            "price": price,
            "level": p["trigger"],
            "sector": "",
            "stop": round(price - sign * 1.5 * atr, 2),
            "target": round(price + sign * 3.0 * atr, 2),
            "option_trade": "see below" if opt else p.get("option_status"),
        }
        rows.append(row)
        if opt:
            trades.append(row)

    run = {
        "day": day,
        "stamp": f"{now:%Y-%m-%d %H:%M:%S} ET ({now.astimezone(PT_TZ):%H:%M:%S} PT)",
        "pills": pills, "picks": rows, "trades": trades, "rejected": rejected,
    }
    for kind, cols, data in (
        ("picks", PICK_COLS, rows),
        ("rejected", REJ_COLS, [{**r, "run": stamp} for r in rejected]),
    ):
        if not data:
            continue
        csv_path = dated_path(f"{CSV_STEM}_{kind}.csv", day, OUTPUT_DIR)
        new = pd.DataFrame(data).reindex(columns=cols)
        if os.path.exists(csv_path):
            new = pd.concat([pd.read_csv(csv_path), new], ignore_index=True)
        tmp = csv_path + ".tmp"
        new.to_csv(tmp, index=False)
        os.replace(tmp, csv_path)
        print(f"Logged {len(data)} {kind} rows to {csv_path}")
    for kind in ("picks", "rejected"):
        print(f"HTML {kind}: {write_html_report(HTML_STEM + '.html', run, OUTPUT_DIR, kind)}")


# ---------------- LEAD AGENT / ORCHESTRATOR ----------------
def run_daily_scan(selection: str = UNIVERSE_SELECTION) -> None:
    # 1. Data Agent: load universe and download OHLCV history
    universe = load_universe(selection)
    if not universe:
        raise SystemExit("No tickers to scan.")
    frames = download_history(universe)
    print(f"[Data Agent] Price history received for {len(frames)} of {len(universe)} tickers")

    # 2. Analysis Agent: technical screening
    rejected = [{"ticker": t, "bias": "", "reason": "NO_DATA"} for t in universe if t not in frames]
    screened = []
    for ticker, df in frames.items():
        try:
            tech = compute_technicals(df)
            if tech["price"] < MIN_PRICE or tech["avg_vol20"] < MIN_AVG_VOL:
                rejected.append({"ticker": ticker, "bias": "", "reason": "PRICE_OR_VOLUME"})
                continue
            screened.append((ticker, tech))
        except Exception as exc:
            print(f"Warning: skipping {ticker} during market scan: {exc}")
            rejected.append({"ticker": ticker, "bias": "", "reason": f"DATA_ERR:{exc}"})

    def tech_rank(item):
        neutral = {"raw_score": 0.0, "engine": "none", "summary": ""}
        tech = item[1]
        best = max(_score_direction(d, tech, neutral)[0] for d in ("bull", "bear"))
        return best, tech["rel_vol"]

    screened.sort(key=tech_rank, reverse=True)
    candidates = [(t, tech, fetch_headlines(t)) for t, tech in screened[:HEADLINE_SHORTLIST]]

    # 3. Analysis + Modeling Agents: FinBERT sentiment & trade plan sizing
    scorer = SentimentScorer()
    plans = [
        build_trade_plan(t, tech, scorer.score_headlines(hl), hl)
        for t, tech, hl in candidates
    ]
    plans.sort(key=lambda x: (x["confidence_score"], x["technicals"]["rel_vol"]), reverse=True)
    top_picks = plans[:TOP_N]
    rejected += [
        {"ticker": p["ticker"], "bias": p["direction"], "reason": "MAX_PICKS", "score": p["confidence_score"]}
        for p in plans[TOP_N:]
    ]
    rejected += [{"ticker": t, "bias": "", "reason": "BELOW_SHORTLIST"} for t, _ in screened[HEADLINE_SHORTLIST:]]

    for pick in top_picks:
        try:
            tk_check = yf.Ticker(str(pick["ticker"]).replace(".", "-"))
            up_earn = _next_earnings(tk_check)
            if up_earn and (up_earn - _report_date()).days <= EARNINGS_BLOCK_DAYS:
                pick["bias"] = "WATCH"
                pick["suggested_shares"] = 0
                pick["reasons"].append(f"Upcoming earnings ({up_earn.isoformat()}) within {EARNINGS_BLOCK_DAYS}d -> WATCH")
            opt_plan, opt_status = build_option_plan(pick, OPTION_BUDGET)
        except Exception as exc:
            opt_plan, opt_status = None, f"OPT_ERR:{exc}"
        pick["option_trade"] = opt_plan
        pick["option_status"] = opt_status

    # 4. Synthesis Agent: Bull <-> Bear -> Judge debate on TOP_N shortlist
    model_candidates = (
        resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
        if (ENABLE_DEBATE and LLM_API_URL and LLM_API_KEY)
        else []
    )
    if model_candidates:
        print(
            f"[Synthesis Agent] LLM candidates (LLM_MODEL={LLM_MODEL}): trying {', '.join(model_candidates[:4])}"
            f" | not tried: {', '.join(model_candidates[4:]) or 'none'}"
        )
    used_models: List[str] = []
    for pick in top_picks:
        debate, model_used, attempted = run_bull_bear_judge(pick, model_candidates=model_candidates)
        pick["debate_verdict"] = debate["verdict"]
        pick["ai_conviction"] = debate["conviction"]
        pick["ai_research"] = debate["summary"]
        pick["research_model_used"] = model_used
        pick["research_models_attempted"] = attempted
        if model_used not in used_models:
            used_models.append(model_used)

    # 5. Report Agent: save dated CSV + HTML outputs
    research_models_label = ", ".join(used_models) if used_models else "deterministic-fallback"
    save_reports(
        top_picks,
        rejected,
        [
            f"universe {selection}", f"scanned {len(universe)}, shortlisted {len(candidates)}",
            f"risk/trade ${OPTION_BUDGET:.0f}", f"sentiment: {scorer.model_id}",
            f"debate: {research_models_label}",
        ],
    )
    print(f"AI Models Used -> Sentiment: {scorer.model_id} | Debate/Judge: {research_models_label}")
    for p in top_picks:
        opt_str = (
            f"{p['option_trade']['strategy']} ({p['option_trade']['entry']})"
            if isinstance(p.get("option_trade"), dict)
            else f"NoOpt:{p.get('option_status')}"
        )
        print(
            f"[{p['side']}] {p['ticker']} | Score: {p['confidence_score']} | "
            f"Judge: {p['debate_verdict']} ({p['ai_conviction']}) | "
            f"Price: ${p['price']} | Trig: ${p['trigger']} | Stop: ${p['stop_loss']} | "
            f"T1: ${p['target_1']} | AI: {p['research_model_used']} | {opt_str}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinRobot-style daily multi-option stock scanner")
    parser.add_argument(
        "--universe", default=UNIVERSE_SELECTION,
        help="comma-separated: megacap, sp500, nasdaq100, russell2000, custom, or a list name",
    )
    run_daily_scan(parser.parse_args().universe)
