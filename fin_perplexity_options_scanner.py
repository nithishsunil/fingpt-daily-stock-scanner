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

# ---------------- PROPERTIES FILE ----------------
def _load_properties(path: str) -> None:
    """Read KEY=VALUE lines (# comments allowed) into os.environ. Real environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if "=" not in line:  # also skips [SECTION] headers
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'").strip()
        if key and value != "" and not os.environ.get(key):  # blank value = keep the built-in default
            os.environ[key] = value


# secrets file first, so a key present in both files is taken from auth.properties
_load_properties(os.getenv("AUTH_CONFIG", "auth.properties"))
_load_properties(os.getenv("SCANNER_CONFIG", "scanner_perplexity.properties"))

# ---------------- CONFIGURATION ----------------
MEGA_CAP = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "AMD", "AVGO", "JPM", "BAC", "XOM", "UNH", "COST", "NFLX",
]
UNIVERSE_SELECTION = os.getenv("UNIVERSE_SELECTION") or os.getenv("UNIVERSE", "sp500,nasdaq100")  # comma-separated group names; add ",russell2000" to include it
UNIVERSE_DIR = Path(os.getenv("UNIVERSE_DIR", "universes"))
UNIVERSE_CACHE_DAYS = int(os.getenv("UNIVERSE_CACHE_DAYS", "7"))
HEADLINE_SHORTLIST = int(os.getenv("HEADLINE_SHORTLIST", "50"))
CHUNK_SIZE = 100
MIN_PRICE = float(os.getenv("MIN_PRICE", "15.0"))
MAX_PRICE = float(os.getenv("MAX_PRICE", "450.0"))
MIN_AVG_VOL = int(os.getenv("MIN_AVG_VOL", "500000"))
TOP_N = int(os.getenv("TOP_N", "5"))
MARKET_FILTER = os.getenv("MARKET_FILTER", "1") == "1"  # trade only with the SPY trend
MIN_TRADE_SCORE = float(os.getenv("MIN_TRADE_SCORE", "65.0"))
MIN_ENTRY_REL_VOL = float(os.getenv("MIN_ENTRY_REL_VOL", "0.90"))  # after the close
MIN_ENTRY_REL_VOL_INTRADAY = float(os.getenv("MIN_ENTRY_REL_VOL_INTRADAY", "0.50"))  # today's bar is partial
SENTIMENT_CONFLICT_PENALTY = float(os.getenv("SENTIMENT_CONFLICT_PENALTY", "8.0"))
SENTIMENT_CONFLICT_LEVEL = 0.25
HEADLINE_MAX_AGE_DAYS = int(os.getenv("HEADLINE_MAX_AGE_DAYS", "5"))
HISTORY_PERIOD = os.getenv("HISTORY_PERIOD", "6mo")
ENABLE_DEBATE = os.getenv("ENABLE_DEBATE", "1") == "1"  # Bull/Bear/Judge pass on the top picks
BENCHMARK = "SPY"
SCORE_VERSION = "4"  # bump when the scoring changes, so outcomes stay comparable
ACCOUNT_SIZE = float(os.getenv("ACCOUNT_SIZE", "25000"))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", "0.01"))

ENABLE_OPTIONS = os.getenv("ENABLE_OPTIONS", "1") == "1"
OPTION_BUDGET = float(os.getenv("OPTION_BUDGET", str(ACCOUNT_SIZE * RISK_PER_TRADE_PCT)))
MIN_OI = int(os.getenv("MIN_OI", "50"))
MAX_BA_PCT = float(os.getenv("MAX_BA_PCT", "0.15"))
MAX_DEBIT_PCT = float(os.getenv("MAX_DEBIT_PCT", "0.50"))
ENABLE_SINGLE_LEGS = os.getenv("ENABLE_SINGLE_LEGS", "1") == "1"  # long call / long put when it fits the budget
ENABLE_SPREAD_FALLBACK = os.getenv("ENABLE_SPREAD_FALLBACK", "0") == "1"  # 0 = long call / long put only
SINGLE_MAX_IV_RV = float(os.getenv("SINGLE_MAX_IV_RV", "1.2"))
MAX_OTM_PCT = float(os.getenv("MAX_OTM_PCT", "0.05"))  # farthest out-of-the-money strike tried for a single leg
EXIT_TP1_PCT = float(os.getenv("EXIT_TP1_PCT", "0.50"))  # first target: +50% of the premium paid
EXIT_TP2_PCT = float(os.getenv("EXIT_TP2_PCT", "1.00"))  # second target: +100%
EXIT_TP1_SHARE = float(os.getenv("EXIT_TP1_SHARE", "0.50"))  # share of contracts sold at target 1
EXIT_STOP_PCT = float(os.getenv("EXIT_STOP_PCT", "0.70"))  # stop: option loses 70% of the premium

# Same folder and layout as scangoo_ai-v15.py, with fin_perplexity file names (point auto_orders.py at fin_perplexity_picks_<date>.csv)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output")
CSV_STEM = os.getenv("CSV_STEM", "fin_perplexity")
HTML_STEM = os.getenv("HTML_STEM", "fin_perplexity_report")

ENABLE_FINBERT = os.getenv("ENABLE_FINBERT", "1") == "1"
SENTIMENT_MODEL_ID = os.getenv("SENTIMENT_MODEL_ID", "ProsusAI/finbert")

LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "auto")

PREFERRED_LLM_CANDIDATES = [
    "openrouter/free",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "gpt-4o-mini",
]
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "0.20"))
EARNINGS_BLOCK_DAYS = int(os.getenv("EARNINGS_BLOCK_DAYS", "7"))
OPTION_WIDTHS = [1.0, 2.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0]

ET_TZ = ZoneInfo("America/New_York")
PT_TZ = ZoneInfo("America/Los_Angeles")
REPORT_TZ = ET_TZ  # file date follows New York, as in v15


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


# ---------------- TICKER UNIVERSE MANAGER ----------------
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ100_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
RUSSELL2000_URL = (
    "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/"
    "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
)
# download source and the fewest tickers a good download should contain
INDEX_MAX = {"sp500": 520, "nasdaq100": 130, "russell2000": 2300}  # a bigger list is the wrong table
INDEX_SOURCES = {
    "sp500": (SP500_URL, 450),
    "nasdaq100": (NASDAQ100_URL, 80),
    "russell2000": (RUSSELL2000_URL, 1500),
}


def _clean_tickers(raw) -> List[str]:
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


NASDAQ100_API = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
RUSSELL2000_CSV = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/latest-holdings.csv"
BROWSER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"


def _parse_constituents(name: str, text: str) -> List[str]:
    if text.lstrip().startswith("{") and '"parse"' in text[:60]:  # Wikipedia API reply
        text = json.loads(text)["parse"]["text"]["*"]
    elif text.lstrip().startswith("{"):  # Nasdaq JSON
        rows = json.loads(text)["data"]["data"]["rows"]
        return _clean_tickers(r["symbol"] for r in rows)
    if name == "russell2000":
        lines = text.splitlines()
        start = next((i for i, l in enumerate(lines) if "Ticker" in l and "Asset Class" in l), None)
        if start is None:
            raise ValueError(f"holdings header not found; response starts {text.strip()[:60]!r}")
        rows = csv.DictReader(io.StringIO("\n".join(lines[start:])))
        return _clean_tickers(
            r.get("Ticker") or r.get("Issuer Ticker") or ""
            for r in rows if r.get("Asset Class") == "Equity"
        )
    low, high = INDEX_SOURCES[name][1], INDEX_MAX[name]
    for table in pd.read_html(io.StringIO(text)):
        for col in table.columns:
            last = str(col[-1] if isinstance(col, tuple) else col).strip().lower()
            if last not in {"ticker", "symbol", "ticker symbol"}:  # exact header, not company names
                continue
            cells = table[col]
            cells = cells.iloc[:, 0] if isinstance(cells, pd.DataFrame) else cells
            tickers = _clean_tickers(cells)
            if low <= len(tickers) <= high:
                return tickers
    raise ValueError("constituent table not found")


def _download_index(name: str) -> List[str]:
    extra = {
        "nasdaq100": [
            "https://en.wikipedia.org/w/api.php?action=parse&page=Nasdaq-100&prop=text&format=json",
            NASDAQ100_API,
        ],
        "russell2000": [RUSSELL2000_CSV],
    }
    errors = []
    for url in [INDEX_SOURCES[name][0]] + extra.get(name, []):
        headers = {"User-Agent": BROWSER_AGENT, "Accept": "*/*"}
        if "wikipedia.org" in url:  # Wikimedia blocks browser look-alikes; its policy asks for an honest agent
            headers["User-Agent"] = "fin-perplexity-options-scanner/1.0 (personal research script)"
            headers["Api-User-Agent"] = headers["User-Agent"]
        if "nasdaq.com" in url:
            headers.update({"Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com",
                            "Referer": "https://www.nasdaq.com/", "Accept-Language": "en-US,en;q=0.9"})
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                tickers = _parse_constituents(name, resp.read().decode("utf-8-sig"))
            if INDEX_SOURCES[name][1] <= len(tickers) <= INDEX_MAX[name]:
                return tickers
            errors.append(f"only {len(tickers)} tickers")
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError(" | ".join(errors))


def _load_group(name: str) -> List[str]:
    if name == "megacap":
        return _read_list(UNIVERSE_DIR / "megacap.txt") or list(MEGA_CAP)
    if name == "custom":
        env = _clean_tickers(os.getenv("CUSTOM_TICKERS", "").split(","))
        return env or _read_list(UNIVERSE_DIR / "custom.txt")
    if name not in INDEX_SOURCES:  # any other list: universes/<name>.txt
        return _read_list(UNIVERSE_DIR / f"{name}.txt")

    manual = _read_list(UNIVERSE_DIR / f"{name}.txt")  # manual file overrides download
    if manual:
        return manual
    cache = UNIVERSE_DIR / "cache" / f"{name}.txt"
    cached = _read_list(cache)
    if cached and len(cached) > INDEX_MAX[name]:
        cached = []  # bad cache from an earlier wrong table
    if cached and time.time() - cache.stat().st_mtime < UNIVERSE_CACHE_DAYS * 86400:
        return cached
    try:
        fresh = _download_index(name)
        if not INDEX_SOURCES[name][1] <= len(fresh) <= INDEX_MAX[name]:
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


def download_history(tickers: List[str], period: Optional[str] = None, min_rows: int = 10) -> Dict[str, pd.DataFrame]:
    frames: Dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i:i + CHUNK_SIZE]
        try:
            data = yf.download(
                chunk, period=period or HISTORY_PERIOD, interval="1d", progress=False,
                auto_adjust=True, group_by="ticker",
            )
        except Exception as exc:
            print(f"Warning: download failed for {chunk[0]}..{chunk[-1]}: {exc}")
            continue
        if data is None or data.empty:
            continue
        if not isinstance(data.columns, pd.MultiIndex):  # single-ticker chunk comes back flat
            df = data.dropna(how="all")
            if len(chunk) == 1 and len(df) >= min_rows:
                frames[chunk[0]] = df
            continue
        for t in chunk:
            if t in data.columns.get_level_values(0):
                df = data[t].dropna(how="all")
                if len(df) >= min_rows:
                    frames[t] = df
    return frames


def price_prefilter(tickers: List[str]) -> Tuple[List[str], List[Dict[str, object]]]:
    """First filter: one cheap 5-day download keeps only MIN_PRICE..MAX_PRICE before the full history download."""
    quick = download_history(tickers, period="5d", min_rows=1)
    keep, rejected = [], []
    for tk in tickers:
        df = quick.get(tk)
        close = _series_1d(df, "Close").dropna() if df is not None else pd.Series(dtype=float)
        if close.empty:
            rejected.append({"ticker": tk, "bias": "", "reason": "NO_DATA"})
            continue
        px = float(close.iloc[-1])
        if px < MIN_PRICE:
            rejected.append({"ticker": tk, "bias": "", "reason": f"PRICE_BELOW_MIN({px:.2f}<{MIN_PRICE:g})"})
        elif px > MAX_PRICE:
            rejected.append({"ticker": tk, "bias": "", "reason": f"PRICE_ABOVE_MAX({px:.2f}>{MAX_PRICE:g})"})
        else:
            keep.append(tk)
    return keep, rejected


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
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=HEADLINE_MAX_AGE_DAYS)
    headlines = []
    for item in items:
        content = item.get("content") or {}
        title = item.get("title") or content.get("title")
        if not title:
            continue
        when = None
        try:
            if item.get("providerPublishTime"):
                when = datetime.datetime.fromtimestamp(int(item["providerPublishTime"]), datetime.timezone.utc)
            elif content.get("pubDate"):
                when = datetime.datetime.fromisoformat(str(content["pubDate"]).replace("Z", "+00:00"))
        except Exception:
            when = None
        if when is not None and when < cutoff:
            continue  # stale headline
        headlines.append(str(title))
        if len(headlines) >= max_items:
            break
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

    def _classify_headlines_finbert(self, headlines: List[str]) -> Tuple[List[str], List[float]]:
        results = self.pipe(headlines)
        labels, confs = [], []
        for item in results:
            lbl = str(item.get("label", "neutral")).lower()
            labels.append(lbl if lbl in {"positive", "negative", "neutral"} else "neutral")
            try:
                confs.append(min(1.0, max(0.0, float(item.get("score", 1.0)))))
            except (TypeError, ValueError):
                confs.append(1.0)
        return labels, confs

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
            labels, confs = self._classify_headlines_finbert(headlines)
        else:
            labels = [self._classify_headline_lightweight(h) for h in headlines]
            confs = [1.0] * len(labels)

        # FinBERT confidence weights each headline
        avg_score = sum(score_map[lbl] * c for lbl, c in zip(labels, confs)) / len(labels)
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
    sent_pts = ((aligned_sent + 1.0) / 2.0) * 25.0
    score += sent_pts
    reasons.append(f"Sentiment ({sent['engine']}): {sent['summary']} ({sent_pts:.1f}/25)")

    trend_pts = 0.0
    if (tech["price"] > tech["ema20"]) if is_bull else (tech["price"] < tech["ema20"]):
        trend_pts += 10.0
        reasons.append("Price above 20 EMA" if is_bull else "Price below 20 EMA")
    if (tech["ema20"] > tech["ema50"]) if is_bull else (tech["ema20"] < tech["ema50"]):
        trend_pts += 10.0
        reasons.append("20 EMA > 50 EMA (bullish trend)" if is_bull else "20 EMA < 50 EMA (bearish trend)")
    if (tech["macd"] > tech["macd_signal"]) if is_bull else (tech["macd"] < tech["macd_signal"]):
        trend_pts += 10.0
        reasons.append("MACD above Signal line" if is_bull else "MACD below Signal line")
    score += trend_pts

    rsi = tech["rsi14"]
    if is_bull:
        if 45 <= rsi <= 68:
            rsi_pts = 15.0
            reasons.append(f"Constructive bull RSI ({rsi})")
        elif 35 <= rsi < 45 or 68 < rsi <= 75:
            rsi_pts = 8.0
            reasons.append(f"Neutral/Extended bull RSI ({rsi})")
        else:
            rsi_pts = 3.0
            reasons.append(f"Extreme RSI caution ({rsi})")
    else:
        if 32 <= rsi <= 55:
            rsi_pts = 15.0
            reasons.append(f"Constructive bear RSI ({rsi})")
        elif 25 <= rsi < 32 or 55 < rsi <= 65:
            rsi_pts = 8.0
            reasons.append(f"Neutral/Extended bear RSI ({rsi})")
        else:
            rsi_pts = 3.0
            reasons.append(f"Extreme RSI caution ({rsi})")
    score += rsi_pts

    # 20-day return against the benchmark
    rs = tech.get("rs20")
    if rs is None:
        score += 10.0
    else:
        aligned_rs = rs if is_bull else -rs
        score += 20.0 if aligned_rs > 2.0 else 10.0 if aligned_rs > 0 else 0.0
        if aligned_rs > 0:
            reasons.append(f"Relative strength vs {BENCHMARK} {rs:+.1f}% (20d)")

    # volume counts only for the direction price moved today
    rel_vol = tech["rel_vol"]
    change = tech["price"] - tech["prev_close"]
    if (change > 0) if is_bull else (change < 0):
        score += min(10.0, max(0.0, (rel_vol / 1.5) * 10.0))
        if rel_vol >= 1.2:
            reasons.append(f"Elevated relative volume ({rel_vol}x) with the move")

    return round(score, 1), reasons


def build_trade_plan(
    ticker: str,
    tech: Dict[str, float],
    sent: Dict[str, object],
    headlines: List[str],
    market: str = "",
) -> Dict[str, object]:
    bull_score, bull_reasons = _score_direction("bull", tech, sent)
    bear_score, bear_reasons = _score_direction("bear", tech, sent)

    # on an exact tie follow the market trend instead of defaulting to bull
    if bull_score > bear_score or (bull_score == bear_score and market != "bear"):
        chosen_dir, side, score, reasons = "bull", "BULL", bull_score, bull_reasons
    else:
        chosen_dir, side, score, reasons = "bear", "BEAR", bear_score, bear_reasons

    # news that contradicts the trade costs points
    raw_sent = float(sent.get("raw_score", 0.0))
    aligned = raw_sent if chosen_dir == "bull" else -raw_sent
    if aligned <= -SENTIMENT_CONFLICT_LEVEL:
        score = round(score - SENTIMENT_CONFLICT_PENALTY, 1)
        reasons.append(f"Sentiment conflicts with direction (-{SENTIMENT_CONFLICT_PENALTY:g})")

    bias = ("LONG" if chosen_dir == "bull" else "SHORT") if score >= MIN_TRADE_SCORE else "WATCH"
    watch_reason = "" if bias != "WATCH" else f"Score {score} below {MIN_TRADE_SCORE:g}"

    vol_floor = MIN_ENTRY_REL_VOL_INTRADAY if _market_open(datetime.datetime.now(ET_TZ)) else MIN_ENTRY_REL_VOL
    if bias != "WATCH" and tech["rel_vol"] < vol_floor:
        bias = "WATCH"
        watch_reason = f"LOW_REL_VOL({tech['rel_vol']}x<{vol_floor:g}x)"
        reasons.append(f"Relative volume below {vol_floor:g}x")

    filtered = bool(MARKET_FILTER and market and market != chosen_dir and bias != "WATCH")
    if filtered:
        bias = "WATCH"
        reasons.append(f"Against {BENCHMARK} trend")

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
    )
    if bias == "WATCH":
        shares = 0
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
        "market_filtered": filtered,
        "watch_reason": watch_reason or ("MARKET_FILTER" if filtered else ""),
        "earnings_date": None,
        "debate": {},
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


def _next_earnings(tk) -> Optional[datetime.date]:
    try:
        dates = (tk.calendar or {}).get("Earnings Date") or []
        upcoming = [d for d in dates if d >= _report_date()]
        return min(upcoming) if upcoming else None
    except Exception:
        return None


def apply_earnings_gate(pick: Dict[str, object]) -> None:
    """Downgrade an actionable pick to WATCH when earnings fall inside the block window."""
    if pick["bias"] == "WATCH":
        return
    try:
        earnings = _next_earnings(yf.Ticker(str(pick["ticker"]).replace(".", "-")))
    except Exception:
        earnings = None
    pick["earnings_date"] = earnings
    if earnings and (earnings - _report_date()).days <= EARNINGS_BLOCK_DAYS:
        pick["bias"] = "WATCH"
        pick["suggested_shares"] = 0
        pick["watch_reason"] = f"EARNINGS_SOON({earnings.isoformat()})"
        pick["reasons"].append(f"Earnings {earnings.isoformat()} inside {EARNINGS_BLOCK_DAYS} days")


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


def _tick(x: float) -> float:
    return round(round(x / 0.05) * 0.05, 2) if x >= 0.05 else round(x, 2)


def ts_option_symbol(ticker: str, expiry: str, cp: str, strike: float) -> str:
    """TradeStation option symbol, e.g. 'GNRC 261218C240'."""
    d = datetime.date.fromisoformat(expiry)
    return f"{ticker.replace('-', '.')} {d:%y%m%d}{cp}{strike:g}"


def build_exit_ladder(entry_price: float, qty: int, cap: Optional[float] = None) -> Dict[str, object]:
    """Percent-of-premium exits. With 2+ contracts a share goes at target 1, the rest at target 2."""
    tp1 = entry_price * (1 + EXIT_TP1_PCT)
    tp2 = entry_price * (1 + EXIT_TP2_PCT)
    if cap is not None:  # a spread cannot be worth more than 95% of its width
        tp1, tp2 = min(tp1, cap), min(tp2, cap)
    stop = max(0.05, entry_price * (1 - EXIT_STOP_PCT))
    if qty >= 2:
        tp1_qty = max(1, min(qty - 1, int(round(qty * EXIT_TP1_SHARE))))
        tp2_qty = qty - tp1_qty
    else:
        tp1_qty, tp2_qty = qty, 0
    return {
        "tp1_price": _tick(tp1), "tp2_price": _tick(tp2), "stop_price": _tick(stop),
        "tp1_qty": tp1_qty, "tp2_qty": tp2_qty,
    }


def _exit_text(lad: Dict[str, object]) -> str:
    parts = [f"TP1 {lad['tp1_qty']}x @{lad['tp1_price']:.2f} (+{EXIT_TP1_PCT:.0%})"]
    if lad["tp2_qty"]:
        parts.append(f"TP2 {lad['tp2_qty']}x @{lad['tp2_price']:.2f} (+{EXIT_TP2_PCT:.0%})")
    parts.append(f"stop all @{lad['stop_price']:.2f} (-{EXIT_STOP_PCT:.0%})")
    return "; ".join(parts)


def build_option_plan(pick: Dict[str, object], budget: float) -> Tuple[Optional[Dict[str, object]], str]:
    if not ENABLE_OPTIONS:
        return None, "OPTIONS_DISABLED"
    if budget <= 0:
        return None, "NO_OPTION_BUDGET"

    if pick.get("bias") == "WATCH":
        return None, "MARKET_FILTER" if pick.get("market_filtered") else "WATCH_NO_TRADE"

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
        earnings = pick.get("earnings_date") or _next_earnings(tk)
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

    base = {
        "ticker": pick["ticker"],
        "symbol": str(pick["ticker"]).replace("-", "."),
        "direction": pick["direction"],
        "bias": pick["bias"],
        "expiry": expiry,
        "opt_type": opt_tag,
        "earnings": earnings_note,
    }

    # 1) single long call / put: ATM first, then up to MAX_OTM_PCT out of the money, first one that fits the budget
    if ENABLE_SINGLE_LEGS:
        strikes = sorted((s for s in rows if sign * (s - atm) >= 0 and abs(s - price) <= MAX_OTM_PCT * price + 1e-9),
                         key=lambda s: sign * s)
        single_fail = "NO_STRIKE_IN_RANGE"
        cheapest = None
        for strike in strikes:
            mid, bad_q = _option_mid(rows[strike])
            if bad_q or mid is None:
                single_fail = bad_q or "QUOTE_ERR"
                continue
            iv_s = _num(rows[strike].get("impliedVolatility"))
            iv_rv_s = round(iv_s / rv20, 2) if (iv_s > 0 and rv20 > 0) else None
            if iv_rv_s is None or iv_rv_s > SINGLE_MAX_IV_RV:
                single_fail = f"IV_RV({iv_rv_s})>{SINGLE_MAX_IV_RV:g}" if iv_rv_s else "IV_UNKNOWN"
                continue
            limit = _tick(mid)
            cost = limit * 100.0
            if cost > budget or cost <= 0:
                cheapest = cost if cheapest is None else min(cheapest, cost)
                single_fail = f"OVER_BUDGET(cheapest ${cheapest:.0f} > ${budget:.0f})"
                continue
            qty = int(budget // cost)
            lad = build_exit_ladder(limit, qty)
            max_profit = "Unlimited" if is_bull else round((strike - limit) * 100.0 * qty)
            return {
                **base,
                "strategy": "Long Call" if is_bull else "Long Put",
                "qty": qty,
                "opt_symbol": ts_option_symbol(str(pick["ticker"]), expiry, opt_tag, strike),
                "short_symbol": "",
                "limit_price": limit,
                **lad,
                "entry": f"BTO {strike:g}{opt_tag} @ <={limit:.2f}",
                "max_loss": round(cost * qty * EXIT_STOP_PCT),  # stop caps the loss at 70% of the premium
                "max_profit": max_profit,
                "iv_rv": iv_rv_s,
                "exit": _exit_text(lad),
            }, "READY"

    if not ENABLE_SPREAD_FALLBACK:
        return None, f"NO_SINGLE_LEG:{single_fail if ENABLE_SINGLE_LEGS else 'SINGLES_DISABLED'}"

    if iv_rv > 2.0:
        return None, f"IV_TOO_RICH({iv_rv:.1f}x)"

    # 2) debit spread fallback with the same percent-of-premium ladder
    strategy = "Bull Call Spread" if is_bull else "Bear Put Spread"
    target_width = max(1.5 * atr, 0.03 * price)
    nearest_idx = min(range(len(OPTION_WIDTHS)), key=lambda i: abs(OPTION_WIDTHS[i] - target_width))
    fail_reason = "NO_SHORT_STRIKE" if not ENABLE_SINGLE_LEGS else "NO_FIT_SINGLE_OR_SPREAD"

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
        debit = _tick(long_mid - short_mid)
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
        lad = build_exit_ladder(debit, qty, cap=0.95 * real_width)
        return {
            **base,
            "strategy": strategy,
            "qty": qty,
            "opt_symbol": ts_option_symbol(str(pick["ticker"]), expiry, opt_tag, atm),
            "short_symbol": ts_option_symbol(str(pick["ticker"]), expiry, opt_tag, short),
            "limit_price": debit,
            **lad,
            "entry": f"BTO {atm:g}{opt_tag} / STO {short:g}{opt_tag} @ <={debit:.2f}",
            "max_loss": round(cost_per_spread * qty * EXIT_STOP_PCT),
            "max_profit": round((real_width - debit) * 100.0 * qty),
            "iv_rv": iv_rv,
            "exit": _exit_text(lad),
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
            "User-Agent": "fin-perplexity-options-scanner/1.0",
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
                "guard", "orpheus", "vision",
            )
            for mid in available_ids:
                low = mid.lower()
                if not any(tok in low for tok in skip_tokens) and mid not in candidates:
                    candidates.append(mid)
                    if len(candidates) >= 6:
                        break
    except Exception as exc:
        print(f"Warning: /models discovery failed ({exc}); using the built-in model list.")

    return candidates or list(PREFERRED_LLM_CANDIDATES)


def _fallback_research_note(pick: Dict[str, object], note_prefix: str = "") -> str:
    tech = pick["technicals"]
    headlines_list = pick.get("headlines") or []
    hl_text = "; ".join(headlines_list) if headlines_list else "No recent headlines."
    prefix = f"{note_prefix} " if note_prefix else ""
    opt = pick.get("option_trade")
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
    opt = pick.get("option_trade")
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
            "max_tokens": 700,
        }).encode("utf-8")

        req = urllib.request.Request(
            LLM_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {LLM_API_KEY}",
                "User-Agent": "fin-perplexity-options-scanner/1.0",
            },
            method="POST",
        )

        for attempt in range(2):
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
        _fallback_research_note(pick, f"[LLM fallback ({last_error})]"),
        f"deterministic-fallback ({last_error})",
        attempted,
    )


def _llm_chat(messages, candidates, max_tokens=900, temperature=0.2):
    """Try each candidate model once (two tries on HTTP 429). Returns (content, model_id, error)."""
    last_error = ""
    for model_id in candidates[:4]:
        payload = json.dumps({"model": model_id, "messages": messages,
                              "temperature": temperature, "max_tokens": max_tokens}).encode("utf-8")
        req = urllib.request.Request(
            LLM_API_URL, data=payload, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}",
                     "User-Agent": "fin-perplexity-options-scanner/1.0"},
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = (data.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
                if content:
                    return content, model_id, ""
                last_error = f"{model_id}: empty response"
            except urllib.error.HTTPError as exc:
                last_error = f"{model_id}: HTTP {exc.code}"
                if exc.code == 429 and attempt == 0:
                    time.sleep(random.uniform(0.5, 1.5))
                    continue
            except Exception as exc:
                last_error = f"{model_id}: {exc}"
            break
    return "", "", last_error


def run_debate(pick: Dict[str, object], candidates: List[str]) -> Dict[str, object]:
    """Bull / Bear / Judge in one JSON reply. Unusable output leaves the verdict empty (no veto)."""
    empty = {"bull": "", "bear": "", "verdict": "", "conviction": "", "judge_reason": "", "model": ""}
    if not (ENABLE_DEBATE and LLM_API_URL and LLM_API_KEY and candidates):
        return empty
    tech = pick["technicals"]
    prompt = (
        f"Ticker {pick['ticker']} proposed {pick['bias']} ({pick['direction']}), score {pick['confidence_score']}/100. "
        f"Price {pick['price']}, EMA20 {tech['ema20']}, EMA50 {tech['ema50']}, RSI {tech['rsi14']}, "
        f"RelVol {tech['rel_vol']}x, ATR {tech['atr14']}. Sentiment: {pick['sentiment']}. "
        f"Headlines: {'; '.join(pick.get('headlines') or []) or 'none'}. "
        'Reply with JSON only: {"bull": "<one sentence>", "bear": "<one sentence>", '
        '"verdict": "KEEP" or "WATCH", "conviction": "LOW" or "MED" or "HIGH", "judge_reason": "<one sentence>"}. '
        "Choose WATCH if the news or setup does not support the proposed direction."
    )
    content, model, err = _llm_chat(
        [{"role": "system", "content": "You are a Bull analyst, a Bear analyst and a neutral Judge. Be factual and brief."},
         {"role": "user", "content": prompt}], candidates)
    if not content:
        print(f"{pick['ticker']}: debate unavailable ({err})")
        return empty
    match = re.search(r"\{.*\}", content, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    verdict = str(data.get("verdict", "")).strip().upper()
    conviction = str(data.get("conviction", "")).strip().upper()
    if verdict not in {"KEEP", "WATCH"}:
        print(f"{pick['ticker']}: debate reply not parseable; no verdict recorded")
        return {**empty, "judge_reason": " ".join(content.split())[:240], "model": model}
    return {
        "bull": str(data.get("bull", "")), "bear": str(data.get("bear", "")),
        "verdict": verdict, "conviction": conviction if conviction in {"LOW", "MED", "HIGH"} else "",
        "judge_reason": str(data.get("judge_reason", "")), "model": model,
    }


# ---------------- REPORTING (same files and layout as scangoo_ai-v15.py) ----------------
PICK_COLS = ["run", "ticker", "bias", "reason", "score", "news", "ai_conviction",
             "ai_reason", "strategy", "expiry", "qty", "entry", "exit", "max_loss",
             "max_profit", "price", "iv_rv", "sector", "stop", "target",
             "shares", "level", "earnings", "symbol", "opt_type", "opt_symbol", "short_symbol",
             "limit_price", "tp1_price", "tp2_price", "stop_price", "tp1_qty", "tp2_qty"]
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


def dated_path(base, day, out_dir):
    """scan.csv -> <out_dir>/scan_2026-12-15.csv. A folder in the name wins over out_dir."""
    folder, name = os.path.split(base)
    stem, ext = os.path.splitext(name)
    stem = re.sub(r"_[0-9]{4}-[0-9]{2}-[0-9]{2}$", "", stem)
    folder = folder or out_dir
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{stem}_{day}{ext}")


def write_html_report(base, run, out_dir="output", kind="picks"):
    """kind is picks or rejected. One dated file per kind per day; each run is a new section."""
    day = run["day"]
    stem, ext = os.path.splitext(base or "scan_report.html")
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
    """EXCHANGE:SYMBOL as in v15; plain symbol if Yahoo does not say which exchange."""
    try:
        code = yf.Ticker(symbol).info["exchange"]
    except Exception:
        code = ""
    exchange = {"NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NYQ": "NYSE"}.get(code)
    symbol = symbol.replace("-", ".")
    return f"{exchange}:{symbol}" if exchange else symbol


def save_reports(
    picks: List[Dict[str, object]],
    rejected: List[Dict[str, object]],
    pills: List[str],
) -> None:
    now = datetime.datetime.now(ET_TZ)
    stamp = now.isoformat(timespec="seconds")
    day = now.strftime("%Y-%m-%d")

    rows, trades = [], []
    for p in picks:
        opt = p.get("option_trade") if isinstance(p.get("option_trade"), dict) else {}
        price = p["price"]
        llm_note = not str(p.get("research_model_used", "")).startswith("deterministic")
        row = {
            **opt,
            "run": stamp,
            "ticker": _broker_ticker(p["ticker"]),
            "symbol": p["ticker"].replace("-", "."),
            "bias": p["direction"],
            "reason": "" if opt else p.get("option_status"),
            "score": p["confidence_score"],
            "news": p.get("news_code", "MIXED"),
            "ai_conviction": (p.get("debate") or {}).get("conviction", ""),
            "ai_reason": " ".join(str(
                (p.get("debate") or {}).get("judge_reason") or (p.get("ai_research", "") if llm_note else "")
            ).split()),
            "price": price,
            "level": p["trigger"],
            "sector": "",
            "stop": p["stop_loss"],
            "target": p["target_1"],
            "shares": p["suggested_shares"],
            "earnings": opt.get("earnings") or (p["earnings_date"].isoformat() if p.get("earnings_date") else ""),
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
    # the option_trade key holds status text in the HTML table, not the CSV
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


# ---------------- OUTCOME LOG ----------------
OUTCOME_FILE = "outcomes_fin_perplexity.csv"
HORIZONS = (1, 5, 10)
OUTCOME_COLS = (
    ["date", "run", "score_version", "ticker", "direction", "bias", "score", "picked",
     "strategy", "market", "price", "stop", "target", "spy_price"]
    + [f"{k}_{n}d" for n in HORIZONS for k in ("ret", "vs_spy")]
    + ["first_hit"]
)


def _market_open(now: datetime.datetime) -> bool:
    """Regular weekday hours. Holidays and early closes are not checked."""
    return now.weekday() < 5 and datetime.time(9, 30) <= now.time() < datetime.time(16, 0)


def update_outcomes(plans, picks, market: str, spy_price: Optional[float]) -> None:
    """One row per day, ticker and direction (first scan wins); fills results later.

    Returns are on the stock (not the option), signed by direction, from the scan
    price to the close 1/5/10 trading days later. No costs or slippage.
    """
    path = Path(OUTPUT_DIR) / OUTCOME_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    now = datetime.datetime.now(ET_TZ)
    today = now.date().isoformat()
    if not _market_open(now):
        print("Market closed: no new picks added to the outcome log.")
        plans = []
    seen = {(r["date"], r["ticker"], r["direction"], r["score_version"]) for r in rows}
    picked = {p["ticker"] for p in picks}
    for p in plans:
        if (today, p["ticker"], p["direction"], SCORE_VERSION) in seen:
            continue
        opt = p.get("option_trade") if isinstance(p.get("option_trade"), dict) else {}
        rows.append({
            "date": today, "run": now.isoformat(timespec="seconds"),
            "score_version": SCORE_VERSION, "ticker": p["ticker"],
            "direction": p["direction"], "bias": p["bias"], "score": p["confidence_score"],
            "picked": int(p["ticker"] in picked), "strategy": opt.get("strategy", ""),
            "market": market, "price": p["price"],
            "stop": p["stop_loss"],
            "target": p["target_1"],
            "spy_price": spy_price or "",
        })

    last = f"ret_{HORIZONS[-1]}d"
    open_rows = [r for r in rows if not r.get(last) and r["date"] < today]
    if open_rows:
        frames = download_history(sorted({r["ticker"] for r in open_rows} | {BENCHMARK}))
        spy = frames.get(BENCHMARK)
        for r in open_rows:
            df = frames.get(r["ticker"])
            if df is None:
                continue
            days = df.index.strftime("%Y-%m-%d")
            # completed sessions after the scan date only
            done = (days > r["date"]) & ((days < today) | (now.hour >= 17))
            later = df[done].head(HORIZONS[-1])
            sign = 1 if r["direction"] == "bull" else -1
            price, stop, target = float(r["price"]), float(r["stop"]), float(r["target"])
            hit = ""
            for _, bar in later.iterrows():
                worst = bar["Low"] if sign == 1 else bar["High"]
                best = bar["High"] if sign == 1 else bar["Low"]
                if (worst - stop) * sign <= 0:  # both in one bar counts as stop
                    hit = "stop"
                    break
                if (best - target) * sign >= 0:
                    hit = "target"
                    break
            for n in HORIZONS:
                if len(later) < n:
                    continue
                ret = sign * (float(later["Close"].iloc[n - 1]) / price - 1) * 100
                r[f"ret_{n}d"] = round(ret, 2)
                if spy is not None and r.get("spy_price"):
                    end = spy["Close"].get(later.index[n - 1])
                    if end is not None:
                        move = sign * (float(end) / float(r["spy_price"]) - 1) * 100
                        r[f"vs_spy_{n}d"] = round(ret - move, 2)
            r["first_hit"] = hit or ("none" if len(later) >= HORIZONS[-1] else "")

    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTCOME_COLS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    for flag, label in (("1", "picked"), ("0", "not picked")):
        vals = [float(r["vs_spy_5d"]) for r in rows
                if str(r["picked"]) == flag and r.get("vs_spy_5d") not in ("", None)]
        if vals:
            print(f"Outcomes ({label}): {len(vals)} rows, avg 5-day return vs {BENCHMARK} {sum(vals) / len(vals):+.2f}%")
    print(f"Outcome log: {path} ({len(rows)} rows)")


def run_daily_scan(selection: str = UNIVERSE_SELECTION) -> None:
    universe = load_universe(selection)
    if not universe:
        raise SystemExit("No tickers to scan.")
    universe, rejected_price = price_prefilter(universe)
    print(f"Price filter ${MIN_PRICE:g}-${MAX_PRICE:g}: kept {len(universe)}, dropped {len(rejected_price)}")
    if not universe:
        raise SystemExit("No tickers passed the price filter.")
    frames = download_history(list(dict.fromkeys(universe + [BENCHMARK])))
    spy = frames.get(BENCHMARK)
    if BENCHMARK not in universe:
        frames.pop(BENCHMARK, None)
    market, spy_ret20, spy_price = "", None, None
    if spy is not None and len(spy) > 50:
        close = _series_1d(spy, "Close").dropna()
        spy_price = float(close.iloc[-1])
        spy_ret20 = (spy_price / float(close.iloc[-21]) - 1) * 100
        market = "bull" if spy_price > float(close.ewm(span=50, adjust=False).mean().iloc[-1]) else "bear"
        print(f"Market: {BENCHMARK} is {'above' if market == 'bull' else 'below'} its 50 EMA")
    else:
        print(f"Warning: no {BENCHMARK} data; market filter and relative strength are off.")
    print(f"Price history received for {len(frames)} of {len(universe)} tickers")

    rejected = rejected_price + [{"ticker": t, "bias": "", "reason": "NO_DATA"} for t in universe if t not in frames]
    screened = []
    for ticker, df in frames.items():
        try:
            tech = compute_technicals(df)
            if not (MIN_PRICE <= tech["price"] <= MAX_PRICE) or tech["avg_vol20"] < MIN_AVG_VOL:
                why = f"AVG_VOL({tech['avg_vol20']}<{MIN_AVG_VOL})" if tech["avg_vol20"] < MIN_AVG_VOL else "PRICE_OUT_OF_RANGE"
                rejected.append({"ticker": ticker, "bias": "", "reason": why})
                continue
            if spy_ret20 is not None:
                close = _series_1d(df, "Close").dropna()
                if len(close) > 20:
                    tech["rs20"] = round((float(close.iloc[-1] / close.iloc[-21]) - 1) * 100 - spy_ret20, 2)
            screened.append((ticker, tech))
        except Exception as exc:
            print(f"Warning: skipping {ticker} during market scan: {exc}")
            rejected.append({"ticker": ticker, "bias": "", "reason": f"DATA_ERR:{exc}"})

    # Rank on technicals first so headlines are fetched only for the strongest names
    def tech_rank(item):
        neutral = {"raw_score": 0.0, "engine": "none", "summary": ""}
        tech = item[1]
        best = max(_score_direction(d, tech, neutral)[0] for d in ("bull", "bear"))
        return best, tech["rel_vol"]

    screened.sort(key=tech_rank, reverse=True)
    candidates = [(t, tech, fetch_headlines(t)) for t, tech in screened[:HEADLINE_SHORTLIST]]

    scorer = SentimentScorer()
    plans = [
        build_trade_plan(t, tech, scorer.score_headlines(hl), hl, market)
        for t, tech, hl in candidates
    ]
    for p in plans:
        apply_earnings_gate(p)  # before ranking, so a WATCH name cannot hold a pick slot
    plans.sort(key=lambda x: (x["bias"] != "WATCH", x["confidence_score"], x["technicals"]["rel_vol"]), reverse=True)
    actionable = [p for p in plans if p["bias"] != "WATCH"]
    top_picks = actionable[:TOP_N]
    rejected += [
        {"ticker": p["ticker"], "bias": p["direction"], "reason": "MAX_PICKS", "score": p["confidence_score"]}
        for p in actionable[TOP_N:]
    ]
    rejected += [
        {"ticker": p["ticker"], "bias": p["direction"], "reason": p.get("watch_reason") or "WATCH",
         "score": p["confidence_score"]}
        for p in plans if p["bias"] == "WATCH"
    ]
    rejected += [{"ticker": t, "bias": "", "reason": "BELOW_SHORTLIST"} for t, _ in screened[HEADLINE_SHORTLIST:]]

    model_candidates = (
        resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
        if (LLM_API_URL and LLM_API_KEY)
        else []
    )
    for pick in top_picks:
        pick["debate"] = run_debate(pick, model_candidates)
        if pick["debate"].get("verdict") == "WATCH":
            pick["bias"], pick["suggested_shares"] = "WATCH", 0
            pick["watch_reason"] = f"JUDGE_WATCH: {pick['debate'].get('judge_reason', '')}"[:200]
    rejected += [
        {"ticker": p["ticker"], "bias": p["direction"], "reason": p["watch_reason"],
         "score": p["confidence_score"], "ai_conviction": p["debate"].get("conviction", "")}
        for p in top_picks if p["bias"] == "WATCH"
    ]
    top_picks = [p for p in top_picks if p["bias"] != "WATCH"]

    for pick in top_picks:
        try:
            opt_plan, opt_status = build_option_plan(pick, OPTION_BUDGET)
        except Exception as exc:
            opt_plan, opt_status = None, f"OPT_ERR:{exc}"
        pick["option_trade"] = opt_plan
        pick["option_status"] = opt_status

    if model_candidates:
        print(
            f"LLM candidates (LLM_MODEL={LLM_MODEL}): trying {', '.join(model_candidates[:4])}"
            f" | not tried: {', '.join(model_candidates[4:]) or 'none'}"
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
        rejected,
        [
            f"universe {selection}", f"scanned {len(universe)}, shortlisted {len(candidates)}",
            f"risk/trade ${OPTION_BUDGET:.0f}", f"sentiment: {scorer.model_id}",
            f"research: {research_models_label}",
            f"min score {MIN_TRADE_SCORE:g}, debate {'on' if ENABLE_DEBATE and model_candidates else 'off'}",
        ],
    )
    try:
        update_outcomes(plans, top_picks, market, spy_price)
    except Exception as exc:
        print(f"Warning: outcome log not updated: {exc}")
    if not _market_open(datetime.datetime.now(ET_TZ)):
        print("Note: options market is closed, so NO_LIVE_QUOTE is expected.")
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
    parser = argparse.ArgumentParser(description="Daily multi-option stock scanner")
    parser.add_argument(
        "--universe", default=UNIVERSE_SELECTION,
        help="comma-separated: megacap, sp500, nasdaq100, russell2000, custom, or a list name",
    )
    run_daily_scan(parser.parse_args().universe)