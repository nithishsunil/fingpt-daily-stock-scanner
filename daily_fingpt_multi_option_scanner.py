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
REPORT_DIR = os.getenv("REPORT_DIR", "reports")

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
    ).dropna(subset=["Close", "High", "Low"])
    if len(aligned) < 2:
        raise ValueError("Insufficient valid OHLC rows")

    c = aligned["Close"]
    h = aligned["High"]
    l = aligned["Low"]
    v = aligned["Volume"].fillna(0.0)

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


# ---------------- SCORING & RISK RULES ----------------
def build_trade_plan(
    ticker: str,
    tech: Dict[str, float],
    sent: Dict[str, object],
    headlines: List[str],
) -> Dict[str, object]:
    score = 0.0
    reasons: List[str] = []

    raw_sent = float(sent["raw_score"])
    sent_pts = ((raw_sent + 1.0) / 2.0) * 30.0
    score += sent_pts
    reasons.append(f"Sentiment ({sent['engine']}): {sent['summary']} ({sent_pts:.1f}/30)")

    trend_pts = 0.0
    if tech["price"] > tech["ema20"]:
        trend_pts += 12.0
        reasons.append("Price above 20 EMA")
    if tech["ema20"] > tech["ema50"]:
        trend_pts += 12.0
        reasons.append("20 EMA > 50 EMA (bullish trend)")
    if tech["macd"] > tech["macd_signal"]:
        trend_pts += 11.0
        reasons.append("MACD above Signal line")
    score += trend_pts

    rsi = tech["rsi14"]
    if 45 <= rsi <= 68:
        rsi_pts = 20.0
        reasons.append(f"Constructive RSI ({rsi})")
    elif 35 <= rsi < 45 or 68 < rsi <= 75:
        rsi_pts = 10.0
        reasons.append(f"Neutral/Extended RSI ({rsi})")
    else:
        rsi_pts = 4.0
        reasons.append(f"Extreme RSI caution ({rsi})")
    score += rsi_pts

    rel_vol = tech["rel_vol"]
    vol_pts = min(15.0, max(0.0, (rel_vol / 1.5) * 15.0))
    score += vol_pts
    if rel_vol >= 1.2:
        reasons.append(f"Elevated relative volume ({rel_vol}x)")

    entry = tech["price"]
    atr_val = tech["atr14"] if tech["atr14"] > 0 else max(0.25, round(entry * 0.02, 2))
    risk_per_share = max(0.01, round(1.5 * atr_val, 2))
    stop = round(entry - risk_per_share, 2)
    target1 = round(entry + 2.0 * risk_per_share, 2)
    target2 = round(entry + 3.0 * risk_per_share, 2)

    max_risk_dollars = ACCOUNT_SIZE * RISK_PER_TRADE_PCT
    shares = int(max_risk_dollars // risk_per_share)

    return {
        "ticker": ticker,
        "confidence_score": round(score, 1),
        "bias": "LONG" if score >= 60 else "WATCH",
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
    }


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
    return (
        f"{prefix}Catalyst & News: {pick['sentiment']} across recent headlines ({hl_text}). "
        f"Technical Setup: Price is {'above' if tech['price'] > tech['ema20'] else 'below'} key moving averages "
        f"with RSI at {tech['rsi14']}, MACD {'above' if tech['macd'] > tech['macd_signal'] else 'below'} signal, "
        f"and relative volume at {tech['rel_vol']}x. "
        f"Risk Plan: Stop at ${pick['stop_loss']} (1.5x ATR ${tech['atr14']}), "
        f"targeting ${pick['target_1']} (T1) and ${pick['target_2']} (T2)."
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
    prompt = (
        f"Write a concise 3-bullet research note (Catalyst/News, Technical Setup, Key Risk) "
        f"for {pick['ticker']} ({pick['bias']}, score {pick['confidence_score']}/100). "
        f"Entry ${pick['entry']}, Stop ${pick['stop_loss']}, T1 ${pick['target_1']}, T2 ${pick['target_2']}, "
        f"EMA20 ${tech['ema20']}, EMA50 ${tech['ema50']}, RSI {tech['rsi14']}, "
        f"RelVol {tech['rel_vol']}x, ATR ${tech['atr14']}, Sentiment: {pick['sentiment']}. "
        f"Headlines: {'; '.join(headlines_list)}"
    )

    last_error = ""
    for model_id in candidates[:4]:
        payload = json.dumps({
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a concise, objective equity research assistant. Keep it factual and brief.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 220,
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
def save_reports(picks: List[Dict[str, object]], out_dir: str = REPORT_DIR) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    date_str = datetime.date.today().isoformat()

    json_path = Path(out_dir) / f"scan_{date_str}.json"
    json_path.write_text(json.dumps(picks, indent=2), encoding="utf-8")

    md_lines = [f"# Daily Stock Scan — {date_str}", ""]
    for i, p in enumerate(picks, 1):
        tech = p["technicals"]
        md_lines.append(f"## {i}. {p['ticker']} — {p['bias']} (Score: {p['confidence_score']}/100)")
        md_lines.append(f"- **Entry:** ${p['entry']} | **Stop:** ${p['stop_loss']} | **Target 1:** ${p['target_1']} | **Target 2:** ${p['target_2']} | **Size:** {p['suggested_shares']} sh")
        md_lines.append(f"- **Sentiment:** {p['sentiment']} | **RSI-14:** {tech['rsi14']} | **RelVol:** {tech['rel_vol']}x | **ATR-14:** ${tech['atr14']}")
        md_lines.append(f"- **AI Research:** {p['ai_research']}")
        reasons_joined = "; ".join(html_lib.escape(str(r)) for r in p["reasons"])
        md_lines.append(f"- **Why:** {reasons_joined}")
        md_lines.append("")
    md_path = Path(out_dir) / f"scan_{date_str}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    cards_html = []
    for i, p in enumerate(picks, 1):
        tech = p["technicals"]
        badge_cls = "long" if p["bias"] == "LONG" else "watch"
        reasons_li = "".join(f"<li>{html_lib.escape(str(r))}</li>" for r in p["reasons"])
        hl_li = "".join(f"<li>{html_lib.escape(str(h))}</li>" for h in p["headlines"])
        cards_html.append(
            f"""
            <article class="card">
              <div class="card-header">
                <div>
                  <span class="rank">#{i}</span>
                  <h2>{html_lib.escape(str(p['ticker']))}</h2>
                  <span class="badge {badge_cls}">{html_lib.escape(str(p['bias']))}</span>
                </div>
                <div class="score">Score: <strong>{p['confidence_score']}</strong>/100</div>
              </div>

              <div class="levels">
                <div><span>Entry</span><strong>${p['entry']}</strong></div>
                <div><span>Stop</span><strong>${p['stop_loss']}</strong></div>
                <div><span>Target 1 (1:2)</span><strong>${p['target_1']}</strong></div>
                <div><span>Target 2 (1:3)</span><strong>${p['target_2']}</strong></div>
                <div><span>Size</span><strong>{p['suggested_shares']} sh</strong></div>
              </div>

              <div class="metrics">
                <span><strong>Sentiment:</strong> {html_lib.escape(str(p['sentiment']))}</span>
                <span><strong>RSI-14:</strong> {tech['rsi14']}</span>
                <span><strong>RelVol:</strong> {tech['rel_vol']}x</span>
                <span><strong>ATR-14:</strong> ${tech['atr14']}</span>
                <span><strong>EMA20 / EMA50:</strong> ${tech['ema20']} / ${tech['ema50']}</span>
              </div>

              <div class="section">
                <h3>AI Research</h3>
                <p>{html_lib.escape(str(p['ai_research']))}</p>
              </div>

              <div class="section">
                <h3>Signal Breakdown</h3>
                <ul>{reasons_li}</ul>
              </div>

              <div class="section">
                <h3>Recent Headlines</h3>
                <ul>{hl_li}</ul>
              </div>
            </article>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Daily Stock Scan — {date_str}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .container {{ max-width: 960px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 1.75rem; }}
    .sub {{ color: #94a3b8; margin-bottom: 24px; font-size: 0.9rem; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 18px; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .card-header > div:first-child {{ display: flex; align-items: center; gap: 10px; }}
    .card-header h2 {{ margin: 0; font-size: 1.3rem; }}
    .rank {{ color: #94a3b8; font-weight: 600; }}
    .badge {{ padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
    .badge.long {{ background: #14532d; color: #86efac; }}
    .badge.watch {{ background: #713f12; color: #fde047; }}
    .score {{ font-size: 1rem; color: #cbd5e1; }}
    .levels {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; background: #0f172a; padding: 12px; border-radius: 8px; margin-bottom: 14px; }}
    .levels div span {{ display: block; font-size: 0.75rem; color: #94a3b8; }}
    .levels div strong {{ font-size: 1rem; color: #f8fafc; }}
    .metrics {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 14px; }}
    .section {{ margin-top: 12px; }}
    .section h3 {{ margin: 0 0 6px; font-size: 0.95rem; color: #93c5fd; }}
    .section p, .section ul {{ margin: 0; font-size: 0.9rem; line-height: 1.45; }}
    .section ul {{ padding-left: 18px; }}
    .disclaimer {{ margin-top: 24px; font-size: 0.8rem; color: #94a3b8; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Daily Stock Scan — {date_str}</h1>
    <div class="sub">Account: ${ACCOUNT_SIZE:,.0f} | Max Risk/Trade: {RISK_PER_TRADE_PCT*100:.1f}% (${ACCOUNT_SIZE*RISK_PER_TRADE_PCT:,.0f}) | Stop: 1.5x ATR | Targets: 1:2 / 1:3</div>
    {''.join(cards_html)}
    <p class="disclaimer">Disclaimer: Automated scans, technical indicators, sentiment scores, and AI-generated notes are for research and informational purposes only, not financial advice.</p>
  </div>
</body>
</html>
"""
    html_path = Path(out_dir) / f"scan_{date_str}.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"Saved reports: {md_path}, {json_path}, and {html_path}")


def run_daily_scan() -> None:
    candidates = []
    for ticker in UNIVERSE:
        df = yf.download(ticker, period="3mo", interval="1d", progress=False, auto_adjust=True)
        if df is None or len(df) < 10:
            continue
        try:
            tech = compute_technicals(df)
        except Exception:
            continue
        if tech["price"] < MIN_PRICE or tech["avg_vol20"] < MIN_AVG_VOL:
            continue
        headlines = fetch_headlines(ticker)
        candidates.append((ticker, tech, headlines))

    scorer = SentimentScorer()
    plans = []
    for ticker, tech, headlines in candidates:
        sent = scorer.score_headlines(headlines)
        plan = build_trade_plan(ticker, tech, sent, headlines)
        plans.append(plan)

    plans.sort(key=lambda x: x["confidence_score"], reverse=True)
    top_picks = plans[:TOP_N]

    model_candidates = (
        resolve_model_candidates(LLM_API_URL, LLM_API_KEY, LLM_MODEL)
        if (LLM_API_URL and LLM_API_KEY)
        else []
    )
    for pick in top_picks:
        pick["ai_research"] = generate_ai_research(pick, model_candidates=model_candidates)

    save_reports(top_picks)
    for p in top_picks:
        print(
            f"[{p['bias']}] {p['ticker']} | Score: {p['confidence_score']} | "
            f"Entry: ${p['entry']} | Stop: ${p['stop_loss']} | "
            f"T1: ${p['target_1']} | T2: ${p['target_2']}"
        )


if __name__ == "__main__":
    run_daily_scan()