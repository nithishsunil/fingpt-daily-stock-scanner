"""Minimal TradeStation API v3 client (SIM by default).

Credentials come from the environment (GitHub Secrets) or auth.properties:
TS_CLIENT_ID, TS_CLIENT_SECRET, TS_REFRESH_TOKEN, TS_SIM_ACCOUNT_ID, TS_LIVE_ACCOUNT_ID.
"""
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

TOKEN_URL = "https://signin.tradestation.com/oauth/token"
SIM_BASE = "https://sim-api.tradestation.com/v3"
LIVE_BASE = "https://api.tradestation.com/v3"


def load_properties(path: str) -> None:
    """KEY=VALUE lines into os.environ; [SECTION] lines and # comments are ignored; real env wins."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'").strip()
        if key and value != "" and not os.environ.get(key):  # an empty variable counts as unset
            os.environ[key] = value


class TradeStation:
    def __init__(self, live: bool = False):
        self.live = live
        self.base = LIVE_BASE if live else SIM_BASE
        self.account = os.getenv("TS_LIVE_ACCOUNT_ID" if live else "TS_SIM_ACCOUNT_ID", "")
        self.client_id = os.getenv("TS_CLIENT_ID", "")
        self.client_secret = os.getenv("TS_CLIENT_SECRET", "")
        self.refresh_token = os.getenv("TS_REFRESH_TOKEN", "")
        if not (self.client_id and self.refresh_token and self.account):
            raise SystemExit("Missing TS_CLIENT_ID / TS_REFRESH_TOKEN / account id (set secrets or auth.properties).")
        self._token: Optional[str] = None
        self._expires = 0.0

    # ---- auth: access tokens last 20 minutes, refresh a little early
    def token(self) -> str:
        if self._token and time.time() < self._expires - 60:
            return self._token
        data = {"grant_type": "refresh_token", "client_id": self.client_id, "refresh_token": self.refresh_token}
        if self.client_secret:
            data["client_secret"] = self.client_secret
        r = requests.post(TOKEN_URL, data=data, timeout=30)
        r.raise_for_status()
        body = r.json()
        self._token = body["access_token"]
        self._expires = time.time() + int(body.get("expires_in", 1200))
        self.refresh_token = body.get("refresh_token", self.refresh_token)  # rotating keys return a new one
        return self._token

    def _req(self, method: str, path: str, **kw):
        for attempt in range(3):
            r = requests.request(method, self.base + path, timeout=30,
                                 headers={"Authorization": f"Bearer {self.token()}", "Content-Type": "application/json"}, **kw)
            if r.status_code == 401 and attempt == 0:
                self._token = None
                continue
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            break
        if not r.ok:
            raise RuntimeError(f"{method} {path} -> HTTP {r.status_code}: {r.text[:400]}")
        return r.json() if r.text else {}

    # ---- market data and account
    def quotes(self, symbols: List[str]) -> Dict[str, Dict[str, object]]:
        joined = ",".join(s.replace(" ", "%20") for s in symbols)
        data = self._req("GET", f"/marketdata/quotes/{joined}")
        return {q.get("Symbol"): q for q in data.get("Quotes", [])}

    def balances(self) -> Dict[str, object]:
        data = self._req("GET", f"/brokerage/accounts/{self.account}/balances")
        return (data.get("Balances") or [{}])[0]

    def positions(self) -> List[Dict[str, object]]:
        return self._req("GET", f"/brokerage/accounts/{self.account}/positions").get("Positions", [])

    def order(self, order_id: str) -> Dict[str, object]:
        data = self._req("GET", f"/brokerage/accounts/{self.account}/orders/{order_id}")
        return (data.get("Orders") or [{}])[0]

    # ---- order execution
    def confirm(self, body: Dict[str, object]) -> Dict[str, object]:
        return self._req("POST", "/orderexecution/orderconfirm", json=body)

    def place(self, body: Dict[str, object]) -> str:
        data = self._req("POST", "/orderexecution/orders", json=body)
        orders = data.get("Orders") or []
        if not orders or "OrderID" not in orders[0]:
            raise RuntimeError(f"Order not accepted: {data}")
        return str(orders[0]["OrderID"])

    def place_group(self, group_type: str, orders: List[Dict[str, object]]) -> List[str]:
        data = self._req("POST", "/orderexecution/ordergroups", json={"Type": group_type, "Orders": orders})
        ids = [str(o["OrderID"]) for o in data.get("Orders", []) if "OrderID" in o]
        if not ids:
            raise RuntimeError(f"Group not accepted: {data}")
        return ids

    def cancel(self, order_id: str) -> None:
        self._req("DELETE", f"/orderexecution/orders/{order_id}")
