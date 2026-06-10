"""Virtual Account with real-time price execution.

Features:
  - Real-time ETF prices via Sina Finance API (hq.sinajs.cn)
  - A-share T+1 settlement enforced
  - Weekly auto-execution of KNN Ensemble Alpha strategy
  - Persistent state (survives restarts)
  - Trade log and P&L tracking
  - Commission and stamp duty included
"""

import json
import time
from datetime import date, datetime, timedelta
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import requests
import numpy as np

from config.costs import CostConfig, DEFAULT_COST

# ===========================================================
# DATA MODELS
# ===========================================================

@dataclass
class Position:
    symbol: str
    name: str
    shares: int
    avg_cost: float
    entry_date: str
    # T+1 tracking
    shares_available: int = 0

    def market_value(self, current_price: float) -> float:
        return self.shares * current_price

    def unrealized_pnl(self, current_price: float) -> float:
        return self.shares * (current_price - self.avg_cost)

    def unrealized_pnl_pct(self, current_price: float) -> float:
        if self.avg_cost <= 0:
            return 0.0
        return (current_price - self.avg_cost) / self.avg_cost


@dataclass
class Trade:
    symbol: str
    name: str
    side: str  # BUY / SELL
    quantity: int
    price: float
    timestamp: str
    cost: float = 0.0  # commission + stamp duty
    reason: str = ""

    @property
    def trade_value(self) -> float:
        return self.quantity * self.price


@dataclass
class AccountState:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)
    initial_capital: float = 100_000.0
    last_rebalance_date: Optional[str] = None
    last_price_update: Optional[str] = None

    @property
    def total_equity(self) -> float:
        return self.cash + sum(
            p.market_value(self._latest_prices.get(sym, p.avg_cost))
            for sym, p in self.positions.items()
        )

    @property
    def total_return(self) -> float:
        return (self.total_equity - self.initial_capital) / self.initial_capital

    _latest_prices: dict[str, float] = field(default_factory=dict)


# ===========================================================
# PRICE FEED
# ===========================================================

class SinaPriceFeed:
    """Real-time ETF prices from Sina Finance."""

    BASE_URL = "http://hq.sinajs.cn/list="
    HEADERS = {"Referer": "https://finance.sina.com.cn"}

    @staticmethod
    def _to_sina_code(code: str) -> str:
        if code.startswith(("5", "6")):
            return f"sh{code}"
        return f"sz{code}"

    def get_prices(self, codes: list[str]) -> dict[str, dict]:
        """Fetch real-time prices for multiple ETFs.

        Returns: {code: {price, open, prev_close, high, low, name, time}}
        """
        sina_codes = [self._to_sina_code(c) for c in codes]
        code_map = {s: c for s, c in zip(sina_codes, codes)}

        url = self.BASE_URL + ",".join(sina_codes)
        try:
            resp = requests.get(url, headers=self.HEADERS, timeout=10)
            resp.encoding = "gbk"
        except Exception as e:
            print(f"[PriceFeed] Failed to fetch prices: {e}")
            return {}

        results = {}
        for line in resp.text.strip().split("\n"):
            if not line.strip() or "=" not in line:
                continue
            try:
                sina_code = line.split("=")[0].split("_")[-1]
                data = line.split('"')[1].split(",")
                if len(data) < 4:
                    continue
                code = code_map.get(sina_code)
                if code:
                    results[code] = {
                        "price": float(data[3]),
                        "open": float(data[1]),
                        "prev_close": float(data[2]),
                        "high": float(data[4]) if len(data) > 4 else float(data[3]),
                        "low": float(data[5]) if len(data) > 5 else float(data[3]),
                        "name": data[0] if data[0] else code,
                        "time": f"{data[30]} {data[31]}" if len(data) > 31 else "",
                    }
            except (ValueError, IndexError):
                continue
        return results

    def get_price(self, code: str) -> Optional[float]:
        """Get single ETF price."""
        results = self.get_prices([code])
        if code in results:
            return results[code]["price"]
        return None


# ===========================================================
# VIRTUAL ACCOUNT
# ===========================================================

class VirtualAccount:
    """Paper trading account with real-time price execution."""

    STATE_FILE = Path(__file__).resolve().parent / "account_state.json"

    def __init__(self, initial_capital: float = 100_000.0,
                 cost_config: Optional[CostConfig] = None):
        self.cost = cost_config or DEFAULT_COST
        self.price_feed = SinaPriceFeed()

        # Load or create state
        if self.STATE_FILE.exists():
            self._load_state()
            # Ensure capital matches
            if self.state.initial_capital == 0:
                self.state.initial_capital = initial_capital
        else:
            self.state = AccountState(
                cash=initial_capital,
                initial_capital=initial_capital,
            )
            self._save_state()

    # ---- Price Operations ----

    def update_prices(self, codes: list[str] = None) -> dict[str, float]:
        """Fetch latest prices and update account valuation."""
        if codes is None:
            codes = list(self.state.positions.keys()) + [
                "510300", "588000", "512480", "159995", "510050",
                "512880", "512100", "159915", "515790", "512010",
                "159928", "512690", "512660", "512800", "510880",
                "511010", "511260", "511880", "510500", "513100",
            ]

        prices = self.price_feed.get_prices(codes)
        self.state._latest_prices = {
            code: info["price"] for code, info in prices.items()
        }
        self.state.last_price_update = datetime.now().isoformat()
        self._save_state()
        return self.state._latest_prices

    def get_price(self, code: str) -> float:
        """Get latest price, fetch if not cached."""
        if code in self.state._latest_prices:
            return self.state._latest_prices[code]
        prices = self.price_feed.get_prices([code])
        if code in prices:
            self.state._latest_prices[code] = prices[code]["price"]
            return prices[code]["price"]
        return 0.0

    # ---- Trading Operations ----

    def buy(self, symbol: str, name: str, quantity: int,
            price: Optional[float] = None, reason: str = "") -> Optional[Trade]:
        """Execute a buy order (simulated at market price)."""
        if price is None:
            price = self.get_price(symbol)
        if price <= 0:
            print(f"[BUY] {symbol}: No valid price, order rejected")
            return None

        # Check lot size
        if quantity % self.cost.lot_size != 0:
            print(f"[BUY] {symbol}: Quantity {quantity} not multiple of {self.cost.lot_size}")
            return None

        # Check cash
        trade_value = quantity * price
        cost = self.cost.buy_cost(trade_value)
        total = trade_value + cost
        if total > self.state.cash:
            print(f"[BUY] {symbol}: Insufficient cash ({self.state.cash:.2f} < {total:.2f})")
            return None

        # Execute
        self.state.cash -= total

        if symbol in self.state.positions:
            pos = self.state.positions[symbol]
            old_cost = pos.avg_cost * pos.shares
            pos.shares += quantity
            pos.avg_cost = (old_cost + trade_value + cost) / pos.shares
            # T+1: shares_available does NOT increase
        else:
            self.state.positions[symbol] = Position(
                symbol=symbol, name=name, shares=quantity,
                avg_cost=(trade_value + cost) / quantity,
                entry_date=date.today().isoformat(),
                shares_available=0,  # T+1 locked
            )

        trade = Trade(
            symbol=symbol, name=name, side="BUY",
            quantity=quantity, price=price,
            timestamp=datetime.now().isoformat(),
            cost=cost, reason=reason,
        )
        self.state.trades.append(trade)
        self.state._latest_prices[symbol] = price
        self._save_state()

        print(f"[BUY] {symbol} {name}: {quantity} shares @ {price:.3f} "
              f"(cost: {cost:.2f}, cash: {self.state.cash:,.0f})")
        return trade

    def sell(self, symbol: str, quantity: int,
             price: Optional[float] = None, reason: str = "") -> Optional[Trade]:
        """Execute a sell order (simulated at market price)."""
        if symbol not in self.state.positions:
            print(f"[SELL] {symbol}: No position")
            return None
        if price is None:
            price = self.get_price(symbol)
        if price <= 0:
            print(f"[SELL] {symbol}: No valid price")
            return None

        pos = self.state.positions[symbol]

        # Check lot size
        if quantity % self.cost.lot_size != 0:
            quantity = (quantity // self.cost.lot_size) * self.cost.lot_size

        # T+1 check: can only sell available shares
        if quantity > pos.shares_available:
            print(f"[SELL] {symbol}: T+1 constraint — only {pos.shares_available} "
                  f"available (requested {quantity})")
            quantity = pos.shares_available
            if quantity <= 0:
                return None

        # Execute
        trade_value = quantity * price
        cost = self.cost.sell_cost(trade_value)
        self.state.cash += (trade_value - cost)

        pos.shares -= quantity
        pos.shares_available -= quantity

        trade = Trade(
            symbol=symbol, name=pos.name, side="SELL",
            quantity=quantity, price=price,
            timestamp=datetime.now().isoformat(),
            cost=cost, reason=reason,
        )
        self.state.trades.append(trade)

        if pos.shares <= 0:
            del self.state.positions[symbol]

        self._save_state()
        print(f"[SELL] {symbol} {trade.name}: {quantity} shares @ {price:.3f} "
              f"(cost: {cost:.2f}, cash: {self.state.cash:,.0f})")
        return trade

    # ---- T+1 Settlement ----

    def process_settlement(self):
        """Make yesterday's BUY orders available for selling today."""
        for sym, pos in self.state.positions.items():
            if pos.shares_available < pos.shares:
                # All shares that were locked become available
                pos.shares_available = pos.shares
        self._save_state()
        print(f"[SETTLE] All positions now fully available for trading")

    # ---- Rebalance ----

    def rebalance(self, target_weights: dict[str, float], reason: str = ""):
        """Execute a full portfolio rebalance to target weights.

        Args:
            target_weights: {symbol: weight} — weights sum to <= 1.0
        """
        print(f"\n{'='*60}")
        print(f"  REBALANCE: {reason}")
        print(f"  Target: {dict((s, f'{w:.1%}') for s, w in target_weights.items())}")
        print(f"{'='*60}")

        self.update_prices()
        equity = self.state.total_equity

        # Sell positions not in target
        for sym in list(self.state.positions.keys()):
            if sym not in target_weights:
                pos = self.state.positions[sym]
                self.sell(sym, pos.shares_available, reason=reason)

        # Buy/sell to reach target weights
        for sym, target_w in target_weights.items():
            price = self.get_price(sym)
            if price <= 0:
                print(f"  Skip {sym}: no price")
                continue

            current_shares = self.state.positions[sym].shares if sym in self.state.positions else 0
            current_value = current_shares * price
            target_value = target_w * equity

            diff = target_value - current_value
            diff_shares = int(abs(diff) / price / self.cost.lot_size) * self.cost.lot_size

            if diff_shares >= self.cost.lot_size:
                if diff > 0:
                    self.buy(sym, "", diff_shares, price, reason=reason)
                else:
                    available = self.state.positions[sym].shares_available if sym in self.state.positions else 0
                    sell_qty = min(diff_shares, available)
                    if sell_qty >= self.cost.lot_size:
                        self.sell(sym, sell_qty, price, reason=reason)

        self.state.last_rebalance_date = date.today().isoformat()
        self._save_state()

    # ---- Reporting ----

    def summary(self) -> str:
        """Generate account summary."""
        self.update_prices()
        eq = self.state.total_equity
        ret = self.state.total_return
        pos_count = len(self.state.positions)
        trade_count = len(self.state.trades)

        lines = [
            f"{'='*55}",
            f"  VIRTUAL ACCOUNT SUMMARY",
            f"{'='*55}",
            f"  Cash:        {self.state.cash:>12,.2f}",
            f"  Positions:   {pos_count:>12d}",
            f"  Total Equity:{eq:>12,.2f}",
            f"  Return:      {ret:>+11.2%}",
            f"  Trades:      {trade_count:>12d}",
            f"  Started:     {self.state.initial_capital:>12,.0f}",
            f"{'-'*55}",
        ]

        if self.state.positions:
            lines.append(f"  Positions:")
            for sym, pos in self.state.positions.items():
                price = self.get_price(sym)
                mkt_val = pos.market_value(price)
                pnl = pos.unrealized_pnl(price)
                pnl_pct = pos.unrealized_pnl_pct(price)
                lines.append(
                    f"    {sym} {pos.name:<12s}: {pos.shares:>6d} shares "
                    f"@ {price:.3f} = {mkt_val:>10,.1f} "
                    f"({pnl_pct:>+.2%})"
                )

        lines.append(f"{'='*55}")
        return "\n".join(lines)

    # ---- Persistence ----

    def _save_state(self):
        """Save account state to JSON."""
        data = {
            "cash": self.state.cash,
            "initial_capital": self.state.initial_capital,
            "last_rebalance_date": self.state.last_rebalance_date,
            "last_price_update": self.state.last_price_update,
            "positions": {
                sym: asdict(p) for sym, p in self.state.positions.items()
            },
            "trades": [asdict(t) for t in self.state.trades[-500:]],  # Keep last 500
            "_latest_prices": self.state._latest_prices,
        }
        self.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(self.STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)

    def _load_state(self):
        """Load account state from JSON."""
        with open(self.STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.state = AccountState(
            cash=data["cash"],
            initial_capital=data.get("initial_capital", 100_000),
            last_rebalance_date=data.get("last_rebalance_date"),
            last_price_update=data.get("last_price_update"),
        )
        self.state._latest_prices = data.get("_latest_prices", {})

        for sym, p in data.get("positions", {}).items():
            self.state.positions[sym] = Position(**p)

        for t in data.get("trades", []):
            self.state.trades.append(Trade(**t))

    def reset(self):
        """Reset account to initial state."""
        self.state = AccountState(
            cash=self.state.initial_capital,
            initial_capital=self.state.initial_capital,
        )
        self._save_state()
        print(f"Account reset. Capital: {self.state.initial_capital:,.0f}")


# ===========================================================
# TEST / DEMO
# ===========================================================
if __name__ == "__main__":
    acc = VirtualAccount(initial_capital=100_000)

    # Show current prices
    print("Fetching real-time prices...")
    prices = acc.update_prices()
    for code, price in sorted(prices.items())[:10]:
        print(f"  {code}: {price:.3f}")

    print(acc.summary())
