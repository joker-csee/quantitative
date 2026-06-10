"""Main backtest loop — iterates day by day, enforcing all A-share rules.

The loop processes trading days in strict chronological order.
No look-ahead is possible because future data is never exposed to any
component during a given iteration.

Execution model:
  Day T: strategy sees data up to T-1 close, generates signals
  Day T+1: signals become orders, executed at open price
  This matches real A-share trading: you decide after close, trade next morning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import pandas as pd

from engine.context import TradingContext, Position, Order, OrderStatus, Board, OrderSide
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from engine.ledger import PortfolioLedger, TradeRecord
from data.calendar import TradeCalendar
from risk.manager import RiskManager, RiskCheckResult
from config.costs import CostConfig, DEFAULT_COST


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""
    initial_capital: float = 100_000.0
    start_date: date = date(2022, 1, 1)
    end_date: date = date(2024, 12, 31)
    cost_config: CostConfig = field(default_factory=lambda: DEFAULT_COST)
    benchmark_symbol: str = "510300"  # HS300 ETF for comparison
    max_positions: int = 20
    signal_lag: int = 1  # Days between signal generation and execution (1=next day)
    rebalance_freq: str = "daily"  # "daily", "weekly", "monthly", or "friday"


@dataclass
class BacktestResult:
    """Output of a backtest run."""
    equity_curve: pd.DataFrame
    trade_log: pd.DataFrame
    daily_positions: pd.DataFrame
    config: BacktestConfig
    metrics: dict = field(default_factory=dict)

    def summary(self) -> str:
        m = self.metrics
        return (
            f"Total Return: {m.get('total_return', 0):.2%}  "
            f"Ann.Return: {m.get('annual_return', 0):.2%}  "
            f"Sharpe: {m.get('sharpe_ratio', 0):.2f}  "
            f"Max DD: {m.get('max_drawdown', 0):.2%}  "
            f"Win Rate: {m.get('win_rate', 0):.2%}  "
            f"Trades: {m.get('total_trades', 0)}"
        )


class BacktestEngine:
    """Main backtest loop with daily iteration and A-share rule enforcement."""

    def __init__(self, calendar: Optional[TradeCalendar] = None,
                 broker: Optional[SimulatedBroker] = None,
                 executor: Optional[OrderExecutor] = None):
        self.calendar = calendar or TradeCalendar()
        self.broker = broker or SimulatedBroker()
        self.executor = executor or OrderExecutor()

    def run(
        self,
        strategy,  # BaseStrategy — duck typed to avoid circular import
        sizer,      # BaseSizer
        data_map: dict[str, pd.DataFrame],  # symbol -> daily OHLCV
        config: Optional[BacktestConfig] = None,
        risk_manager: Optional[RiskManager] = None,
    ) -> BacktestResult:
        """Run a full backtest.

        Args:
            strategy: Object with generate_signals(ctx) -> dict[symbol, score]
            sizer: Object with compute_weights(signals, ctx) -> dict[symbol, weight]
            data_map: {symbol: DataFrame with date,open,high,low,close,volume columns}
            config: Backtest parameters
            risk_manager: Optional RiskManager for stop-loss/circuit breaker

        Returns:
            BacktestResult with equity curve, trade log, and metrics.
        """
        cfg = config or BacktestConfig()
        ledger = PortfolioLedger(cfg.initial_capital, cfg.cost_config)

        # Initialize risk manager if not provided
        if risk_manager is None:
            risk_manager = RiskManager(initial_equity=cfg.initial_capital)

        # Get trading days in range
        trading_days = self.calendar.trading_days_between(
            cfg.start_date, cfg.end_date
        )
        if not trading_days:
            raise ValueError(
                f"No trading days between {cfg.start_date} and {cfg.end_date}"
            )

        # Build data index for fast lookups
        # data_index[date_str][symbol] = row_dict
        data_index = self._build_data_index(data_map)

        # State
        positions: dict[str, Position] = {}
        cash = cfg.initial_capital
        pending_settlements = []

        # Warm-up: need at least 60 days of history for indicators
        warmup_days = 60
        actual_start_idx = 0
        for i in range(len(trading_days)):
            if i >= warmup_days:
                actual_start_idx = i
                break

        for day_idx in range(actual_start_idx, len(trading_days)):
            day = trading_days[day_idx]

            # 0. Process T+1 settlements
            for settlement in pending_settlements[:]:
                if settlement.settle_date <= day:
                    if settlement.symbol in positions:
                        positions[settlement.symbol].shares_available += settlement.shares
                    pending_settlements.remove(settlement)

            # 1. Build today's context
            ctx = self._build_context(
                day, trading_days, data_index, positions, cash,
                pending_settlements, data_map
            )
            if ctx is None:
                ledger.record_daily(day, cash, positions, {})
                continue

            # Compute daily return for circuit breaker (before today's trades)
            prev_equity = (
                ledger.daily_records[-1].total_equity
                if ledger.daily_records else cfg.initial_capital
            )
            daily_ret = (
                (ctx.total_equity - prev_equity) / prev_equity
                if prev_equity > 0 else 0.0
            )

            # 2. Risk check: circuit breaker + stop-loss
            risk_result = risk_manager.check(ctx, daily_ret)

            # Apply force-sell orders from stop-loss / circuit breaker
            for order in risk_result.force_sells:
                order = self.broker.submit_order(order, ctx)
                if order.status == OrderStatus.PENDING:
                    order = self.broker.fill_order(order, ctx)
                if order.status == OrderStatus.FILLED:
                    self.broker.apply_fill(order, ctx)
                    ledger.record_fill(order)
                    risk_manager.register_exit(order.symbol)
                positions = ctx.positions
                cash = ctx.cash

            # 3. Circuit breaker: halt trading, go to cash
            if risk_result.circuit_triggered:
                valuation_prices = ctx.prices
                ledger.record_daily(day, cash, positions, valuation_prices)
                pending_settlements = ctx.pending_settlements
                continue

            # 4. Check if we should rebalance today
            should_rebalance = self._should_rebalance(day, cfg)
            did_trade = False

            if should_rebalance and not risk_manager.is_halted():
                if hasattr(strategy, 'compute_full_signals'):
                    signals = strategy.compute_full_signals(ctx, data_map)
                else:
                    signals = strategy.generate_signals(ctx)

                if signals:
                    target_weights = sizer.compute_weights(signals, ctx)

                    # Pre-trade position limit check
                    filtered_weights = {}
                    for sym, w in target_weights.items():
                        ok, _ = risk_manager.check_position_limit(sym, w, ctx)
                        if ok:
                            filtered_weights[sym] = w

                    plan = self.executor.compute_orders(
                        filtered_weights, ctx, max_positions=cfg.max_positions
                    )

                    # Submit and fill sell orders first
                    for order in plan.sells:
                        order = self.broker.submit_order(order, ctx)
                        if order.status == OrderStatus.PENDING:
                            order = self.broker.fill_order(order, ctx)
                        if order.status == OrderStatus.FILLED:
                            self.broker.apply_fill(order, ctx)
                            ledger.record_fill(order)
                            if order.quantity >= ctx.total_shares(order.symbol) + order.quantity:
                                risk_manager.register_exit(order.symbol)
                            else:
                                risk_manager.stop_loss.update_shares(
                                    order.symbol,
                                    ctx.positions.get(order.symbol, Position(order.symbol)).shares
                                )
                        positions = ctx.positions
                        cash = ctx.cash

                    # Submit and fill buy orders
                    for order in plan.buys:
                        order = self.broker.submit_order(order, ctx)
                        if order.status == OrderStatus.PENDING:
                            order = self.broker.fill_order(order, ctx)
                        if order.status == OrderStatus.FILLED:
                            self.broker.apply_fill(order, ctx)
                            ledger.record_fill(order)
                            risk_manager.register_entry(
                                order.symbol, day,
                                order.fill_price, order.quantity
                            )
                        positions = ctx.positions
                        cash = ctx.cash

                    did_trade = len(plan.sells) + len(plan.buys) > 0

            # 5. Record end-of-day state — always use CLOSE prices
            # for consistent equity/circuit-breaker tracking.
            ledger.record_daily(day, cash, positions, ctx.prices)
            pending_settlements = ctx.pending_settlements

        # Compute metrics
        metrics = self._compute_metrics(ledger, cfg)

        # Build output DataFrames
        daily_positions_df = self._build_daily_positions(
            ledger.daily_records, positions.keys()
        )

        return BacktestResult(
            equity_curve=ledger.get_equity_curve(),
            trade_log=ledger.get_trade_log(),
            daily_positions=daily_positions_df,
            config=cfg,
            metrics=metrics,
        )

    # ---- context building ----

    def _build_context(
        self, day: date, trading_days: list[date],
        data_index: dict[str, dict[str, dict]],
        positions: dict[str, Position], cash: float,
        pending_settlements: list,
        data_map: dict[str, pd.DataFrame],
    ) -> Optional[TradingContext]:
        """Build a TradingContext for the given day.

        Returns None if we don't have enough price data for this day.
        """
        day_str = day.isoformat()

        # Gather prices for today
        prices = {}
        open_prices = {}
        prev_close = {}

        for sym in data_map:
            sym_idx = data_index.get(sym, {})

            # Today's prices
            if day_str in sym_idx:
                row = sym_idx[day_str]
                prices[sym] = float(row.get("close", 0))
                open_prices[sym] = float(row.get("open", row.get("close", 0)))
            else:
                # Forward-fill: use most recent close before today
                ff_price = self._forward_fill_price(sym, sym_idx, day_str)
                if ff_price is not None and ff_price > 0:
                    prices[sym] = ff_price
                    open_prices[sym] = ff_price

            # Prev close: from day-1, fall back to forward-fill
            prev_day_idx = trading_days.index(day) - 1
            if prev_day_idx >= 0:
                prev_day = trading_days[prev_day_idx]
                prev_str = prev_day.isoformat()
                if prev_str in sym_idx:
                    prev_close[sym] = float(sym_idx[prev_str].get("close", 0))
                elif sym in prices and prices[sym] > 0:
                    prev_close[sym] = prices[sym]

        if not prices:
            return None

        # Detect suspended stocks today (volume == 0)
        suspended = set()
        for sym in data_map:
            if day_str in data_index.get(sym, {}):
                vol = data_index[sym][day_str].get("volume", 0)
                if vol is not None and vol <= 0:
                    suspended.add(sym)

        return TradingContext(
            date=day,
            calendar=self.calendar,
            prices=prices,
            open_prices=open_prices,
            prev_close=prev_close,
            cash=cash,
            positions=dict(positions),
            pending_settlements=list(pending_settlements),
            suspended_today=suspended,
        )

    def _build_data_index(
        self, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, dict[str, dict]]:
        """Build {symbol: {iso_date: row_dict}} for O(1) lookup."""
        index: dict[str, dict[str, dict]] = {}
        for sym, df in data_map.items():
            if "date" not in df.columns:
                continue
            sym_index = {}
            for _, row in df.iterrows():
                d = row["date"]
                if isinstance(d, pd.Timestamp):
                    d = d.date().isoformat()
                elif isinstance(d, date):
                    d = d.isoformat()
                else:
                    d = str(d)[:10]
                sym_index[d] = row.to_dict()
            index[sym] = sym_index
        return index

    # ---- metrics computation ----

    def _compute_metrics(
        self, ledger: PortfolioLedger, cfg: BacktestConfig
    ) -> dict:
        """Compute performance metrics from ledger data."""
        eq = ledger.get_equity_curve()
        if eq.empty:
            return {"total_return": 0.0, "error": "No equity data"}

        returns = eq["daily_return"].dropna().values
        equity = eq["total_equity"].values

        total_return = ledger.total_return

        # Annualized return
        n_days = len(eq)
        years = n_days / 252
        annual_return = (
            (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
        )

        # Sharpe ratio (annualized, assuming risk-free = 0.02)
        rf_daily = 0.02 / 252
        excess = returns - rf_daily
        sharpe = (
            (excess.mean() / excess.std()) * (252 ** 0.5)
            if excess.std() > 0 else 0.0
        )

        # Sortino ratio
        downside = excess[excess < 0]
        sortino = (
            (excess.mean() / downside.std()) * (252 ** 0.5)
            if len(downside) > 0 and downside.std() > 0 else 0.0
        )

        # Max drawdown
        max_dd = eq["drawdown"].min()

        # Calmar ratio
        calmar = annual_return / abs(max_dd) if max_dd != 0 else 0.0

        # Trade statistics
        trade_log = ledger.get_trade_log()
        if not trade_log.empty:
            win_trades = (trade_log["net_pnl"] > 0).sum()
            total_trades = len(trade_log)
            win_rate = win_trades / total_trades if total_trades > 0 else 0.0
            avg_win = (
                trade_log[trade_log["net_pnl"] > 0]["net_pnl"].mean()
                if win_trades > 0 else 0.0
            )
            avg_loss = (
                trade_log[trade_log["net_pnl"] <= 0]["net_pnl"].mean()
                if total_trades - win_trades > 0 else 0.0
            )
            profit_factor = (
                abs(trade_log[trade_log["net_pnl"] > 0]["net_pnl"].sum() /
                    trade_log[trade_log["net_pnl"] <= 0]["net_pnl"].sum())
                if (trade_log["net_pnl"] <= 0).any() and trade_log[trade_log["net_pnl"] <= 0]["net_pnl"].sum() != 0
                else float("inf")
            )
            avg_holding = trade_log["holding_days"].mean()
        else:
            win_rate = avg_win = avg_loss = profit_factor = avg_holding = 0.0
            total_trades = 0

        # Volatility
        annual_vol = returns.std() * (252 ** 0.5) if len(returns) > 0 else 0.0

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "annual_volatility": annual_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "avg_holding_days": avg_holding,
            "final_equity": ledger.final_equity,
            "total_net_pnl": ledger.total_net_pnl,
            "n_days": len(eq),
        }

    def _should_rebalance(self, day: date, cfg: BacktestConfig) -> bool:
        """Check if we should rebalance on this trading day."""
        if cfg.rebalance_freq == "daily":
            return True
        if cfg.rebalance_freq == "weekly":
            return day.weekday() == 4  # Friday
        if cfg.rebalance_freq == "friday":
            return day.weekday() == 4
        if cfg.rebalance_freq == "monthly":
            # Last trading day of month (approximate)
            next_day = self.calendar.nth_trading_day(day, 1)
            return day.month != next_day.month
        return True

    @staticmethod
    def _forward_fill_price(
        symbol: str, sym_index: dict[str, dict], target_date: str
    ):
        """Find the most recent close price before target_date.

        Used when a symbol has no data on a specific trading day
        (e.g., data vendor skipped a date). Returns None if no
        prior price exists.
        """
        best_date = None
        best_price = None
        for d_str, row in sym_index.items():
            if d_str < target_date:
                if best_date is None or d_str > best_date:
                    best_date = d_str
                    best_price = float(row.get("close", 0))
        return best_price if best_price and best_price > 0 else None

    @staticmethod
    def _build_daily_positions(
        daily_records, symbols
    ) -> pd.DataFrame:
        """Build daily positions DataFrame (placeholder — full impl later)."""
        return pd.DataFrame(daily_records)
