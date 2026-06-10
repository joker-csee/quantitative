"""Debug script: trace the phantom -40%/+50% returns around 2022-09-02."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date
import pandas as pd
from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.context import TradingContext, Position, Order, OrderStatus, OrderSide
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from engine.ledger import PortfolioLedger
from engine.loop import BacktestConfig, BacktestResult
from strategy.etf_rotation import ETFRotationStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def main():
    dl = DataDownloader()
    eq_codes = [
        "510300", "510500", "159915", "588000", "510050",
        "512880", "512480", "159995", "515790",
        "512010", "159928", "512690", "512660", "512800",
        "510880", "512100",
    ]
    data_map = {}
    for c in eq_codes:
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df
    print(f"Loaded {len(data_map)} ETFs")

    cal = TradeCalendar()
    broker = SimulatedBroker(seed=42)
    executor = OrderExecutor(DEFAULT_COST)

    strategy = ETFRotationStrategy(
        etf_codes=list(data_map.keys()), top_n=3,
        lookback_short=20, lookback_medium=60, lookback_long=120,
    )
    sizer = EqualWeightSizer(max_weight=0.35, max_positions=3)
    cfg = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=3, rebalance_freq="friday",
    )
    rc = RiskConfig(
        max_portfolio_drawdown=0.99, max_single_position_pct=0.40,
        fixed_stop_pct=0.15, trailing_stop_pct=0.20, time_stop_days=60,
    )
    risk_manager = RiskManager(rc, initial_equity=cfg.initial_capital)

    ledger = PortfolioLedger(cfg.initial_capital, cfg.cost_config)
    trading_days = cal.trading_days_between(cfg.start_date, cfg.end_date)
    data_index = broker._build_data_index(data_map) if hasattr(broker, '_build_data_index') else None

    # Use the engine's data index builder
    from engine.loop import BacktestEngine
    engine = BacktestEngine(calendar=cal, broker=broker, executor=executor)
    data_index = engine._build_data_index(data_map)

    positions = {}
    cash = cfg.initial_capital
    pending_settlements = []

    warmup_days = 60
    actual_start_idx = next(
        i for i in range(len(trading_days)) if i >= warmup_days
    )

    target_dates = {
        date(2022, 8, 26),
        date(2022, 9, 2),
        date(2022, 9, 5),
        date(2022, 9, 9),
    }

    for day_idx in range(actual_start_idx, len(trading_days)):
        day = trading_days[day_idx]
        should_log = day in target_dates

        # 0. Settle
        for stl in pending_settlements[:]:
            if stl.settle_date <= day:
                if stl.symbol in positions:
                    positions[stl.symbol].shares_available += stl.shares
                pending_settlements.remove(stl)

        # 1. Build context
        ctx = engine._build_context(
            day, trading_days, data_index, positions, cash,
            pending_settlements, data_map,
        )
        if ctx is None:
            continue

        if should_log:
            wd = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][day.weekday()]
            print(f"\n{'='*70}")
            print(f"  {day} ({wd})  —  {'REBALANCE DAY' if day.weekday()==4 else 'normal'}")
            print(f"{'='*70}")
            print(f"  PRE-TRADE:")
            for sym, pos in positions.items():
                close_p = ctx.prices.get(sym, 0)
                open_p = ctx.open_prices.get(sym, 0)
                print(f"    {sym}: shares={pos.shares} avail={pos.shares_available} "
                      f"close={close_p:.3f} open={open_p:.3f} "
                      f"mkt_val={pos.shares*close_p:,.0f}")
            pos_val = sum(
                p.shares * ctx.prices.get(s, 0) for s, p in positions.items()
            )
            print(f"    total_equity = cash({cash:,.0f}) + pos({pos_val:,.0f}) "
                  f"= {cash+pos_val:,.0f}")

        # 2. Risk check
        prev_equity = (
            ledger.daily_records[-1].total_equity
            if ledger.daily_records else cfg.initial_capital
        )
        daily_ret = (
            (ctx.total_equity - prev_equity) / prev_equity
            if prev_equity > 0 else 0.0
        )
        risk_result = risk_manager.check(ctx, daily_ret)
        for order in risk_result.force_sells:
            order = broker.submit_order(order, ctx)
            if order.status == OrderStatus.PENDING:
                order = broker.fill_order(order, ctx)
            if order.status == OrderStatus.FILLED:
                broker.apply_fill(order, ctx)
            positions = ctx.positions
            cash = ctx.cash

        # 3. Rebalance
        should_rb = engine._should_rebalance(day, cfg)
        did_trade = False

        if should_rb and not risk_manager.is_halted():
            if hasattr(strategy, "compute_full_signals"):
                signals = strategy.compute_full_signals(ctx, data_map)
            else:
                signals = strategy.generate_signals(ctx)

            if should_log:
                print(f"  SIGNALS (top 5):")
                for sym, sig in sorted(
                    signals.items(), key=lambda x: x[1], reverse=True
                )[:5]:
                    print(f"    {sym}: {sig:.4f}")

            if signals:
                tw = sizer.compute_weights(signals, ctx)
                fw = {}
                for sym, w in tw.items():
                    ok, _ = risk_manager.check_position_limit(sym, w, ctx)
                    if ok:
                        fw[sym] = w

                plan = executor.compute_orders(fw, ctx, max_positions=cfg.max_positions)

                if should_log:
                    print(f"  TARGET WEIGHTS: {dict((s, f'{w:.2%}') for s, w in fw.items())}")
                    print(f"  ORDERS: {len(plan.sells)} sells, {len(plan.buys)} buys")
                    for o in plan.sells:
                        print(f"    SELL {o.symbol} x{o.quantity} "
                              f"(limit {o.limit_price})")
                    for o in plan.buys:
                        print(f"    BUY  {o.symbol} x{o.quantity} "
                              f"(limit {o.limit_price})")

                # Execute sells
                for order in plan.sells:
                    order = broker.submit_order(order, ctx)
                    if should_log:
                        print(f"    -> SELL {order.symbol}: {order.status.value}"
                              f"{' ' + (order.reject_reason or '') if order.status == OrderStatus.REJECTED else ''}")
                    if order.status == OrderStatus.PENDING:
                        order = broker.fill_order(order, ctx)
                    if order.status == OrderStatus.FILLED:
                        broker.apply_fill(order, ctx)
                        if should_log:
                            print(f"       FILLED @ {order.fill_price:.3f}, "
                                  f"cash={ctx.cash:,.0f}")
                    positions = ctx.positions
                    cash = ctx.cash

                # Execute buys
                for order in plan.buys:
                    order = broker.submit_order(order, ctx)
                    if should_log:
                        print(f"    -> BUY  {order.symbol}: {order.status.value}"
                              f"{' ' + (order.reject_reason or '') if order.status == OrderStatus.REJECTED else ''}")
                    if order.status == OrderStatus.PENDING:
                        order = broker.fill_order(order, ctx)
                    if order.status == OrderStatus.FILLED:
                        broker.apply_fill(order, ctx)
                        if should_log:
                            print(f"       FILLED @ {order.fill_price:.3f}, "
                                  f"cost={order.quantity*order.fill_price:,.0f}, "
                                  f"cash={ctx.cash:,.0f}")
                    positions = ctx.positions
                    cash = ctx.cash

                did_trade = len(plan.sells) + len(plan.buys) > 0

        # 4. Record
        valuation_prices = ctx.prices
        ledger.record_daily(day, cash, positions, valuation_prices)
        pending_settlements = ctx.pending_settlements

        if should_log:
            rec = ledger.daily_records[-1]
            prev_rec = (
                ledger.daily_records[-2]
                if len(ledger.daily_records) >= 2 else None
            )
            print(f"\n  POST-RECORD:")
            print(f"    date={rec.date}  cash={rec.cash:,.0f}  "
                  f"pos_val={rec.position_value:,.0f}  "
                  f"equity={rec.total_equity:,.0f}  "
                  f"positions={rec.num_positions}")
            print(f"    daily_return = {rec.daily_return:.4%}  "
                  f"drawdown = {rec.drawdown:.4%}")
            if prev_rec:
                eq_diff = rec.total_equity - prev_rec.total_equity
                print(f"    equity Δ = {eq_diff:,.0f} "
                      f"(from {prev_rec.total_equity:,.0f})")
            if abs(rec.daily_return) > 0.20:
                print(f"\n  *** EXTREME RETURN {rec.daily_return:.2%} ***")
                print(f"  *** INSPECTING DATA...")
                for sym in data_map:
                    prev_idx = day_idx - 1
                    if prev_idx >= 0:
                        prev_day = trading_days[prev_idx]
                        p_str = prev_day.isoformat()
                        d_str = day.isoformat()
                        if sym in data_index and p_str in data_index[sym] and d_str in data_index[sym]:
                            pc = data_index[sym][p_str].get("close", 0)
                            cc = data_index[sym][d_str].get("close", 0)
                            if pc > 0 and abs(cc/pc - 1) > 0.03:
                                print(f"    {sym}: {pc:.3f} -> {cc:.3f} "
                                      f"({cc/pc-1:.2%}) *** LARGE MOVE")

    # Done
    metrics = engine._compute_metrics(ledger, cfg)
    print(f"\n\nFinal: Return={metrics['total_return']:.2%} "
          f"DD={metrics['max_drawdown']:.2%} "
          f"Sharpe={metrics['sharpe_ratio']:.2f}")


if __name__ == "__main__":
    main()
