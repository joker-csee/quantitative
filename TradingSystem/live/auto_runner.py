"""Auto-execution runner for KNN Ensemble Alpha strategy.

Usage:
  python live/auto_runner.py          # Run once (check + execute if Friday)
  python live/auto_runner.py --force  # Force execution regardless of day
  python live/auto_runner.py --status # Show account status only
  python live/auto_runner.py --reset  # Reset account to initial capital
"""

import sys
import time
from datetime import date, datetime
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.virtual_account import VirtualAccount
from strategy.knn_alpha import KNNEnsembleAlpha

# ---- Strategy Config ----
EQUITY_ETFS = [
    "510300", "510500", "159915", "588000", "510050",
    "512880", "512480", "159995", "515790",
    "512010", "159928", "512690", "512660", "512800",
    "510880", "512100",
]
BOND_ETFS = ["511010", "511260", "511880"]

ETF_NAMES = {
    "510300": "沪深300ETF", "510500": "中证500ETF", "159915": "创业板ETF",
    "588000": "科创50ETF", "510050": "上证50ETF", "512880": "证券ETF",
    "512480": "半导体ETF", "159995": "芯片ETF", "515790": "光伏ETF",
    "512010": "医药ETF", "159928": "消费ETF", "512690": "酒ETF",
    "512660": "军工ETF", "512800": "银行ETF", "510880": "红利ETF",
    "512100": "中证1000ETF", "511010": "国债ETF", "511260": "10年国债ETF",
    "511880": "银华日利ETF", "513100": "纳指ETF", "510500": "中证500ETF",
}


def run_strategy(account: VirtualAccount, force: bool = False):
    """Execute the KNN Ensemble Alpha strategy on the virtual account."""

    today = date.today()
    is_friday = today.weekday() == 4

    if not is_friday and not force:
        print(f"\n{today} is not Friday (rebalance day). Use --force to execute anyway.")
        return

    print(f"\n{'='*60}")
    print(f"  AUTO EXECUTION: KNN Ensemble Alpha")
    print(f"  Date: {today} {'(Friday — rebalance day)' if is_friday else '(forced)'}")
    print(f"{'='*60}")

    # 1. Fetch real-time prices
    print("\n[1/4] Fetching real-time prices...")
    prices = account.update_prices()
    print(f"  Got prices for {len(prices)} ETFs")

    # 2. Process T+1 settlement
    account.process_settlement()

    # 3. Load historical data and run strategy
    print("\n[2/4] Loading historical data + running KNN strategy...")
    from data.downloader import DataDownloader

    dl = DataDownloader()
    data_map = {}
    for c in EQUITY_ETFS + BOND_ETFS:
        df = dl.download_etf_daily(c, start="20240101", end=today.isoformat().replace("-", ""))
        if len(df) > 50:
            data_map[c] = df

    strategy = KNNEnsembleAlpha(
        equity_etfs=EQUITY_ETFS, bond_etfs=BOND_ETFS,
        market_index="510300", ma_period=40,
        k_neighbors=15,
        require_momentum_agree=False,
        w_regime=0.35, w_vol=0.30, w_momentum=0.35,
        top_n=3, oversold_threshold=-0.03,
    )

    # 4. Classify regime
    regime = strategy._classify_regime(today, data_map)
    dev = strategy._market_deviation(today, data_map)
    print(f"  Regime: {regime} (deviation: {dev:+.2%})")

    # 5. Generate signals
    if regime == "uptrend":
        target_weights = strategy._ensemble_signals(today, data_map)
    elif regime == "oversold":
        target_weights = strategy._oversold_signals(today, data_map)
    else:
        target_weights = strategy._defensive_signals(today, data_map)

    print(f"\n[3/4] Strategy signals:")
    if target_weights:
        for sym in target_weights:
            name = ETF_NAMES.get(sym, sym)
            price = account.get_price(sym)
            print(f"  {sym} {name:<12s}: price={price:.3f} → target weight included")
        # Convert to equal weights for execution
        n = len(target_weights)
        weights = {s: 0.95 / n for s in target_weights}  # 95% total, 5% cash buffer
    else:
        print(f"  No signals — targeting 100% cash")
        weights = {}

    # 6. Execute rebalance
    print(f"\n[4/4] Executing rebalance...")
    account.rebalance(weights, reason=f"KNN Alpha {regime} regime")

    # 7. Print summary
    print(f"\n{account.summary()}")


def show_status(account: VirtualAccount):
    """Display current account status."""
    print(account.summary())


def main():
    account = VirtualAccount()

    args = sys.argv[1:] if len(sys.argv) > 1 else []

    if "--reset" in args:
        account.reset()
        return

    if "--status" in args:
        show_status(account)
        return

    force = "--force" in args
    run_strategy(account, force=force)


if __name__ == "__main__":
    main()
