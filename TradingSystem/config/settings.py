"""Global settings for the trading system."""
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = ROOT_DIR / "output"

# Ensure directories exist
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Data settings
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2025-12-31"
PRICE_ADJUST = "qfq"  # 前复权

# Backtest defaults
INITIAL_CAPITAL = 100_000.0
