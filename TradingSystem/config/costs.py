"""A-share trading cost configuration.

Stamp duty (印花税): 0.05% on SELL only (halved from 0.1% since 2024-08-28).
Commission (佣金): ~0.025% per side, minimum 5 CNY per trade.
Transfer fee (过户费): 0.002% per side (Shanghai only, negligible for most).
"""

from dataclasses import dataclass


@dataclass
class CostConfig:
    """Trading cost parameters for A-share market."""
    stamp_duty_sell: float = 0.0005     # 0.05% 印花税（仅卖出）
    commission_rate: float = 0.00025     # 0.025% 佣金率
    min_commission: float = 5.0          # 最低佣金 5元
    transfer_fee: float = 0.00002        # 0.002% 过户费（沪市）
    lot_size: int = 100                  # 最小交易单位（1手=100股）

    def buy_cost(self, trade_value: float) -> float:
        """Calculate cost for a BUY order (commission only)."""
        commission = max(self.commission_rate * trade_value, self.min_commission)
        transfer = self.transfer_fee * trade_value
        return commission + transfer

    def sell_cost(self, trade_value: float) -> float:
        """Calculate cost for a SELL order (commission + stamp duty)."""
        commission = max(self.commission_rate * trade_value, self.min_commission)
        stamp = self.stamp_duty_sell * trade_value
        transfer = self.transfer_fee * trade_value
        return commission + stamp + transfer

    def round_down_to_lot(self, shares: float) -> int:
        """Round shares down to the nearest multiple of lot_size."""
        return int(shares // self.lot_size * self.lot_size)

    def round_shares(self, shares: float) -> int:
        """Round shares to nearest lot, floor for conservatism."""
        return self.round_down_to_lot(shares)


# Default instance
DEFAULT_COST = CostConfig()
