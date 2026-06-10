"""Tests for trading cost configuration."""

from config.costs import CostConfig, DEFAULT_COST


class TestCostConfig:
    def test_buy_cost_calculation(self):
        cfg = CostConfig()
        # Buy 100 shares at 10 CNY = 1000 CNY
        cost = cfg.buy_cost(1000)
        # Commission: 0.025% * 1000 = 0.25 (below min)
        # So it should be min_commission 5 CNY + transfer fee
        assert cost >= 5.0
        assert cost <= 5.5

    def test_sell_cost_calculation(self):
        cfg = CostConfig()
        # Sell 100 shares at 10 CNY = 1000 CNY
        cost = cfg.sell_cost(1000)
        # Commission: min 5 CNY + stamp duty: 0.05% * 1000 = 0.5 CNY
        expected = 5.0 + 0.5 + cfg.transfer_fee * 1000
        assert abs(cost - expected) < 0.1

    def test_large_trade_commission(self):
        cfg = CostConfig()
        # Buy 10000 shares at 100 CNY = 1,000,000 CNY
        trade_value = 1_000_000
        cost = cfg.buy_cost(trade_value)
        # Commission should be 0.025% = 250 CNY (not min)
        expected_commission = 250.0
        assert cost > expected_commission

    def test_stamp_duty_only_on_sell(self):
        cfg = CostConfig(stamp_duty_sell=0.0005)
        buy_cost = cfg.buy_cost(100_000)
        sell_cost = cfg.sell_cost(100_000)
        # Sell cost should be higher due to stamp duty
        assert sell_cost > buy_cost

    def test_round_down_to_lot(self):
        cfg = CostConfig(lot_size=100)
        assert cfg.round_down_to_lot(150) == 100
        assert cfg.round_down_to_lot(199) == 100
        assert cfg.round_down_to_lot(200) == 200
        assert cfg.round_down_to_lot(0) == 0

    def test_round_shares(self):
        cfg = CostConfig(lot_size=100)
        assert cfg.round_shares(250) == 200  # floor

    def test_default_cost(self):
        assert DEFAULT_COST.lot_size == 100
        assert DEFAULT_COST.stamp_duty_sell == 0.0005
