"""Unit tests for Causality Audit & Pre-Trade Risk Gate (unittest & pytest compatible)."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from causality_audit import assert_causal_signal, rolling_slope_buggy, rolling_slope_honest
from pre_trade_risk import PortfolioSnapshot, PreTradeRiskGate, ProposedOrder, RiskLimits


class TestCausalityAudit(unittest.TestCase):
    def setUp(self):
        # Synthetic step-function series: +1.0 per bar for 100 bars, then flat
        up = np.arange(100, dtype=float)
        flat = np.full(40, 99.0)
        self.step_series = np.concatenate([up, flat])

    def test_buggy_kernel_fails_causality_check(self):
        is_causal = assert_causal_signal(
            lambda x: rolling_slope_buggy(x, window=20),
            self.step_series,
            cutoff_idx=95,
        )
        self.assertFalse(is_causal, "Buggy convolution slice must fail causality check!")

    def test_honest_kernel_passes_causality_check(self):
        is_causal = assert_causal_signal(
            lambda x: rolling_slope_honest(x, window=20),
            self.step_series,
            cutoff_idx=95,
        )
        self.assertTrue(is_causal, "Honest trailing kernel must be strictly causal!")

    def test_honest_slope_matches_exact_step_slope(self):
        slopes = rolling_slope_honest(self.step_series, window=20)
        # During pure +1/bar ramp (bars 19..99), exact linear regression slope is 1.0
        self.assertAlmostEqual(slopes[80], 1.0, places=9)
        self.assertAlmostEqual(slopes[99], 1.0, places=9)
        # After 20 flat bars (bar 125), slope is 0.0
        self.assertAlmostEqual(slopes[125], 0.0, places=9)


class TestPreTradeRiskGate(unittest.TestCase):
    def setUp(self):
        self.gate = PreTradeRiskGate(
            RiskLimits(
                max_order_notional=10_000.0,
                max_gross_exposure_pct=1.0,
                max_daily_drawdown_pct=0.03,
                allow_shorting=False,
            )
        )
        self.base_state = PortfolioSnapshot(
            net_liquidation_value=50_000.0,
            daily_pnl_pct=-0.005,
            positions={"SPY": 20.0},
            prices={"SPY": 500.0, "QQQ": 400.0},
            kill_switch_active=False,
        )

    def test_valid_order_approved(self):
        ok, msg = self.gate.evaluate(ProposedOrder("QQQ", "BUY", 10.0, 400.0), self.base_state)
        self.assertTrue(ok, msg)

    def test_daily_drawdown_circuit_breaker_blocks(self):
        stressed = PortfolioSnapshot(50_000.0, -0.035, {"SPY": 20.0}, {"SPY": 500.0})
        ok, msg = self.gate.evaluate(ProposedOrder("SPY", "BUY", 5.0, 500.0), stressed)
        self.assertFalse(ok)
        self.assertIn("circuit breaker", msg.lower())

    def test_naked_short_guard_blocks_oversell(self):
        # Selling 15 QQQ @ $400 = $6,000 (within $10k notional cap), while holding 0 QQQ
        ok, msg = self.gate.evaluate(ProposedOrder("QQQ", "SELL", 15.0, 400.0), self.base_state)
        self.assertFalse(ok)
        self.assertIn("naked-short", msg.lower())

    def test_notional_cap_blocks_large_order(self):
        ok, msg = self.gate.evaluate(ProposedOrder("QQQ", "BUY", 30.0, 400.0), self.base_state)
        self.assertFalse(ok)
        self.assertIn("notional", msg.lower())

    def test_manual_kill_switch_blocks_all(self):
        halted = PortfolioSnapshot(50_000.0, 0.01, {"SPY": 20.0}, {"SPY": 500.0}, kill_switch_active=True)
        ok, msg = self.gate.evaluate(ProposedOrder("SPY", "BUY", 1.0, 500.0), halted)
        self.assertFalse(ok)
        self.assertIn("kill_switch", msg.lower())


if __name__ == "__main__":
    unittest.main()
