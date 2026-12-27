"""
================================================================================
PRE-TRADE RISK GATE & KILL-SWITCH SCAFFOLD (GENERIC ENGINEERING DEMO)
================================================================================
Generic Background IP demonstration — NOT financial or investment advice.
Provided "AS IS". Users must independently verify and validate all code,
risk limits, and broker behavior on their own side before any use.
================================================================================
"""
from dataclasses import dataclass
from typing import Dict, Literal, Tuple


@dataclass(frozen=True)
class RiskLimits:
    max_order_notional: float = 25_000.0
    max_gross_exposure_pct: float = 1.00
    max_daily_drawdown_pct: float = 0.03
    allow_shorting: bool = False


@dataclass(frozen=True)
class ProposedOrder:
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: float
    price: float


@dataclass
class PortfolioSnapshot:
    net_liquidation_value: float
    daily_pnl_pct: float
    positions: Dict[str, float]  # symbol -> signed share quantity
    prices: Dict[str, float]     # symbol -> current mark price
    kill_switch_active: bool = False


class PreTradeRiskGate:
    """Deterministic pre-trade checks that every proposed order must pass before routing."""

    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def evaluate(self, order: ProposedOrder, state: PortfolioSnapshot) -> Tuple[bool, str]:
        if state.kill_switch_active:
            return False, "REJECTED: Manual KILL_SWITCH is active."

        if state.daily_pnl_pct <= -abs(self.limits.max_daily_drawdown_pct):
            return False, (
                f"REJECTED: Daily drawdown circuit breaker triggered "
                f"({state.daily_pnl_pct:.2%} <= -{self.limits.max_daily_drawdown_pct:.2%})."
            )

        if order.quantity <= 0 or order.price <= 0:
            return False, "REJECTED: Non-positive order quantity or price."

        notional = order.quantity * order.price
        if notional > self.limits.max_order_notional:
            return False, (
                f"REJECTED: Order notional ${notional:,.2f} exceeds cap "
                f"${self.limits.max_order_notional:,.2f}."
            )

        cur_qty = state.positions.get(order.symbol, 0.0)
        signed_delta = order.quantity if order.side == "BUY" else -order.quantity
        new_qty = cur_qty + signed_delta

        # Naked-short guard when shorting is disabled
        if not self.limits.allow_shorting and new_qty < -1e-9:
            return False, (
                f"REJECTED: Naked-short guard blocked SELL {order.quantity} {order.symbol} "
                f"(current position: {cur_qty})."
            )

        # Post-trade gross exposure check
        projected_positions = dict(state.positions)
        projected_positions[order.symbol] = new_qty
        gross_notional = sum(
            abs(qty) * state.prices.get(sym, order.price if sym == order.symbol else 0.0)
            for sym, qty in projected_positions.items()
        )
        max_gross = state.net_liquidation_value * self.limits.max_gross_exposure_pct
        if gross_notional > max_gross + 1e-6:
            return False, (
                f"REJECTED: Post-trade gross exposure ${gross_notional:,.2f} exceeds "
                f"limit ${max_gross:,.2f} ({self.limits.max_gross_exposure_pct:.0%} NLV)."
            )

        return True, "APPROVED"
