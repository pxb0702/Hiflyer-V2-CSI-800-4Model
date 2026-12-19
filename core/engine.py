"""
Strict A-Share Backtesting Engine for High-Flyer Pure-Data V2 (highflyer_v2).
Enforces T+1 settlement, 100-share lot size, limit-up/limit-down locks,
board-aware risk scaling (10% Main / 20% STAR & ChiNext), and realistic A-share fees.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import pandas as pd

from config import HighFlyerV2Config


@dataclass
class TradeRecordHFV2:
    trade_id: int
    stock_code: str
    entry_date: str
    entry_price: float
    entry_prob: float
    entry_alpha: float
    exit_date: str
    exit_price: float
    exit_prob: float
    shares: int
    gross_pnl: float
    total_fees: float
    net_pnl: float
    return_pct: float
    holding_days: int
    exit_reason: str


@dataclass
class DailySnapshotHFV2:
    date: str
    cash: float
    shares: int
    stock_value: float
    total_equity: float
    daily_return: float
    drawdown: float
    benchmark_equity: float
    in_position: bool
    pred_prob: float
    pred_alpha: float


class BacktestEngineHFV2:
    def __init__(self, config: Optional[HighFlyerV2Config] = None):
        self.config = config or HighFlyerV2Config()

    def calculate_buy_fees(self, gross_cost: float) -> float:
        commission = max(gross_cost * self.config.commission_rate, self.config.min_commission)
        transfer_fee = gross_cost * self.config.transfer_fee_rate
        return commission + transfer_fee

    def calculate_sell_fees(self, gross_proceeds: float) -> float:
        commission = max(gross_proceeds * self.config.commission_rate, self.config.min_commission)
        transfer_fee = gross_proceeds * self.config.transfer_fee_rate
        stamp_duty = gross_proceeds * self.config.stamp_duty_rate
        return commission + transfer_fee + stamp_duty

    def _effective_risk_params(self, stock_code: str) -> Dict[str, float]:
        clean = "".join(filter(str.isdigit, str(stock_code)))
        is_20pct = self.config.auto_board_risk_scaling and clean.startswith(("300", "301", "688", "689"))
        scale = 1.25 if is_20pct else 1.0
        return {
            "take_profit_pct": self.config.take_profit_pct * scale,
            "stop_loss_pct": min(0.12, self.config.stop_loss_pct * scale),
            "trailing_activate_pct": self.config.trailing_activate_pct * scale,
            "trailing_drawdown_pct": self.config.trailing_drawdown_pct * (1.15 if is_20pct else 1.0),
        }

    def evaluate_exit_rule(
        self,
        entry_price: float,
        highest_price_seen: float,
        close_p: float,
        pred_prob: float,
        pred_alpha: float,
        holding_days: int,
        stock_code: str,
    ) -> Optional[Dict[str, Any]]:
        if entry_price <= 0:
            return None

        rp = self._effective_risk_params(stock_code)
        cur_gain = (close_p - entry_price) / entry_price
        peak_gain = (highest_price_seen - entry_price) / entry_price
        pullback_from_peak = (highest_price_seen - close_p) / highest_price_seen if highest_price_seen > 0 else 0.0

        if cur_gain >= rp["take_profit_pct"]:
            return {
                "exit_price": close_p * (1.0 - self.config.slippage_pct),
                "exit_reason": f"波段止盈 (+{rp['take_profit_pct'] * 100:.1f}%)",
            }

        if cur_gain <= -rp["stop_loss_pct"]:
            return {
                "exit_price": close_p * (1.0 - self.config.slippage_pct),
                "exit_reason": f"硬止损 (-{rp['stop_loss_pct'] * 100:.1f}%)",
            }

        if peak_gain >= rp["trailing_activate_pct"] and pullback_from_peak >= rp["trailing_drawdown_pct"]:
            return {
                "exit_price": close_p * (1.0 - self.config.slippage_pct),
                "exit_reason": "追踪回撤保盈平仓",
            }

        if pd.notna(pred_prob) and pd.notna(pred_alpha):
            if holding_days >= self.config.min_holding_days and (
                pred_prob <= self.config.exit_score_threshold
                or pred_alpha <= -self.config.entry_alpha_threshold
            ):
                return {
                    "exit_price": close_p * (1.0 - self.config.slippage_pct),
                    "exit_reason": f"模型Alpha转弱 (P={pred_prob:.2f}, α={pred_alpha:+.2f})",
                }

        if self.config.max_holding_days > 0 and holding_days >= self.config.max_holding_days:
            return {
                "exit_price": close_p * (1.0 - self.config.slippage_pct),
                "exit_reason": f"时间到期换仓 ({self.config.max_holding_days}日)",
            }

        return None

    def run(self, df: pd.DataFrame, stock_code: str = "002463") -> Dict[str, Any]:
        data = df.copy().reset_index(drop=True)
        n_bars = len(data)
        if n_bars < 15:
            raise ValueError(f"Insufficient historical data ({n_bars} bars) for {stock_code}")

        cash = float(self.config.initial_cash)
        shares_held = 0
        shares_available = 0
        shares_frozen = 0

        entry_price = 0.0
        entry_buy_fees = 0.0
        entry_date = ""
        entry_index = 0
        entry_prob = 0.5
        entry_alpha = 0.0
        highest_price_seen = 0.0

        trades: List[TradeRecordHFV2] = []
        equity_curve: List[DailySnapshotHFV2] = []

        bench_start_close = float(data.loc[0, "close"])
        bench_shares = int(self.config.initial_cash / bench_start_close) if bench_start_close > 0 else 0
        bench_cash = self.config.initial_cash - bench_shares * bench_start_close

        peak_equity = cash
        trade_counter = 0

        for i in range(n_bars):
            row = data.iloc[i]
            bar_date = str(row["date"])[:10]
            high_p = float(row["high"])
            close_p = float(row["close"])
            pred_prob = float(row.get("pred_prob", float("nan")))
            pred_alpha = float(row.get("pred_alpha", float("nan")))
            is_limit_up = bool(row.get("is_limit_up", False))
            is_limit_down = bool(row.get("is_limit_down", False))

            shares_available += shares_frozen
            shares_frozen = 0

            stock_value = shares_held * close_p
            total_equity = cash + stock_value
            peak_equity = max(peak_equity, total_equity)
            bench_equity = bench_cash + bench_shares * close_p

            if shares_held > 0 and shares_available > 0 and i > entry_index:
                highest_price_seen = max(highest_price_seen, high_p)
                holding_days = i - entry_index

                exit_decision = None
                if not is_limit_down:
                    exit_decision = self.evaluate_exit_rule(
                        entry_price=entry_price,
                        highest_price_seen=highest_price_seen,
                        close_p=close_p,
                        pred_prob=pred_prob,
                        pred_alpha=pred_alpha,
                        holding_days=holding_days,
                        stock_code=stock_code,
                    )

                exit_triggered = False
                exit_price = 0.0
                exit_reason = ""
                if exit_decision is not None:
                    exit_triggered = True
                    exit_price = exit_decision["exit_price"]
                    exit_reason = exit_decision["exit_reason"]
                elif i == n_bars - 1:
                    exit_triggered = True
                    exit_price = close_p
                    exit_reason = "回测期末平仓"

                if exit_triggered:
                    trade_counter += 1
                    sell_shares = shares_available
                    gross_proceeds = sell_shares * exit_price
                    sell_fees = self.calculate_sell_fees(gross_proceeds)
                    cash += gross_proceeds - sell_fees

                    invested_cost = sell_shares * entry_price
                    gross_pnl = (exit_price - entry_price) * sell_shares
                    total_fees = entry_buy_fees + sell_fees
                    net_pnl = gross_pnl - total_fees
                    ret_pct = (net_pnl / invested_cost) * 100.0 if invested_cost > 0 else 0.0

                    trades.append(TradeRecordHFV2(
                        trade_id=trade_counter,
                        stock_code=stock_code,
                        entry_date=entry_date,
                        entry_price=round(entry_price, 3),
                        entry_prob=round(entry_prob, 4),
                        entry_alpha=round(entry_alpha, 4),
                        exit_date=bar_date,
                        exit_price=round(exit_price, 3),
                        exit_prob=round(pred_prob if pd.notna(pred_prob) else 0.5, 4),
                        shares=sell_shares,
                        gross_pnl=round(gross_pnl, 2),
                        total_fees=round(total_fees, 2),
                        net_pnl=round(net_pnl, 2),
                        return_pct=round(ret_pct, 2),
                        holding_days=max(1, holding_days),
                        exit_reason=exit_reason,
                    ))

                    shares_held -= sell_shares
                    shares_available = 0
                    entry_price = 0.0
                    entry_buy_fees = 0.0
                    entry_date = ""
                    entry_prob = 0.5
                    entry_alpha = 0.0
                    highest_price_seen = 0.0

            if (
                shares_held == 0
                and i < n_bars - 1
                and not is_limit_up
                and pd.notna(pred_prob)
                and pd.notna(pred_alpha)
                and pred_prob >= self.config.entry_score_threshold
                and pred_alpha >= self.config.entry_alpha_threshold
            ):
                exec_buy_price = close_p * (1.0 + self.config.slippage_pct)
                budget = cash * self.config.max_position_pct
                buy_shares = (int(budget / exec_buy_price) // self.config.lot_size) * self.config.lot_size
                if buy_shares >= self.config.lot_size:
                    gross_cost = buy_shares * exec_buy_price
                    buy_fees = self.calculate_buy_fees(gross_cost)
                    if gross_cost + buy_fees <= cash:
                        cash -= gross_cost + buy_fees
                        shares_held = buy_shares
                        if self.config.t_plus_one:
                            shares_frozen = buy_shares
                            shares_available = 0
                        else:
                            shares_available = buy_shares
                            shares_frozen = 0

                        entry_price = exec_buy_price
                        entry_buy_fees = buy_fees
                        entry_date = bar_date
                        entry_index = i
                        entry_prob = pred_prob
                        entry_alpha = pred_alpha
                        highest_price_seen = close_p

            end_equity = cash + shares_held * close_p
            prev_eq = equity_curve[-1].total_equity if equity_curve else self.config.initial_cash
            daily_ret = (end_equity - prev_eq) / prev_eq if prev_eq > 0 else 0.0
            peak_equity = max(peak_equity, end_equity)
            dd = (end_equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0

            equity_curve.append(DailySnapshotHFV2(
                date=bar_date,
                cash=round(cash, 2),
                shares=shares_held,
                stock_value=round(shares_held * close_p, 2),
                total_equity=round(end_equity, 2),
                daily_return=round(daily_ret * 100.0, 4),
                drawdown=round(dd * 100.0, 2),
                benchmark_equity=round(bench_equity, 2),
                in_position=shares_held > 0,
                pred_prob=round(pred_prob, 4) if pd.notna(pred_prob) else 0.5,
                pred_alpha=round(pred_alpha, 4) if pd.notna(pred_alpha) else 0.0,
            ))

        return {"equity_curve": equity_curve, "trades": trades, "final_cash": cash}
