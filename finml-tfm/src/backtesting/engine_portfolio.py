from __future__ import annotations
import pandas as pd


def expand_weights_to_daily(prices: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    w = weights.reindex(prices.index).ffill().fillna(0.0)
    w = w[prices.columns]

    row_sum = w.sum(axis=1)
    nonzero = row_sum != 0
    w.loc[nonzero] = w.loc[nonzero].div(row_sum[nonzero], axis=0)

    return w


def portfolio_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    init_cash: float = 10_000,
    fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
) -> dict:

    prices = prices.sort_index().copy()
    w_daily = expand_weights_to_daily(prices, weights)

    rets = prices.pct_change().fillna(0.0)

    port_ret_gross = (w_daily.shift(1).fillna(0.0) * rets).sum(axis=1)

    # Turnover incluyendo entrada inicial desde cartera 100% fiat
    prev_w = w_daily.shift(1).fillna(0.0)
    turnover = (w_daily - prev_w).abs().sum(axis=1)

    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    costs = turnover * cost_rate

    port_ret_net = port_ret_gross - costs
    value = (1.0 + port_ret_net).cumprod() * init_cash

    return {
        "weights_daily": w_daily,
        "returns_gross": port_ret_gross,
        "returns_net": port_ret_net,
        "costs": costs,
        "turnover": turnover,
        "value": value,
    }