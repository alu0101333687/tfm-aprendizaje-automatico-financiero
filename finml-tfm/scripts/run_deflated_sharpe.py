from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

from src.config import load_config
from src.data.loaders import load_prices
from src.backtesting.engine_portfolio import portfolio_backtest

from src.strategies.portfolios import (
    weights_single,
    weights_equal,
    weights_6040,
    weights_value_growth_5050,
    weights_permanent,
    weights_golden_butterfly,
    weights_all_weather,
)

from src.strategies.automated import (
    weights_absolute_momentum,
    weights_relative_momentum_top_n,
    weights_risk_on_off,
    weights_hybrid_momentum_defensive,
)

from src.strategies.ml import (
    weights_ml_strategy,
    weights_ml_risk_on_off,
)


TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649


def sharpe_daily(returns: pd.Series) -> float:
    returns = returns.dropna()
    if returns.std() == 0:
        return np.nan
    return returns.mean() / returns.std()


def deflated_sharpe_ratio(
    returns: pd.Series,
    sr_benchmark: float,
) -> dict:
    returns = returns.dropna()
    n = len(returns)

    sr = sharpe_daily(returns)
    sk = skew(returns, bias=False)
    kt = kurtosis(returns, fisher=False, bias=False)

    denominator = np.sqrt(
        1 - sk * sr + ((kt - 1) / 4) * sr**2
    )

    z = ((sr - sr_benchmark) * np.sqrt(n - 1)) / denominator
    dsr = norm.cdf(z)

    return {
        "Sharpe daily": sr,
        "Sharpe annualized": sr * np.sqrt(TRADING_DAYS),
        "Skewness": sk,
        "Kurtosis": kt,
        "N": n,
        "DSR": dsr,
    }


def main():
    cfg = load_config("config/config.yaml")
    prices = load_prices(cfg.paths.processed_dir, cfg.paths.prices_file)

    out_dir = Path("results/significance")
    out_dir.mkdir(parents=True, exist_ok=True)

    universe = [
        "SPY",
        "AGG",
        "GLD",
        "VTV",
        "VUG",
        "TLT",
        "IEF",
        "SHY",
    ]

    strategies = {
        # Benchmarks
        "cash_proxy_shy": weights_single(prices, "SHY"),
        "bonds_agg": weights_single(prices, "AGG"),
        "bonds_intermediate_ief": weights_single(prices, "IEF"),
        "bonds_long_tlt": weights_single(prices, "TLT"),
        "bonds_equal": weights_equal(prices, ["AGG", "IEF", "TLT"]),
        "index_spy": weights_single(prices, "SPY"),
        "portfolio_60_40": weights_6040(prices),
        "value_vtv": weights_single(prices, "VTV"),
        "growth_vug": weights_single(prices, "VUG"),
        "value_growth_50_50": weights_value_growth_5050(prices),
        "permanent_portfolio": weights_permanent(prices),
        "golden_butterfly": weights_golden_butterfly(prices),
        "all_weather": weights_all_weather(prices),

        # Automatizadas
        "absolute_momentum_spy": weights_absolute_momentum(
            prices,
            risky_asset="SPY",
            defensive_asset="SHY",
            lookback_months=12,
        ),
        "relative_momentum_top3": weights_relative_momentum_top_n(
            prices,
            universe=universe,
            top_n=3,
            lookback_months=12,
        ),
        "risk_on_off": weights_risk_on_off(
            prices,
            signal_asset="SPY",
            lookback_months=10,
        ),
        "hybrid_momentum_defensive": weights_hybrid_momentum_defensive(
            prices,
            universe=universe,
            defensive_assets=["SHY", "GLD"],
            top_n=2,
            lookback_months=12,
            risky_weight=0.60,
        ),

        # ML
        "ml_logistic_spy_shy": weights_ml_strategy(
            prices,
            model_type="logistic",
            target_asset="SPY",
            defensive_asset="SHY",
            min_train_years=8,
            threshold=0.50,
        ),
        "ml_random_forest_spy_shy": weights_ml_strategy(
            prices,
            model_type="random_forest",
            target_asset="SPY",
            defensive_asset="SHY",
            min_train_years=8,
            threshold=0.50,
        ),
        "ml_logistic_risk_on_off": weights_ml_risk_on_off(
            prices,
            model_type="logistic",
            target_asset="SPY",
            min_train_years=8,
            threshold=0.50,
        ),
        "ml_random_forest_risk_on_off": weights_ml_risk_on_off(
            prices,
            model_type="random_forest",
            target_asset="SPY",
            min_train_years=8,
            threshold=0.50,
        ),
    }

    returns = {}

    for name, weights in strategies.items():
        bt = portfolio_backtest(
            prices=prices,
            weights=weights,
            init_cash=10_000,
            fee_bps=5.0,
            slippage_bps=5.0,
        )

        returns[name] = bt["returns_net"]

    returns_df = pd.DataFrame(returns).dropna()
    returns_df.to_csv(out_dir / "strategy_returns_net.csv")

    daily_sharpes = returns_df.apply(sharpe_daily).dropna()

    n_strategies = len(daily_sharpes)
    n_trials = n_strategies
    sr_std = daily_sharpes.std(ddof=1)

    expected_max_sr = sr_std * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))
    )

    print(f"Number of strategies: {n_strategies}")
    print(f"Number of trials used for DSR: {n_trials}")
    print(f"Sharpe threshold annualized: {expected_max_sr * np.sqrt(TRADING_DAYS):.4f}")

    rows = []

    for name in returns_df.columns:
        stats = deflated_sharpe_ratio(
            returns_df[name],
            sr_benchmark=expected_max_sr,
        )
        stats["Strategy"] = name
        rows.append(stats)

    table = pd.DataFrame(rows).set_index("Strategy")

    table["Sharpe threshold annualized"] = (
        expected_max_sr * np.sqrt(TRADING_DAYS)
    )
    table["Number of strategies"] = n_strategies
    table["Number of trials used for DSR"] = n_trials

    table = table.sort_values("Sharpe annualized", ascending=False)

    table.to_csv(out_dir / "deflated_sharpe_results.csv")

    table_display = table[
        [
            "Sharpe annualized",
            "Sharpe threshold annualized",
            "DSR",
            "Skewness",
            "Kurtosis",
            "N",
            "Number of strategies",
            "Number of trials used for DSR",
        ]
    ]

    table_display.to_csv(
        out_dir / "table_deflated_sharpe_results.csv"
    )

    print("== Deflated Sharpe Ratio ==")
    print(table_display)


if __name__ == "__main__":
    main()