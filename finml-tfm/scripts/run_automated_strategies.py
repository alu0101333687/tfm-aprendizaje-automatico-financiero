from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.loaders import load_prices
from src.backtesting.engine_portfolio import portfolio_backtest
from src.evaluation.metrics import summarize

from src.strategies.benchmarks import weights_single_asset

from src.strategies.automated import (
    weights_absolute_momentum,
    weights_relative_momentum_top_n,
    weights_risk_on_off,
    weights_hybrid_momentum_defensive,
)


def save_equity(value: pd.Series, out_path: Path, title: str):
    ax = value.plot(title=title, figsize=(12, 6))

    ax.set_ylabel("Capital")

    fig = ax.figure

    fig.savefig(
        out_path,
        dpi=150,
        bbox_inches="tight",
    )

    fig.clf()


def main():
    cfg = load_config("config/config.yaml")

    prices = load_prices(
        cfg.paths.processed_dir,
        cfg.paths.prices_file,
    )

    out_dir = Path("results/automated")

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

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
        # Benchmark base
        "spy_buy_hold": weights_single_asset(
            prices,
            "SPY",
        ),

        # Estrategias automatizadas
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

        "hybrid_momentum_defensive": (
            weights_hybrid_momentum_defensive(
                prices,
                universe=universe,
                defensive_assets=["SHY", "GLD"],
                top_n=2,
                lookback_months=12,
                risky_weight=0.60,
            )
        ),
    }

    rows = []

    bt_results = {}

    for name, w in strategies.items():

        bt = portfolio_backtest(
            prices=prices,
            weights=w,
            init_cash=10_000,
            fee_bps=5.0,
            slippage_bps=5.0,
        )

        bt_results[name] = bt

        save_equity(
            bt["value"],
            out_dir / f"{name}_equity.png",
            f"Equity Curve - {name}",
        )

        rows.append(
            summarize(
                name,
                bt,
                rf=0.0,
            )
        )

    table = pd.DataFrame(rows).set_index("Strategy")

    display_names = {
        "spy_buy_hold": "SPY Buy & Hold",
        "absolute_momentum_spy": "Momentum absoluto SPY",
        "relative_momentum_top3": "Momentum relativo Top 3",
        "risk_on_off": "Risk-on / Risk-off",
        "hybrid_momentum_defensive": (
            "Híbrida momentum-defensiva"
        ),
    }

    table.index = table.index.map(
        lambda x: display_names.get(x, x)
    )

    table.to_csv(
        out_dir / "automated_metrics.csv"
    )

    table_mem = table[
        [
            "CAGR [%]",
            "Volatility [%]",
            "Sharpe",
            "Sortino",
            "Max Drawdown [%]",
            "Calmar",
            "Total Return [%]",
        ]
    ]

    table_mem.to_csv(
        out_dir / "table_automated_strategies.csv"
    )

    # =========================
    # Gráfico comparativo final
    # =========================

    comparison = pd.DataFrame({
        "SPY": bt_results["spy_buy_hold"]["value"],
        "Momentum absoluto": (
            bt_results["absolute_momentum_spy"]["value"]
        ),
        "Risk-on/off": (
            bt_results["risk_on_off"]["value"]
        ),
        "Momentum Top 3": (
            bt_results["relative_momentum_top3"]["value"]
        ),
        "Híbrida": (
            bt_results[
                "hybrid_momentum_defensive"
            ]["value"]
        ),
    })

    ax = comparison.plot(
        title="Comparación de estrategias",
        figsize=(14, 7),
    )

    ax.set_ylabel("Capital")

    fig = ax.figure

    fig.savefig(
        out_dir / "comparison_equity_curves.png",
        dpi=150,
        bbox_inches="tight",
    )

    fig.clf()

    print("== Estrategias automatizadas ejecutadas ==")

    print(
        table[
            [
                "CAGR [%]",
                "Volatility [%]",
                "Sharpe",
                "Max Drawdown [%]",
            ]
        ].sort_values(
            "Sharpe",
            ascending=False,
        )
    )


if __name__ == "__main__":
    main()