from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_config
from src.data.loaders import load_prices
from src.strategies.portfolios import (
    weights_zero,
    weights_single,
    weights_equal,
    weights_6040,
    weights_value_growth_5050,
    weights_permanent,
    weights_golden_butterfly,
    weights_all_weather,
)
from src.backtesting.engine_portfolio import portfolio_backtest
from src.evaluation.metrics import summarize
from matplotlib.ticker import PercentFormatter


def save_equity(value: pd.Series, out_path: Path, title: str):
    ax = value.plot(title=title)
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Valor de cartera")
    fig = ax.figure
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_weights_table(strategies: dict, out_path: Path):
    rows = []

    for name, weights in strategies.items():
        first_w = weights.iloc[0]
        row = first_w[first_w != 0].to_dict()
        row["Strategy"] = name
        rows.append(row)

    table = pd.DataFrame(rows).fillna(0.0).set_index("Strategy")
    table.to_csv(out_path)
    return table


def main():
    cfg = load_config("config/config.yaml")
    prices = load_prices(cfg.paths.processed_dir, cfg.paths.prices_file)

    out_dir = Path("results/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    strategies = {
        # 6.1 Fiat / no invertir
        "fiat_no_invest": weights_zero(prices),
        "cash_proxy_shy": weights_single(prices, "SHY"),

        # 6.2 Renta fija
        "bonds_agg": weights_single(prices, "AGG"),
        "bonds_intermediate_ief": weights_single(prices, "IEF"),
        "bonds_long_tlt": weights_single(prices, "TLT"),
        "bonds_equal": weights_equal(prices, ["AGG", "IEF", "TLT"]),

        # 6.3 Renta variable pasiva
        "index_spy": weights_single(prices, "SPY"),
        "portfolio_60_40": weights_6040(prices),

        # 6.4 Value / Growth
        "value_vtv": weights_single(prices, "VTV"),
        "growth_vug": weights_single(prices, "VUG"),
        "value_growth_50_50": weights_value_growth_5050(prices),

        # 6.5 Carteras multiactivo
        "permanent_portfolio": weights_permanent(prices),
        "golden_butterfly": weights_golden_butterfly(prices),
        "all_weather": weights_all_weather(prices),
    }

    save_weights_table(strategies, out_dir / "benchmark_weights.csv")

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
            f"Evolución de cartera - {name}",
        )

        rows.append(summarize(name, bt, rf=0.0))

    table = pd.DataFrame(rows).set_index("Strategy")
    table.to_csv(out_dir / "benchmarks_metrics.csv")

    table_mem = table[
        [
            "CAGR [%]",
            "Volatility [%]",
            "Sharpe",
            "Sortino",
            "Max Drawdown [%]",
            "Calmar",
            "Total Return [%]",
            "Avg Daily Cost [bps]",
        ]
    ]

    table_mem.to_csv(out_dir / "table_6_1_benchmarks.csv")

    # =========================
    # Gráfico comparativo final
    # =========================

    comparison = pd.DataFrame({
        "SPY": bt_results["index_spy"]["value"],
        "Growth (VUG)": bt_results["growth_vug"]["value"],
        "60/40": bt_results["portfolio_60_40"]["value"],
        "Permanent Portfolio": bt_results["permanent_portfolio"]["value"],
        "Golden Butterfly": bt_results["golden_butterfly"]["value"],
    })

    ax = comparison.plot(
        title="Curvas de capital comparadas",
        figsize=(14, 7),
    )

    ax.set_xlabel("Fecha")
    ax.set_ylabel("Valor de cartera")
    ax.grid(True, alpha=0.3)

    fig = ax.figure

    fig.savefig(
        out_dir / "fig_8_1_curvas_capital_benchmarks.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("== Estrategias clásicas ejecutadas ==")
    print(
        table[
            ["CAGR [%]", "Volatility [%]", "Sharpe", "Max Drawdown [%]", "Calmar"]
        ].sort_values("Sharpe", ascending=False)
    )

    # =========================
    # Drawdowns comparados
    # =========================

    drawdowns = pd.DataFrame({
        "SPY": (
            bt_results["index_spy"]["value"]
            / bt_results["index_spy"]["value"].cummax()
            - 1
        ),
        "Growth (VUG)": (
            bt_results["growth_vug"]["value"]
            / bt_results["growth_vug"]["value"].cummax()
            - 1
        ),
        "60/40": (
            bt_results["portfolio_60_40"]["value"]
            / bt_results["portfolio_60_40"]["value"].cummax()
            - 1
        ),
        "Permanent Portfolio": (
            bt_results["permanent_portfolio"]["value"]
            / bt_results["permanent_portfolio"]["value"].cummax()
            - 1
        ),
        "Golden Butterfly": (
            bt_results["golden_butterfly"]["value"]
            / bt_results["golden_butterfly"]["value"].cummax()
            - 1
        ),
    })

    ax = drawdowns.plot(
    title="Drawdowns comparados de estrategias benchmark",
    figsize=(14, 7),
    )
    ax.axhline(
    y=0,
    color="black",
    linestyle="--",
    linewidth=1,
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, alpha=0.3)

    fig = ax.figure

    fig.savefig(
        out_dir / "fig_8_2_drawdowns_benchmarks.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =========================
    # Riesgo frente a rentabilidad
    # =========================

    risk_return = table.copy()

    risk_return = risk_return.drop(
        index="fiat_no_invest",
        errors="ignore",
    )

    labels = {
        "cash_proxy_shy": "SHY",
        "bonds_agg": "AGG",
        "bonds_intermediate_ief": "IEF",
        "bonds_long_tlt": "TLT",
        "bonds_equal": "Bonos eq.",
        "index_spy": "SPY",
        "portfolio_60_40": "60/40",
        "value_vtv": "Value",
        "growth_vug": "Growth",
        "value_growth_50_50": "Value/Growth",
        "permanent_portfolio": "Permanent",
        "golden_butterfly": "Golden Butterfly",
        "all_weather": "All Weather",
    }

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.scatter(
        risk_return["Volatility [%]"],
        risk_return["CAGR [%]"],
        s=80,
    )

    for strategy_name, row in risk_return.iterrows():
        ax.annotate(
            labels.get(strategy_name, strategy_name),
            (
                row["Volatility [%]"],
                row["CAGR [%]"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_title("Riesgo frente a rentabilidad de estrategias benchmark")
    ax.set_xlabel("Volatilidad anualizada (%)")
    ax.set_ylabel("CAGR (%)")
    ax.grid(True, alpha=0.3)

    fig.savefig(
        out_dir / "fig_8_4_riesgo_rentabilidad_benchmarks.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

if __name__ == "__main__":
    main()