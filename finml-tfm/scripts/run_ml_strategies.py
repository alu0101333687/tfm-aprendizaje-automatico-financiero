from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.loaders import load_prices
from src.backtesting.engine_portfolio import portfolio_backtest
from src.evaluation.metrics import summarize

from src.strategies.benchmarks import weights_single_asset
from src.strategies.ml import (
    weights_ml_strategy,
    weights_ml_risk_on_off,
    evaluate_ml_classifier,
    random_forest_feature_importance_walkforward,
    weights_ml_strategy_rf_tuned,
)


def save_equity(value: pd.Series, out_path: Path, title: str):
    ax = value.plot(title=title, figsize=(12, 6))
    ax.set_ylabel("Capital")

    fig = ax.figure
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    fig.clf()


def main():
    cfg = load_config("config/config.yaml")
    prices = load_prices(cfg.paths.processed_dir, cfg.paths.prices_file)

    out_dir = Path("results/ml")
    out_dir.mkdir(parents=True, exist_ok=True)

        # =========================
    # Métricas de clasificación
    # =========================

    clf_rows = []
    predictions_by_model = {}

    model_display_names = {
        "logistic": "Regresión logística",
        "random_forest": "Random Forest",
    }

    for model_type in ["logistic", "random_forest"]:
        predictions, clf_metrics = evaluate_ml_classifier(
            prices=prices,
            model_type=model_type,
            target_asset="SPY",
            min_train_years=8,
            threshold=0.50,
        )

        predictions_by_model[model_type] = predictions

        clf_metrics["Model"] = model_display_names[model_type]
        clf_rows.append(clf_metrics)

        predictions.to_csv(
            out_dir / f"{model_type}_classification_predictions.csv"
        )

    classification_table = pd.concat(
        clf_rows,
        ignore_index=True,
    ).set_index("Model")

    classification_table.to_csv(
        out_dir / "ml_classification_metrics.csv"
    )

    table_classification = classification_table[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC AUC",
            "TN",
            "FP",
            "FN",
            "TP",
        ]
    ]

    table_classification.to_csv(
        out_dir / "table_ml_classification_metrics.csv"
    )

    # =========================
    # Importancia de variables RF
    # =========================

    rf_importance = random_forest_feature_importance_walkforward(
        prices=prices,
        target_asset="SPY",
        min_train_years=8,
    )

    rf_importance.to_csv(
        out_dir / "random_forest_feature_importance.csv",
        index=False,
    )

    rf_importance.head(15).to_csv(
        out_dir / "table_rf_feature_importance_top15.csv",
        index=False,
    )

    strategies = {
        "spy_buy_hold": weights_single_asset(
            prices,
            "SPY",
        ),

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

        "ml_random_forest_tuned_spy_shy": weights_ml_strategy_rf_tuned(
            prices,
            target_asset="SPY",
            defensive_asset="SHY",
            min_train_years=8,
            threshold=0.50,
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

        rows.append(summarize(name, bt, rf=0.0))

    table = pd.DataFrame(rows).set_index("Strategy")

    display_names = {
        "spy_buy_hold": "SPY Buy & Hold",
        "ml_logistic_spy_shy": "ML Logística SPY/SHY",
        "ml_random_forest_spy_shy": "ML Random Forest SPY/SHY",
        "ml_logistic_risk_on_off": "ML Logística Risk-on/off",
        "ml_random_forest_risk_on_off": "ML Random Forest Risk-on/off",
        "ml_random_forest_tuned_spy_shy": "ML Random Forest optimizado SPY/SHY",
    }

    table.index = table.index.map(lambda x: display_names.get(x, x))

    table.to_csv(out_dir / "ml_metrics.csv")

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

    table_mem.to_csv(out_dir / "table_ml_strategies.csv")

    comparison = pd.DataFrame(
        {
            "SPY": bt_results["spy_buy_hold"]["value"],
            "Logística SPY/SHY": bt_results["ml_logistic_spy_shy"]["value"],
            "RF SPY/SHY": bt_results["ml_random_forest_spy_shy"]["value"],
            "Logística Risk-on/off": bt_results["ml_logistic_risk_on_off"]["value"],
            "RF Risk-on/off": bt_results["ml_random_forest_risk_on_off"]["value"],
        }
    )

    ax = comparison.plot(
        title="Comparación de estrategias basadas en ML",
        figsize=(14, 7),
    )

    ax.set_ylabel("Capital")

    fig = ax.figure
    fig.savefig(
        out_dir / "comparison_ml_equity_curves.png",
        dpi=150,
        bbox_inches="tight",
    )
    fig.clf()

    print("== Estrategias ML ejecutadas ==")

    print(
        table[
            [
                "CAGR [%]",
                "Volatility [%]",
                "Sharpe",
                "Max Drawdown [%]",
            ]
        ].sort_values("Sharpe", ascending=False)
    )


if __name__ == "__main__":
    main()