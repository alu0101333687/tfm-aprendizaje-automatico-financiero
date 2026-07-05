from __future__ import annotations

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.dates import month_end_index

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from pathlib import Path

def _empty_monthly_weights(prices: pd.DataFrame) -> pd.DataFrame:
    me = month_end_index(prices.index)
    return pd.DataFrame(0.0, index=me, columns=prices.columns)


def build_ml_dataset(
    prices: pd.DataFrame,
    target_asset: str = "SPY",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Construye un dataset mensual para clasificación binaria:
    y = 1 si SPY sube el mes siguiente, 0 en caso contrario.

    Las features se calculan con información histórica disponible
    hasta cada fecha de rebalanceo.
    """

    me = month_end_index(prices.index)
    monthly_prices = prices.loc[me].copy()

    monthly_returns = monthly_prices.pct_change()

    features = pd.DataFrame(index=monthly_prices.index)

    # Momentum / retornos acumulados de SPY
    features["spy_ret_1m"] = monthly_prices[target_asset].pct_change(1)
    features["spy_ret_3m"] = monthly_prices[target_asset].pct_change(3)
    features["spy_ret_6m"] = monthly_prices[target_asset].pct_change(6)
    features["spy_ret_12m"] = monthly_prices[target_asset].pct_change(12)

    # Tendencia frente a media móvil
    features["spy_sma_6_ratio"] = (
        monthly_prices[target_asset]
        / monthly_prices[target_asset].rolling(6).mean()
        - 1.0
    )

    features["spy_sma_12_ratio"] = (
        monthly_prices[target_asset]
        / monthly_prices[target_asset].rolling(12).mean()
        - 1.0
    )

    # Volatilidad reciente de SPY
    features["spy_vol_3m"] = monthly_returns[target_asset].rolling(3).std()
    features["spy_vol_6m"] = monthly_returns[target_asset].rolling(6).std()
    features["spy_vol_12m"] = monthly_returns[target_asset].rolling(12).std()

    # Información de otros activos
    for asset in ["AGG", "GLD", "TLT", "SHY", "VUG", "VTV"]:
        if asset in monthly_prices.columns:
            features[f"{asset.lower()}_ret_3m"] = monthly_prices[asset].pct_change(3)
            features[f"{asset.lower()}_ret_6m"] = monthly_prices[asset].pct_change(6)
            features[f"{asset.lower()}_ret_12m"] = monthly_prices[asset].pct_change(12)

    # Variable objetivo: retorno futuro mensual de SPY
    future_return = monthly_prices[target_asset].pct_change().shift(-1)
    target = (future_return > 0).astype(int)

    dataset = pd.concat([features, target.rename("target")], axis=1).dropna()

    X = dataset.drop(columns=["target"])
    y = dataset["target"].astype(int)

    return X, y


def _make_model(model_type: str, random_state: int = 42):
    if model_type == "logistic":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            random_state=random_state,
            class_weight="balanced",
        )

    raise ValueError(f"Modelo no reconocido: {model_type}")

def evaluate_ml_classifier(
    prices: pd.DataFrame,
    model_type: str = "logistic",
    target_asset: str = "SPY",
    min_train_years: int = 8,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evalúa el modelo supervisado mediante validación temporal walk-forward.
    Devuelve:
    - predicciones fuera de muestra;
    - métricas agregadas de clasificación.
    """

    X, y = build_ml_dataset(prices, target_asset=target_asset)

    min_train_obs = min_train_years * 12
    rows = []

    for i in range(min_train_obs, len(X)):
        train_dates = X.index[:i]
        test_date = X.index[i]

        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]
        X_test = X.loc[[test_date]]

        model = _make_model(model_type=model_type)
        model.fit(X_train, y_train)

        if i == min_train_obs:
            if model_type == "logistic":
                print("LOGISTIC:", model.named_steps["model"].classes_)
            else:
                print("RF:", model.classes_)

        prob_up = model.predict_proba(X_test)[0, 1]
        y_pred = int(prob_up >= threshold)
        y_true = int(y.loc[test_date])

        rows.append({
            "date": test_date,
            "y_true": y_true,
            "y_pred": y_pred,
            "prob_up": prob_up,
        })

    predictions = pd.DataFrame(rows).set_index("date")

    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    prob_up = predictions["prob_up"]

    metrics = pd.DataFrame([{
        "Model": model_type,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_true, prob_up),
        "TN": confusion_matrix(y_true, y_pred)[0, 0],
        "FP": confusion_matrix(y_true, y_pred)[0, 1],
        "FN": confusion_matrix(y_true, y_pred)[1, 0],
        "TP": confusion_matrix(y_true, y_pred)[1, 1],
    }])

    return predictions, metrics

def random_forest_feature_importance_walkforward(
    prices: pd.DataFrame,
    target_asset: str = "SPY",
    min_train_years: int = 8,
) -> pd.DataFrame:
    """
    Calcula la importancia media de variables del Random Forest
    a lo largo de las recalibraciones walk-forward.
    """

    X, y = build_ml_dataset(prices, target_asset=target_asset)

    min_train_obs = min_train_years * 12
    importances = []

    for i in range(min_train_obs, len(X)):
        train_dates = X.index[:i]

        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]

        model = _make_model(model_type="random_forest")
        model.fit(X_train, y_train)
        

        imp = pd.Series(
            model.feature_importances_,
            index=X.columns,
            name=X.index[i],
        )

        importances.append(imp)

    importance_table = pd.DataFrame(importances)

    mean_importance = (
        importance_table
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    mean_importance.columns = ["Feature", "Importance"]

    return mean_importance

def weights_ml_strategy(
    prices: pd.DataFrame,
    model_type: str = "logistic",
    target_asset: str = "SPY",
    defensive_asset: str = "SHY",
    min_train_years: int = 8,
    threshold: float = 0.50,
    risk_on_weight: float = 1.0,
) -> pd.DataFrame:
    """
    Estrategia ML con validación temporal expanding window.

    En cada fecha mensual:
    - entrena con toda la información histórica anterior;
    - predice la probabilidad de subida de SPY;
    - si probabilidad >= threshold, invierte en SPY;
    - si no, invierte en SHY.
    """

    X, y = build_ml_dataset(prices, target_asset=target_asset)

    weights = _empty_monthly_weights(prices)

    min_train_obs = min_train_years * 12

    for i in range(min_train_obs, len(X)):
        train_dates = X.index[:i]
        test_date = X.index[i]

        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]
        X_test = X.loc[[test_date]]

        model = _make_model(model_type=model_type)
        model.fit(X_train, y_train)

        if hasattr(model, "predict_proba"):
            prob_up = model.predict_proba(X_test)[0, 1]
        else:
            pred = model.predict(X_test)[0]
            prob_up = float(pred)

        if prob_up >= threshold:
            weights.loc[test_date, target_asset] = risk_on_weight

            if risk_on_weight < 1.0:
                weights.loc[test_date, defensive_asset] = 1.0 - risk_on_weight

        else:
            weights.loc[test_date, defensive_asset] = 1.0

    return weights

def weights_ml_strategy_rf_tuned(
    prices: pd.DataFrame,
    target_asset: str = "SPY",
    defensive_asset: str = "SHY",
    min_train_years: int = 8,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """
    Estrategia Random Forest con optimización temporal interna.

    En cada fecha mensual:
    - utiliza una ventana expansiva de entrenamiento;
    - optimiza hiperparámetros mediante TimeSeriesSplit;
    - reentrena el mejor modelo;
    - predice el mes siguiente fuera de muestra.
    """

    X, y = build_ml_dataset(prices, target_asset=target_asset)
    weights = _empty_monthly_weights(prices)

    min_train_obs = min_train_years * 12

    param_grid = {
        "n_estimators": [100, 300],
        "max_depth": [3, 4, 5],
        "min_samples_leaf": [3, 5, 10],
    }
    best_params_history = []
    for i in range(min_train_obs, len(X)):
        train_dates = X.index[:i]
        test_date = X.index[i]

        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]
        X_test = X.loc[[test_date]]

        base_model = RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
        )

        tscv = TimeSeriesSplit(n_splits=3)

        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=tscv,
            scoring="roc_auc",
            n_jobs=-1,
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        prob_up = best_model.predict_proba(X_test)[0, 1]

        best_params_history.append({
            "date": test_date,
            **search.best_params_,
        })

        if prob_up >= threshold:
            weights.loc[test_date, target_asset] = 1.0
        else:
            weights.loc[test_date, defensive_asset] = 1.0

    out_dir = Path("results/ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(best_params_history).to_csv(
        out_dir / "rf_best_params_history.csv",
        index=False,
    )

    return weights

def weights_ml_risk_on_off(
    prices: pd.DataFrame,
    model_type: str = "logistic",
    target_asset: str = "SPY",
    min_train_years: int = 8,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """
    Variante ML risk-on/risk-off.

    Si el modelo predice entorno positivo:
    - 70% SPY
    - 30% AGG

    Si predice entorno negativo:
    - 40% SHY
    - 40% TLT
    - 20% GLD
    """

    X, y = build_ml_dataset(prices, target_asset=target_asset)
    weights = _empty_monthly_weights(prices)

    min_train_obs = min_train_years * 12

    for i in range(min_train_obs, len(X)):
        train_dates = X.index[:i]
        test_date = X.index[i]

        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]
        X_test = X.loc[[test_date]]

        model = _make_model(model_type=model_type)
        model.fit(X_train, y_train)

        prob_up = model.predict_proba(X_test)[0, 1]

        if prob_up >= threshold:
            weights.loc[test_date, "SPY"] = 0.70
            weights.loc[test_date, "AGG"] = 0.30
        else:
            weights.loc[test_date, "SHY"] = 0.40
            weights.loc[test_date, "TLT"] = 0.40
            weights.loc[test_date, "GLD"] = 0.20

    return weights