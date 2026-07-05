import pandas as pd
from src.utils.dates import month_end_index


def _empty_weights(prices: pd.DataFrame) -> pd.DataFrame:
    me = month_end_index(prices.index)
    return pd.DataFrame(0.0, index=me, columns=prices.columns)


def weights_absolute_momentum(
    prices: pd.DataFrame,
    risky_asset: str = "SPY",
    defensive_asset: str = "SHY",
    lookback_months: int = 12,
) -> pd.DataFrame:
    """
    Momentum absoluto:
    - Si el retorno pasado del activo de riesgo es positivo, invierte en él.
    - Si no, invierte en activo defensivo.
    """
    w = _empty_weights(prices)
    lookback_days = lookback_months * 21

    momentum = prices[risky_asset].pct_change(lookback_days)

    for date in w.index:
        if momentum.loc[date] > 0:
            w.loc[date, risky_asset] = 1.0
        else:
            w.loc[date, defensive_asset] = 1.0

    return w


def weights_relative_momentum_top_n(
    prices: pd.DataFrame,
    universe: list[str],
    top_n: int = 3,
    lookback_months: int = 12,
) -> pd.DataFrame:
    """
    Momentum relativo:
    - Calcula retorno pasado de cada activo.
    - Selecciona los top_n activos con mejor momentum.
    - Asigna pesos iguales entre ellos.
    """
    w = _empty_weights(prices)
    lookback_days = lookback_months * 21

    momentum = prices[universe].pct_change(lookback_days)

    for date in w.index:
        scores = momentum.loc[date].dropna()

        if len(scores) < top_n:
            continue

        selected = scores.sort_values(ascending=False).head(top_n).index
        w.loc[date, selected] = 1.0 / top_n

    return w


def weights_risk_on_off(
    prices: pd.DataFrame,
    signal_asset: str = "SPY",
    lookback_months: int = 10,
) -> pd.DataFrame:
    """
    Estrategia risk-on / risk-off:
    - Si SPY tiene momentum positivo: cartera ofensiva.
    - Si SPY tiene momentum negativo: cartera defensiva.
    """
    w = _empty_weights(prices)
    lookback_days = lookback_months * 21

    signal = prices[signal_asset].pct_change(lookback_days)

    for date in w.index:
        if signal.loc[date] > 0:
            # Entorno favorable al riesgo
            w.loc[date, "SPY"] = 0.70
            w.loc[date, "AGG"] = 0.30
        else:
            # Entorno defensivo
            w.loc[date, "SHY"] = 0.40
            w.loc[date, "TLT"] = 0.40
            w.loc[date, "GLD"] = 0.20

    return w


def weights_hybrid_momentum_defensive(
    prices: pd.DataFrame,
    universe: list[str],
    defensive_assets: list[str] = ["SHY", "GLD"],
    top_n: int = 2,
    lookback_months: int = 12,
    risky_weight: float = 0.60,
) -> pd.DataFrame:
    """
    Estrategia híbrida:
    - 60% en los top_n activos por momentum.
    - 40% repartido entre activos defensivos.
    """
    w = _empty_weights(prices)
    lookback_days = lookback_months * 21

    momentum = prices[universe].pct_change(lookback_days)
    defensive_weight = 1.0 - risky_weight

    for date in w.index:
        scores = momentum.loc[date].dropna()

        if len(scores) < top_n:
            continue

        selected = scores.sort_values(ascending=False).head(top_n).index

        for asset in selected:
            w.loc[date, asset] += risky_weight / top_n

        for asset in defensive_assets:
            w.loc[date, asset] += defensive_weight / len(defensive_assets)

    return w