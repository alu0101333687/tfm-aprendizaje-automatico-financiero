import pandas as pd
from src.utils.dates import month_end_index


def _weights_at_month_end(prices: pd.DataFrame, weights_map: dict) -> pd.DataFrame:
    me = month_end_index(prices.index)
    w = pd.DataFrame(0.0, index=me, columns=prices.columns)

    for ticker, weight in weights_map.items():
        if ticker not in w.columns:
            raise KeyError(f"Ticker {ticker} no existe en prices.columns")
        w[ticker] = float(weight)

    return w


def weights_zero(prices: pd.DataFrame) -> pd.DataFrame:
    """Estrategia sin inversión: capital en fiat, rentabilidad cero."""
    me = month_end_index(prices.index)
    return pd.DataFrame(0.0, index=me, columns=prices.columns)


def weights_single(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    return _weights_at_month_end(prices, {ticker: 1.0})


def weights_equal(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    weight = 1.0 / len(tickers)
    return _weights_at_month_end(prices, {ticker: weight for ticker in tickers})


def weights_6040(prices: pd.DataFrame) -> pd.DataFrame:
    """Cartera clásica 60/40: 60% renta variable, 40% renta fija agregada."""
    return _weights_at_month_end(prices, {
        "SPY": 0.60,
        "AGG": 0.40,
    })


def weights_value_growth_5050(prices: pd.DataFrame) -> pd.DataFrame:
    return _weights_at_month_end(prices, {
        "VTV": 0.50,
        "VUG": 0.50,
    })


def weights_permanent(prices: pd.DataFrame) -> pd.DataFrame:
    return _weights_at_month_end(prices, {
        "SPY": 0.25,
        "TLT": 0.25,
        "GLD": 0.25,
        "SHY": 0.25,
    })


def weights_golden_butterfly(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Aproximación de Golden Butterfly con el universo disponible:
    - VUG como proxy de crecimiento
    - VTV como proxy value
    - TLT bonos largo plazo
    - SHY efectivo / corto plazo
    - GLD oro
    """
    return _weights_at_month_end(prices, {
        "VUG": 0.20,
        "VTV": 0.20,
        "TLT": 0.20,
        "SHY": 0.20,
        "GLD": 0.20,
    })


def weights_all_weather(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Aproximación simplificada del All Weather Portfolio.
    Se utiliza GLD como proxy de activo real / cobertura inflacionaria.
    """
    return _weights_at_month_end(prices, {
        "SPY": 0.30,
        "TLT": 0.40,
        "IEF": 0.15,
        "GLD": 0.15,
    })