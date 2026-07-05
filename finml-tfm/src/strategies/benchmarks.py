import pandas as pd

from src.utils.dates import month_end_index


def weights_single_asset(
    prices: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    """
    Estrategia buy & hold de un único activo.
    """

    me = month_end_index(prices.index)

    w = pd.DataFrame(
        0.0,
        index=me,
        columns=prices.columns,
    )

    w[ticker] = 1.0

    return w