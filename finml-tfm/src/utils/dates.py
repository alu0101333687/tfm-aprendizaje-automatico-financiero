import pandas as pd

def month_end_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Devuelve el último día disponible de cada mes en el índice de precios.
    """
    s = pd.Series(idx, index=idx)
    return s.groupby([idx.year, idx.month]).tail(1).index
