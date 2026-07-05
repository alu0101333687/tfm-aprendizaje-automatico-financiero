import numpy as np
import pandas as pd

TRADING_DAYS = 252

def max_drawdown(value: pd.Series) -> float:
    peak = value.cummax()
    dd = value / peak - 1.0
    return float(dd.min())

def annualized_return(returns: pd.Series) -> float:
    # geométrica
    total = (1.0 + returns).prod()
    n_days = returns.shape[0]
    if n_days <= 1:
        return np.nan
    years = n_days / TRADING_DAYS
    return float(total ** (1.0 / years) - 1.0)

def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=0) * np.sqrt(TRADING_DAYS))

def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    # rf anual -> diario aprox
    rf_daily = (1.0 + rf) ** (1.0 / TRADING_DAYS) - 1.0
    excess = returns - rf_daily
    vol = excess.std(ddof=0)
    if vol == 0:
        return np.inf
    return float(excess.mean() / vol * np.sqrt(TRADING_DAYS))

def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    rf_daily = (1.0 + rf) ** (1.0 / TRADING_DAYS) - 1.0
    excess = returns - rf_daily
    downside = excess[excess < 0]
    dd = downside.std(ddof=0)
    if dd == 0:
        return np.inf
    return float(excess.mean() / dd * np.sqrt(TRADING_DAYS))

def calmar_ratio(returns: pd.Series, value: pd.Series) -> float:
    cagr = annualized_return(returns)
    mdd = abs(max_drawdown(value))
    if mdd == 0:
        return np.inf
    return float(cagr / mdd)

def summarize(name: str, bt: dict, rf: float = 0.0) -> pd.Series:
    r = bt["returns_net"]
    v = bt["value"]

    out = {
        "Strategy": name,
        "Start": v.index.min(),
        "End": v.index.max(),
        "CAGR [%]": annualized_return(r) * 100.0,
        "Volatility [%]": annualized_volatility(r) * 100.0,
        "Sharpe": sharpe_ratio(r, rf=rf),
        "Sortino": sortino_ratio(r, rf=rf),
        "Max Drawdown [%]": max_drawdown(v) * 100.0,
        "Calmar": calmar_ratio(r, v),
        "Total Return [%]": (v.iloc[-1] / v.iloc[0] - 1.0) * 100.0,
        "Avg Daily Cost [bps]": bt["costs"].mean() * 10_000.0,
    }
    return pd.Series(out)
