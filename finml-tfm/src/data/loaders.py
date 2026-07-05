from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yfinance as yf

@dataclass(frozen=True)
class DownloadReport:
    tickers_requested: List[str]
    tickers_returned: List[str]
    start: str
    end: str
    price_field_used: str
    coverage: pd.Series          # % cobertura por ticker
    dropped_tickers: List[str]   # tickers descartados por baja cobertura

def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def _extract_price_panel(df: pd.DataFrame, price_field: str) -> Tuple[pd.DataFrame, str]:
    """
    yfinance devuelve:
    - MultiIndex columns si múltiples tickers
    - columns simples si uno
    """
    if df.empty:
        raise ValueError("Descarga vacía: yfinance no devolvió datos.")

    if isinstance(df.columns, pd.MultiIndex):
        # columnas: (PriceField, Ticker)
        if price_field in df.columns.get_level_values(0):
            prices = df[price_field].copy()
            used = price_field
        else:
            # fallback
            prices = df["Close"].copy()
            used = "Close"
    else:
        # Single ticker
        if price_field in df.columns:
            prices = df[[price_field]].copy()
            used = price_field
        elif "Close" in df.columns:
            prices = df[["Close"]].copy()
            used = "Close"
        else:
            raise ValueError("No se encuentra campo de precio (Adj Close/Close).")

    # Si single ticker, su columna se llamará price_field; renombramos si hace falta fuera
    return prices, used

def download_prices(
    tickers: List[str],
    start: str,
    end: str,
    price_field: str = "Adj Close",
) -> Tuple[pd.DataFrame, str]:
    """
    Devuelve DataFrame de precios con columnas=tickers e índice=fechas.
    """
    df = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    prices, used_field = _extract_price_panel(df, price_field)

    # Normalizar columnas a tickers
    if not isinstance(prices.columns, pd.Index) or prices.columns.nlevels != 1:
        # MultiIndex ya es (ticker) tras seleccionar price_field
        pass

    # En caso de single ticker, la columna puede ser "Adj Close"/"Close"
    if prices.shape[1] == 1 and prices.columns[0] in {"Adj Close", "Close"} and len(tickers) == 1:
        prices.columns = pd.Index(tickers)

    prices = prices.sort_index()
    return prices, used_field

def compute_coverage(prices: pd.DataFrame) -> pd.Series:
    """
    Cobertura por ticker = % de días con dato no nulo.
    """
    total = len(prices.index)
    if total == 0:
        raise ValueError("No hay filas en precios.")
    return (prices.notna().sum(axis=0) / total).astype(float)

def clean_prices(
    prices: pd.DataFrame,
    min_coverage: float = 0.97,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    - Elimina tickers con cobertura < min_coverage
    - Forward-fill limitado (para huecos pequeños) y luego dropna final
    """
    coverage = compute_coverage(prices)
    dropped = coverage[coverage < min_coverage].index.tolist()

    cleaned = prices.drop(columns=dropped, errors="ignore").copy()

    # Rellenos moderados para pequeños huecos (festivos/asíncronos). Limit evita rellenar grandes gaps.
    cleaned = cleaned.ffill(limit=5)

    # Después, eliminamos filas que aún tengan NaNs (para alinear universo)
    cleaned = cleaned.dropna(how="any")

    return cleaned, coverage, dropped

def save_prices(prices: pd.DataFrame, processed_dir: Path, filename: str) -> Path:
    _ensure_dir(processed_dir)
    out_path = processed_dir / filename
    prices.to_parquet(out_path)
    return out_path

def load_prices(processed_dir: Path, filename: str) -> pd.DataFrame:
    path = processed_dir / filename
    return pd.read_parquet(path)

def build_prices_dataset(
    tickers_map: Dict[str, str],
    start: str,
    end: str,
    processed_dir: Path,
    filename: str = "prices.parquet",
    price_field: str = "Adj Close",
    min_coverage: float = 0.97,
) -> DownloadReport:
    """
    Función 'todo en uno' para:
    - descargar
    - limpiar
    - guardar
    - devolver un reporte de calidad
    """
    tickers = list(tickers_map.values())
    prices_raw, used_field = download_prices(tickers, start, end, price_field=price_field)
    prices_clean, coverage, dropped = clean_prices(prices_raw, min_coverage=min_coverage)
    save_prices(prices_clean, processed_dir, filename)

    return DownloadReport(
        tickers_requested=tickers,
        tickers_returned=prices_raw.columns.tolist(),
        start=start,
        end=end,
        price_field_used=used_field,
        coverage=coverage,
        dropped_tickers=dropped,
    )
