from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class Paths:
    processed_dir: Path
    prices_file: str

@dataclass(frozen=True)
class DataConfig:
    tickers: dict
    start_date: str
    end_date: str
    price_field: str
    min_coverage: float

@dataclass(frozen=True)
class AppConfig:
    data: DataConfig
    paths: Paths

def load_config(path: str = "config/config.yaml") -> AppConfig:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    data = DataConfig(
        tickers=cfg["data"]["tickers"],
        start_date=cfg["data"]["start_date"],
        end_date=cfg["data"]["end_date"],
        price_field=cfg["data"].get("price_field", "Adj Close"),
        min_coverage=float(cfg["data"].get("min_coverage", 0.95)),
    )
    paths = Paths(
        processed_dir=Path(cfg["paths"]["processed_dir"]),
        prices_file=cfg["paths"]["prices_file"],
    )
    return AppConfig(data=data, paths=paths)
