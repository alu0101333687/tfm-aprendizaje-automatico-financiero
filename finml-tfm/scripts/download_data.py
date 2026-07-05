from src.config import load_config
from src.data.loaders import build_prices_dataset

def main():
    cfg = load_config("config/config.yaml")
    report = build_prices_dataset(
        tickers_map=cfg.data.tickers,
        start=cfg.data.start_date,
        end=cfg.data.end_date,
        processed_dir=cfg.paths.processed_dir,
        filename=cfg.paths.prices_file,
        price_field=cfg.data.price_field,
        min_coverage=cfg.data.min_coverage,
    )

    print("== Descarga completada ==")
    print(f"Rango: {report.start} -> {report.end}")
    print(f"Campo de precio usado: {report.price_field_used}")
    print(f"Tickers solicitados: {report.tickers_requested}")
    print(f"Tickers devueltos: {report.tickers_returned}")
    print("Cobertura por ticker:")
    print((report.coverage * 100).round(2).astype(str) + "%")
    if report.dropped_tickers:
        print(f"Tickers descartados por baja cobertura (<{cfg.data.min_coverage:.2f}): {report.dropped_tickers}")
    else:
        print("No se descartó ningún ticker por cobertura.")

if __name__ == "__main__":
    main()
