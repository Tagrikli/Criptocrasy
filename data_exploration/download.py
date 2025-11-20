from binance_bulk_downloader.downloader import BinanceBulkDownloader


syms = ["MANTAUSDT", "ONDOUSDT", "SEIUSDT", "TONUSDT", "INJUSDT"]


d = BinanceBulkDownloader(
    './binance_data',
    'klines',
    data_frequency="5m",
    asset="spot",
    timeperiod_per_file="monthly",
    symbols=syms)

d.run_download()