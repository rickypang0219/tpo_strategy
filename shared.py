import math
import pandas as pd
import polars as pl
import numpy as np
import yfinance as yf


def blocking_process(df: pl.DataFrame, tick_size: int | float):
    price_count = dict()
    for row in df.iter_rows(named=True):
        h = row["high"]
        l = row["low"]

        tpo_h = math.ceil(h // tick_size) * tick_size + tick_size
        tpo_l = math.floor(l // tick_size) * tick_size

        zone = np.arange(tpo_l, tpo_h, tick_size)
        for price in zone:
            prev_count = price_count.get(f"{price}", 0)
            price_count[str(price)] = prev_count + 1

    return price_count


def find_70_percent_region(data_dict: dict[str, int], tick_size: float | int):
    sorted_items = sorted(data_dict.items(), key=lambda item: item[1])
    key_with_max_count = sorted_items[-1][0]
    all_data_points = []
    for price_str, count in data_dict.items():
        price = float(price_str)
        all_data_points.extend([price] * count)

    all_data_points.sort()

    lower_bound = np.percentile(all_data_points, 15)
    upper_bound = np.percentile(all_data_points, 85)

    # move lower_bound + tick_size to move the cursor to edge
    return {
        "poc": float(key_with_max_count),
        "val": lower_bound + tick_size,
        "vah": upper_bound,
    }


def fetch_yfinance_data(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str,
):
    try:
        data = yf.download(
            tickers=ticker,
            start=start_date,
            end=end_date,
            interval=interval,
            progress=False,
        )
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def convert_pandas_to_polars_ohlcv(pandas_df: pd.DataFrame) -> pl.DataFrame:
    df = pandas_df.copy()
    df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    polars_df = pl.from_pandas(df)

    return polars_df.select(
        [
            pl.col("Datetime").alias("timestamp"),
            pl.col("Open").alias("open"),
            pl.col("High").alias("high"),
            pl.col("Low").alias("low"),
            pl.col("Close").alias("close"),
            pl.col("Volume").alias("volume"),
        ]
    )
