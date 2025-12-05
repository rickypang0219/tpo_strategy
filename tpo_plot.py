import math
import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf


def fetch_yfinance_data(ticker: str, start_date: str, end_date: str, interval: str):
    try:
        data = yf.download(
            tickers=ticker,
            start=start_date,
            end=end_date,
            interval=interval,
            progress=False,
        )
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        if data.empty:
            return None

        data = data.reset_index()

        # Timezone handling
        if data["Datetime"].dt.tz is None:
            data["Datetime"] = data["Datetime"].dt.tz_localize("UTC")
        data["Datetime"] = data["Datetime"].dt.tz_convert("US/Eastern")

        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def convert_pandas_to_polars_ohlcv(pandas_df: pd.DataFrame) -> pl.DataFrame:
    df = pandas_df.copy()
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


def blocking_process(df: pl.DataFrame, tick_size: int | float):
    price_count = dict()
    for row in df.iter_rows(named=True):
        h = row["high"]
        l = row["low"]

        # Calculate TPO High/Low for the block
        tpo_h = math.ceil(h // tick_size) * tick_size + tick_size
        tpo_l = math.floor(l // tick_size) * tick_size

        # Create zone
        zone = np.arange(tpo_l, tpo_h, tick_size)
        for price in zone:
            # Round to prevent floating point key issues
            price_key = str(round(price, 4))
            prev_count = price_count.get(price_key, 0)
            price_count[price_key] = prev_count + 1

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

    # Return per original logic
    return {
        "poc": float(key_with_max_count),
        "val": lower_bound + tick_size,
        "vah": upper_bound,
    }


def plot_composite_chart(
    df: pl.DataFrame, tpo_dict: dict, tick_size: float, ticker: str, stats: tuple
):
    poc, vah, val = stats

    prices = sorted([float(k) for k in tpo_dict.keys()])
    counts = [tpo_dict[str(p)] for p in prices]

    fig = plt.figure(figsize=(16, 9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1], wspace=0.02)

    ax_chart = plt.subplot(gs[0])

    df_pd = df.to_pandas()
    df_pd["x_idx"] = range(len(df_pd))

    width = 0.6
    up = df_pd[df_pd["close"] >= df_pd["open"]]
    down = df_pd[df_pd["close"] < df_pd["open"]]

    ax_chart.bar(
        up["x_idx"],
        up["close"] - up["open"],
        width,
        bottom=up["open"],
        color="#089981",
        alpha=0.9,
    )
    ax_chart.bar(
        up["x_idx"],
        up["high"] - up["close"],
        0.04,
        bottom=up["close"],
        color="#089981",
        alpha=0.9,
    )
    ax_chart.bar(
        up["x_idx"],
        up["low"] - up["open"],
        0.04,
        bottom=up["open"],
        color="#089981",
        alpha=0.9,
    )

    ax_chart.bar(
        down["x_idx"],
        down["open"] - down["close"],
        width,
        bottom=down["close"],
        color="#f23645",
        alpha=0.9,
    )
    ax_chart.bar(
        down["x_idx"],
        down["high"] - down["open"],
        0.04,
        bottom=down["open"],
        color="#f23645",
        alpha=0.9,
    )
    ax_chart.bar(
        down["x_idx"],
        down["low"] - down["close"],
        0.04,
        bottom=down["close"],
        color="#f23645",
        alpha=0.9,
    )

    ax_chart.axhline(poc, color="#ff9800", linewidth=2, label="POC")
    ax_chart.axhline(vah, color="#2962ff", linestyle="--", linewidth=1.5, label="VAH")
    ax_chart.axhline(val, color="#2962ff", linestyle="--", linewidth=1.5, label="VAL")

    time_labels = df_pd["timestamp"].dt.strftime("%H:%M")
    ax_chart.set_xticks(df_pd["x_idx"][::4])  # Sparsity adjustment
    ax_chart.set_xticklabels(time_labels[::4], rotation=45)

    y_min, y_max = ax_chart.get_ylim()
    y_ticks = np.arange(
        math.floor(y_min), math.ceil(y_max) + tick_size, tick_size * 2
    )  # Adjust tick density
    ax_chart.set_yticks(y_ticks)
    ax_chart.grid(True, axis="y", linestyle=":", alpha=0.3)
    ax_chart.legend(loc="upper left")
    ax_chart.set_title(f"{ticker} | Price Action (30m)", fontsize=12, fontweight="bold")
    ax_chart.set_ylabel("Price")

    ax_tpo = plt.subplot(gs[1], sharey=ax_chart)

    bar_colors = []
    for p in prices:
        if val <= p <= vah:  # Check inclusive range
            bar_colors.append("#2962ff")  # Inside Value Area
        else:
            bar_colors.append("#cfd8dc")  # Outside Value Area

    ax_tpo.barh(
        prices,
        counts,
        height=tick_size * 0.9,
        align="edge",
        color=bar_colors,
        alpha=0.8,
    )

    # Plot Levels on Profile
    ax_tpo.axhline(poc, color="#ff9800", linewidth=2)
    ax_tpo.axhline(vah, color="#2962ff", linestyle="--", linewidth=1.5)
    ax_tpo.axhline(val, color="#2962ff", linestyle="--", linewidth=1.5)

    # Formatting Profile
    plt.setp(ax_tpo.get_yticklabels(), visible=False)
    ax_tpo.set_xlabel("TPO Count")
    ax_tpo.set_title("Profile", fontsize=12, fontweight="bold")
    ax_tpo.grid(True, axis="y", linestyle=":", alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    TARGET_TICKER = "NVDA"
    TICK_SIZE = 0.5

    start_dt = "2025-12-03"
    end_dt = "2025-12-04"

    print(f"Fetching data for {TARGET_TICKER}...")
    raw_data = fetch_yfinance_data(TARGET_TICKER, start_dt, end_dt, "30m")

    if raw_data is not None and not raw_data.empty:
        last_date = raw_data["Datetime"].dt.date.max()
        daily_data = raw_data[raw_data["Datetime"].dt.date == last_date].copy()

        print(f"Processing Profile for Date: {last_date}")

        pl_data = convert_pandas_to_polars_ohlcv(daily_data)

        tpo_profile = blocking_process(pl_data, TICK_SIZE)

        print(tpo_profile)
        stats_dict = find_70_percent_region(tpo_profile, TICK_SIZE)

        stats_tuple = (stats_dict["poc"], stats_dict["vah"], stats_dict["val"])

        print(f"POC: {stats_dict['poc']}")
        print(f"VAH: {stats_dict['vah']:.2f}")
        print(f"VAL: {stats_dict['val']:.2f}")

        plot_composite_chart(
            pl_data, tpo_profile, TICK_SIZE, TARGET_TICKER, stats_tuple
        )

    else:
        print("No data available.")
