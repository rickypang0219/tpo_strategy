import math
import matplotlib.pyplot as plt
from scipy import stats
import polars as pl
import numpy as np
import seaborn as sns
from multiprocessing import Pool


def find_70_percent_region(
    data_dict: dict[str, int],
    tick_size: float | int,
) -> dict[str, float]:
    sorted_items = sorted(data_dict.items(), key=lambda item: (item[1], item[0]))

    if not sorted_items:
        raise ValueError("data_dict cannot be empty.")
    all_counts_are_equal = sorted_items[0][1] == sorted_items[-1][1]

    if all_counts_are_equal:
        middle_index = math.floor(len(sorted_items) / 2)
        key_with_max_count = sorted_items[middle_index][0]
    else:
        key_with_max_count = sorted_items[-1][0]
    all_data_points = []
    for price_str, count in data_dict.items():
        price = float(price_str)
        all_data_points.extend([price] * count)

    all_data_points.sort()
    lower_bound = np.percentile(all_data_points, 15)
    upper_bound = np.percentile(all_data_points, 85)

    return {
        "poc": float(key_with_max_count),
        "val": float(lower_bound + tick_size),
        "vah": float(upper_bound),
    }


def build_tpo_df(df: pl.DataFrame, tick_size: int | float) -> pl.DataFrame:
    tpo_df_list = []
    for _date, sub_df in df.group_by(pl.col("timestamp").dt.truncate("1d")):
        daily_tpo = dict()
        for row in sub_df.iter_rows(named=True):
            h = row["high"]
            l = row["low"]
            time = row["timestamp"]

            tpo_h = math.ceil(h // tick_size) * tick_size + tick_size
            tpo_l = math.floor(l // tick_size) * tick_size

            zone = np.arange(tpo_l, tpo_h, tick_size)
            for price in zone:
                prev_count = daily_tpo.get(f"{price}", 0)
                daily_tpo[str(price)] = prev_count + 1

            tpo_df_list.append(
                pl.DataFrame(
                    {
                        "timestamp": time,
                        **find_70_percent_region(daily_tpo, tick_size),
                    }
                )
            )

    tpo_df = pl.concat(tpo_df_list)
    return df.join(tpo_df, how="left", on="timestamp")


def calculate_stats_from_histogram(
    count_map: dict[int, int], tick_size: float
) -> dict[str, float]:
    """
    Calculates POC, VAL, and VAH using histogram data (counts)
    instead of raw data points to save memory.
    """
    sorted_ticks = sorted(count_map.keys())

    if not sorted_ticks:
        raise ValueError("Data cannot be empty.")

    counts = np.array([count_map[t] for t in sorted_ticks])
    total_count = np.sum(counts)
    cumsum = np.cumsum(counts)

    idx_15 = np.searchsorted(cumsum, 0.15 * total_count)
    idx_85 = np.searchsorted(cumsum, 0.85 * total_count)

    idx_15 = min(idx_15, len(sorted_ticks) - 1)
    idx_85 = min(idx_85, len(sorted_ticks) - 1)

    val_price = sorted_ticks[idx_15] * tick_size
    vah_price = sorted_ticks[idx_85] * tick_size

    max_count = np.max(counts)

    if np.all(counts == max_count):
        # All counts equal -> Middle index
        mid_idx = len(sorted_ticks) // 2
        poc_tick = sorted_ticks[mid_idx]
    else:
        candidates = [t for t, c in zip(sorted_ticks, counts) if c == max_count]
        poc_tick = candidates[-1]

    return {
        "poc": float(poc_tick * tick_size),
        "val": float(val_price + tick_size),  # Matching your original offset logic
        "vah": float(vah_price),
    }


def build_tpo_df_optimized(df: pl.DataFrame, tick_size: float) -> pl.DataFrame:
    results = []

    df = df.sort("timestamp")

    for _date, sub_df in df.group_by(
        pl.col("timestamp").dt.truncate("1d"), maintain_order=True
    ):
        daily_tpo: dict[int, int] = {}

        for row in sub_df.iter_rows(named=True):
            h = row["high"]
            l = row["low"]
            ts = row["timestamp"]
            tpo_h_int = math.ceil(h / tick_size)
            tpo_l_int = math.floor(l / tick_size)

            for tick_int in range(tpo_l_int, tpo_h_int + 1):
                daily_tpo[tick_int] = daily_tpo.get(tick_int, 0) + 1

            stats = calculate_stats_from_histogram(daily_tpo, tick_size)
            stats["timestamp"] = ts

            results.append(stats)

    tpo_df = pl.from_dicts(results)

    return df.join(tpo_df, on="timestamp", how="left")


def z_score_strategy_refine(
    df: pl.DataFrame,
    window_size: int,
    thres: float,
) -> pl.DataFrame:
    df = df.sort("timestamp")

    df = df.with_columns(
        ((pl.col("high") + pl.col("low")) / 2).alias("mid"),
    )

    df = df.with_columns(
        (pl.col("mid") - pl.col("poc").shift(1)).alias("diff_price"),
    )

    df = df.with_columns(
        pl.col("vah").shift(1).rolling_mean(window_size).alias("rolling_mean_vah"),
        pl.col("val").shift(1).rolling_mean(window_size).alias("rolling_mean_val"),
        pl.col("diff_price").rolling_mean(window_size).alias("rolling_mean_diff"),
        pl.col("diff_price").rolling_std(window_size).alias("rolling_sd_diff"),
    )

    z_score = np.divide(
        df["diff_price"].to_numpy() - df["rolling_mean_diff"].to_numpy(),
        df["rolling_sd_diff"].to_numpy(),
    )
    z_score = np.nan_to_num(z_score, nan=0.0, posinf=0.0, neginf=0.0)

    rolling_vah = df["rolling_mean_vah"].to_numpy()
    rolling_val = df["rolling_mean_val"].to_numpy()

    prev_rolling_vah = df["rolling_mean_vah"].shift(1).fill_null(0).to_numpy()
    prev_rolling_val = df["rolling_mean_val"].shift(1).fill_null(0).to_numpy()

    mid_prices = df["mid"].to_numpy()

    positions = np.zeros(len(df), dtype=int)

    for i in range(1, len(df)):
        if (mid_prices[i] < prev_rolling_val[i]) and (z_score[i] > thres):
            positions[i] = 1

        elif mid_prices[i] > prev_rolling_vah[i] and (z_score[i] < -thres):
            positions[i] = -1

        elif (positions[i - 1] == 1 and (mid_prices[i - 1] > rolling_vah[i])) or (
            positions[i - 1] == -1 and (mid_prices[i - 1] < rolling_val[i])
        ):
            positions[i] = 0
        else:
            positions[i] = positions[i - 1]

    return df.with_columns(pl.Series(name="position", values=positions))


def compute_pnls(df: pl.DataFrame, t_cost: float) -> pl.DataFrame:
    df = df.sort("timestamp")
    df = df.with_columns(
        pl.col("close").pct_change().fill_null(0).alias("price_chg_pnl"),
        (abs(pl.col("position") - pl.col("position").shift(1)) * t_cost)
        .fill_nan(0.06 / 100)
        .alias("t_cost"),
    )

    return df.with_columns(
        (
            pl.col("position").shift(1) * pl.col("price_chg_pnl")
            - abs(pl.col("t_cost"))
        ).alias("pnl")
    )


def compute_sharpe(df: pl.DataFrame, trading_days: int) -> float:
    df = (
        df.group_by(pl.col("timestamp").dt.truncate("1d"))
        .agg(pl.col("pnl").sum().alias("daily_pnl"))
        .sort("timestamp")
    )
    pnl = df["daily_pnl"].fill_null(0).to_numpy()
    mean = pnl.mean()
    sd = pnl.std(ddof=1)

    if sd != 0 and len(pnl) != 0:
        return np.sqrt(trading_days) * mean / sd
    return 0


def plot_pnl(df: pl.DataFrame) -> None:
    df = df.sort("timestamp")
    df = df.with_columns(
        pl.col("open").pct_change().fill_null(0).cum_sum().alias("buy&hold"),
        pl.col("pnl").fill_nan(0).cum_sum().alias("cum_pnl"),
    )
    plt.title("Cummulative Pnl vs Time")
    plt.xlabel("Timestamp")
    plt.ylabel("Cummulative Pnl %")
    plt.plot(df["timestamp"], df["cum_pnl"], label="strategy")
    plt.plot(df["timestamp"], df["buy&hold"], label="buy&hold")
    plt.legend()
    plt.show()


def plot_position(df: pl.DataFrame) -> None:
    df = df.sort("timestamp")
    plt.plot(df["timestamp"], df["position"])
    plt.legend()
    plt.show()


def plot_daily_pnl_dist(df: pl.DataFrame) -> None:
    df = (
        df.group_by(pl.col("timestamp").dt.truncate("1d"))
        .agg(pl.col("pnl").sum().alias("daily_pnl"))
        .sort("timestamp")
    )
    pnl_array = df["daily_pnl"].fill_null(0).to_numpy()
    mean_pnl = pnl_array.mean()

    plt.figure(figsize=(10, 6))
    plt.hist(
        pnl_array, bins=10, density=False, alpha=0.7, color="skyblue", edgecolor="black"
    )

    plt.axvline(
        x=mean_pnl,
        color="red",
        linestyle="dashed",
        linewidth=2,
        label=f"Mean PnL: {mean_pnl:.4f}",
    )

    plt.title("Pnl Histogram Plot")
    plt.xlabel("PnL Value")
    plt.ylabel("Frequency (Count)")
    plt.legend()
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)

    plt.show()


def test_pnl_hypothesis(df: pl.DataFrame, alpha: float = 0.05) -> None:
    """
    Performs a one-tailed t-test to determine if the mean PnL is greater than zero.

    Args:
        pnl_array: A NumPy array containing the PnL values (daily, hourly, etc.).
        alpha: The significance level (default 0.05 for 95% confidence).
    """

    df = (
        df.group_by(pl.col("timestamp").dt.truncate("1d"))
        .agg(pl.col("pnl").sum().alias("daily_pnl"))
        .sort("timestamp")
    )
    pnl_array = df["daily_pnl"].fill_null(0).to_numpy()

    hypothesized_mean = 0.0

    t_statistic, p_value = stats.ttest_1samp(
        a=pnl_array, popmean=hypothesized_mean, alternative="greater"
    )

    mean_pnl = np.mean(pnl_array)

    print(f"Mean PnL of the sample: {mean_pnl:.4f}")
    print(f"T-statistic: {t_statistic:.4f}")
    print(f"P-value: {p_value:.4f}")
    print(f"Significance Level (alpha): {alpha}")
    print("-" * 30)

    if p_value < alpha:
        print("Result: REJECT the Null Hypothesis ($H_0$)")
        print(
            f"Conclusion: We have sufficient evidence to say that the true mean PnL is likely greater than zero (p < {alpha})."
        )
    else:
        print("Result: FAIL TO REJECT the Null Hypothesis ($H_0$)")
        print(
            f"Conclusion: We do not have enough evidence to prove the mean PnL is positive (p >= {alpha}). The strategy might be due to luck."
        )


class StrategyOptimizer:
    def __init__(self, parquet_path: str, tick_size: float, commission_rate: float):
        self.parquet_path = parquet_path
        self.tick_size = tick_size
        self.commission_rate = commission_rate
        self.base_df = self._load_base_data()

    def _load_base_data(self) -> pl.DataFrame:
        """Loads and pre-processes the initial DataFrame."""
        df = pl.read_parquet(self.parquet_path)
        df = df.with_columns(pl.col("timestamp").dt.cast_time_unit("us"))
        return df

    def _compute_sharpe_with_params(
        self, params: tuple[int, float]
    ) -> tuple[tuple[int, float], float]:
        """Helper method to run the strategy for a single param pair and return the Sharpe Ratio."""
        window_size, multiplier = params

        try:
            tpo_df = build_tpo_df_optimized(self.base_df, self.tick_size)
            position_df = z_score_strategy_refine(tpo_df, window_size, multiplier)
            pnl_df = compute_pnls(position_df, self.commission_rate)

            sharpe_value = compute_sharpe(pnl_df, 365)

        except Exception as e:
            print(f"Error for params {params}: {e}")
            sharpe_value = np.nan

        return params, sharpe_value

    def optimize_params_and_plot_heatmap(
        self, rolling_windows: np.ndarray, multipliers: np.ndarray
    ) -> None:
        xy_pairs = [(xi, yi) for yi in multipliers for xi in rolling_windows]

        # Use multiprocessing Pool to speed up calculations
        with Pool() as pool:
            results = pool.map(self._compute_sharpe_with_params, xy_pairs)

        z_values = [item for _, item in results]

        z = np.array(z_values).reshape(len(multipliers), len(rolling_windows))

        rolling_windows_expanded = np.append(
            rolling_windows,
            rolling_windows[-1] + (rolling_windows[-1] - rolling_windows[-2]),
        )
        multipliers_expanded = np.append(
            multipliers, multipliers[-1] + (multipliers[-1] - multipliers[-2])
        )
        rolling_windows_expanded = np.array(rolling_windows_expanded).flatten()
        multipliers_expanded = np.array(multipliers_expanded).flatten()

        xticklabels = [f"{x:.0f}" for x in rolling_windows]
        yticklabels = [f"{y:.1f}" for y in multipliers]

        plt.figure(figsize=(10, 8))
        ax = sns.heatmap(
            z,
            annot=True,
            fmt=".2f",
            cmap="coolwarm_r",
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            vmin=-2,
            vmax=3.5,
            center=1,
            annot_kws={"size": 5},
        )
        ax.set_xlabel("Rolling Windows")
        ax.set_ylabel("Multipliers (Thresholds)")
        ax.set_title("Heatmap of Sharpe Ratios for Params Set")
        plt.show()


if __name__ == "__main__":
    from datetime import datetime

    windows_to_test = np.arange(5, 55, 5)
    multipliers_to_test = np.arange(0.1, 3.1, 0.1)

    optimizer = StrategyOptimizer(
        parquet_path="btc_30mins.parquet",
        tick_size=100,
        commission_rate=0.06 / 100,
    )

    optimizer.optimize_params_and_plot_heatmap(
        rolling_windows=windows_to_test, multipliers=multipliers_to_test
    )

    df = (
        pl.read_parquet("btc_30mins.parquet")
        .with_columns(pl.col("timestamp").dt.cast_time_unit("us"))
        .filter(pl.col("timestamp") >= pl.lit(datetime(2025, 1, 1)))
    )

    tpo_df = build_tpo_df_optimized(df, 100)
    del df
    position_df = z_score_strategy_refine(tpo_df, 18, 2.3)
    del tpo_df
    pnl_df = compute_pnls(position_df, 0.06 / 100)
    del position_df

    sharpe = compute_sharpe(pnl_df, 365)
    print("Sharpe Ratio", sharpe)
    test_pnl_hypothesis(pnl_df)
    plot_pnl(pnl_df)
    plot_daily_pnl_dist(pnl_df)
