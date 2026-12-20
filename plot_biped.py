"""
Biped walking (SMiRL vs ICM vs reward only) from safe.csv: one row per seed, one value per 20,000 env steps.
Saves file0 (episodes with falls) and file1 (walk reward) as .svg/.png/.pdf.

    uv run python plot_biped.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from make_plots import render_plot

STEP = 20000  # env steps between two values of a row
STYLE = {"Reward + SMiRL (ours)": ("k", "-"), "Reward + ICM": ("b", "-"), "Reward": ("r", "--")}


def moving_average(values, res):
    """The mean of each window of res consecutive values (sliding)."""
    return np.convolve(values, np.ones(res) / res, mode="valid")


def add_biped_plot(ax, df, rows, label, res=5, invert=False):
    """One method: the mean over its seeds (rows of df) with seaborn's 95% band, smoothed over res values.

    :param invert: plot 1 - value (turns the episodes without falls into the episodes with them)
    """
    tables = []
    for row in rows:
        values = df.iloc[row, 1:].to_numpy(dtype=float)
        values = moving_average(1 - values if invert else values, res)[1:]  # from the 2nd window, as first plotted
        tables.append(pd.DataFrame({"Steps": STEP * np.arange(1, len(values) + 1), label: values}))
    color, linestyle = STYLE[label]
    sns.lineplot(data=pd.concat(tables, ignore_index=True), x="Steps", y=label, ax=ax, label=label, color=color,
                 linestyle=linestyle)


if __name__ == "__main__":
    df = pd.read_csv("safe.csv")

    fig, ax = plt.subplots(figsize=(20 / 3, 5))
    add_biped_plot(ax, df, [15, 16], "Reward + SMiRL (ours)", invert=True)
    add_biped_plot(ax, df, [20, 21, 22], "Reward + ICM", invert=True)
    add_biped_plot(ax, df, [11, 12], "Reward", invert=True)
    render_plot(ax, fig, "Walk task: % Episodes w/ Falls", ylabel="% Episodes w/ Falls", xlabel="Env Steps",
                outpath="file0", legend_loc="outside")

    fig, ax = plt.subplots(figsize=(20 / 3, 5))
    add_biped_plot(ax, df, [25, 26, 27], "Reward + SMiRL (ours)")
    add_biped_plot(ax, df, [37, 38, 39], "Reward + ICM")
    add_biped_plot(ax, df, [29, 30, 31], "Reward")
    ax.set_xlim(0, 2e6)
    render_plot(ax, fig, "Walk task: Walk Reward", ylabel="r_walk", xlabel="Env Steps", outpath="file1",
                legend_loc="outside")
