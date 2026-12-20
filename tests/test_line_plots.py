"""make_plots' line plots of a W&B export: the right runs, window means, each job at its own steps, and a drawn line
that is the mean over the jobs."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_plots import add_plot, get_data_frame, get_jobs, window_means

KEY = " - charts/return"


def dense_export(values, last_steps):
    """A chart export with one '<job> - charts/return' and '<job> - global_step' column per job."""
    rows = len(values[0])
    table = {"Step": np.arange(rows)}
    for j, (job_values, last) in enumerate(zip(values, last_steps)):
        table[f"run{j}{KEY}"] = job_values
        table[f"run{j} - global_step"] = np.linspace(0, last, rows)
    return pd.DataFrame(table)


def test_get_jobs_takes_each_run_once():
    df = pd.DataFrame({f"a{KEY}": [1], f"a{KEY}__MIN": [1], f"a{KEY}/task_0": [1], f"b{KEY}": [1], "c - other": [1]})
    assert get_jobs(df, KEY) == ["a", "b"]


def test_window_means_drops_the_partial_window():
    np.testing.assert_allclose(window_means([1, 2, 3, 4, 5, 6, 7], 3), [2, 5])
    np.testing.assert_allclose(window_means([1, 2, 3], 1), [1, 2, 3])


def test_get_data_frame_draws_each_window_at_the_jobs_mean_step():
    df = dense_export([np.arange(20.0), np.arange(20.0)], last_steps=[1900, 3800])  # 100 and 200 steps a row
    data = get_data_frame(df, KEY, ["run0", "run1"], res=5)
    np.testing.assert_allclose(data[1], [2, 7, 12, 17] * 2)
    np.testing.assert_allclose(data[0], [300, 1050, 1800, 2550] * 2)


def test_get_data_frame_fills_gaps_from_the_previous_value():
    values = np.array([np.nan, 1, np.nan, 3, 4, np.nan])
    df = dense_export([values], last_steps=[5])
    np.testing.assert_allclose(get_data_frame(df, KEY, ["run0"], res=1)[1], [1, 1, 1, 3, 4, 4])


def test_get_data_frame_dropna_keeps_only_logged_rows_at_their_steps():
    df = pd.DataFrame({"Step": [0, 10, 20, 30], f"a{KEY}": [0.5, np.nan, 0.7, np.nan]})
    data = get_data_frame(df, KEY, ["a"], res=1, global_key="Step", dropna=True)
    np.testing.assert_allclose(data.to_numpy(), [[0, 0.5], [20, 0.7]])


def test_add_plot_line_is_the_mean_over_jobs():
    values = [np.arange(10.0), np.arange(10.0) + 4]
    df = dense_export(values, last_steps=[9, 10])  # seeds that end on different steps are still averaged
    fig, ax = plt.subplots()
    add_plot(ax, df, KEY, "Ours", ["run0", "run1"], color="#386cb0", res=1, linestyle="--")
    line = ax.lines[0]
    np.testing.assert_allclose(line.get_ydata(), np.arange(10.0) + 2)
    assert line.get_linestyle() == "--" and line.get_label() == "Ours"
