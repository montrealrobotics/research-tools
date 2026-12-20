"""The RL plots draw the numbers they are given: the line is the aggregate at each point, the band is that point's
95% interval around it, and the aggregate bars and profiles match a direct computation."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from conftest import band, export_csv
from scipy.stats import trim_mean

import rl_plots

rng = np.random.default_rng(0)


def test_scores_from_csv_reads_each_runs_logged_values():
    scores = rng.uniform(size=(2, 3, 4))
    df = export_csv(scores, ["a", "b"])
    np.testing.assert_allclose(rl_plots.scores_from_csv(df, ["a", "b"]), scores)
    np.testing.assert_allclose(rl_plots.scores_from_csv(df, ["b"]), scores[1:])


def test_scores_from_csv_cuts_runs_to_the_shortest():
    scores = rng.uniform(size=(2, 3, 4))
    df = export_csv(scores, ["a", "b"])
    df.loc[df.index[-2]:, [c for c in df.columns if c.startswith("b - ")]] = np.nan  # b's last point is missing
    np.testing.assert_allclose(rl_plots.scores_from_csv(df, ["a", "b"]), scores[..., :3])


@pytest.mark.parametrize("task_bootstrap", [False, True])
def test_curve_line_is_the_mean_at_each_point(task_bootstrap):
    scores, x = rng.uniform(0, 100, size=(3, 16, 6)), np.arange(6) * 10
    fig, ax = plt.subplots()
    rl_plots.curve(ax, scores, x, "Ours", "C0", task_bootstrap=task_bootstrap)
    line = ax.lines[-1]
    np.testing.assert_allclose(line.get_xdata(), x)
    np.testing.assert_allclose(line.get_ydata(), scores.mean(axis=(0, 1)))
    assert line.get_label() == "Ours" and line.get_marker() == "o"


def test_curve_band_surrounds_the_line_at_each_point():
    scores, x = rng.uniform(0, 100, size=(1, 16, 8)), np.arange(8)
    scores[..., 4] += 300  # one far-off point: its band must not leak into its neighbours'
    fig, ax = plt.subplots()
    rl_plots.curve(ax, scores, x, "Ours", "C0", task_bootstrap=True)
    lower, upper = band(ax, x)
    mean = scores.mean(axis=(0, 1))
    assert np.all(lower < mean) and np.all(mean < upper)
    # a mean of resampled tasks stays within that point's own tasks
    assert np.all(lower >= scores.min(axis=(0, 1))) and np.all(upper <= scores.max(axis=(0, 1)))


def test_curve_band_is_the_95_percent_interval_of_the_task_mean():
    scores, x = rng.normal(50, 10, size=(1, 400, 3)), np.arange(3)
    fig, ax = plt.subplots()
    rl_plots.curve(ax, scores, x, "Ours", "C0", task_bootstrap=True)
    lower, upper = band(ax, x)
    half_width = 1.96 * scores.std(axis=(0, 1)) / np.sqrt(400)  # normal approximation
    np.testing.assert_allclose((upper - lower) / 2, half_width, rtol=0.1)
    np.testing.assert_allclose((upper + lower) / 2, scores.mean(axis=(0, 1)), atol=0.1 * half_width.max())


def test_curve_band_has_no_width_when_tasks_agree():
    scores = np.tile(np.array([10.0, 20.0, 90.0]), (1, 16, 1))
    fig, ax = plt.subplots()
    rl_plots.curve(ax, scores, np.arange(3), "Ours", "C0", task_bootstrap=True)
    lower, upper = band(ax, np.arange(3))
    np.testing.assert_allclose(lower, [10, 20, 90])
    np.testing.assert_allclose(upper, [10, 20, 90])


def test_aggregate_values_marks_mean_and_iqm_inside_their_intervals():
    scores = {"A": rng.uniform(size=(1, 32)), "B": rng.uniform(size=(1, 32))}
    fig = rl_plots.aggregate_values(scores, colors={"A": "C0", "B": "C1"}, task_bootstrap=True)
    expected = {"Mean": lambda s: s.mean(), "IQM": lambda s: trim_mean(s.ravel(), 0.25)}
    for ax, (name, aggregate) in zip(fig.axes, expected.items()):
        assert ax.get_title() == name
        marks = [c.get_segments()[0][0][0] for c in ax.collections]  # one vline per method, in order
        bars = [(b.get_x(), b.get_x() + b.get_width()) for b in ax.patches]
        for method, mark, (left, right) in zip(scores, marks, bars):
            assert mark == pytest.approx(aggregate(scores[method]))
            assert left < mark < right


def test_performance_profile_is_the_fraction_above_each_threshold():
    scores, tau = {"A": rng.uniform(size=(1, 32))}, np.linspace(0, 1, 11)
    fig = rl_plots.performance_profile(scores, tau, colors={"A": "C0"}, task_bootstrap=True)
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), tau)
    np.testing.assert_allclose(line.get_ydata(), [(scores["A"] > t).mean() for t in tau])


def test_probability_of_improvement_needs_two_runs():
    with pytest.raises(ValueError):
        rl_plots.probability_of_improvement({"A": np.ones((1, 4)), "B": np.zeros((1, 4))})


def test_probability_of_improvement_of_a_method_that_always_wins():
    fig = rl_plots.probability_of_improvement({"A": np.ones((3, 4)), "B": np.zeros((3, 4))})
    assert fig.axes[0].patches  # the interval bar is drawn


def test_scores_from_csv_names_a_missing_run():
    df = export_csv(rng.uniform(size=(1, 3, 4)), ["a"])
    with pytest.raises(ValueError, match="'b'"):
        rl_plots.scores_from_csv(df, ["a", "b"])


def test_final_figures_take_a_title():
    scores = {"A": rng.uniform(size=(1, 8)), "B": rng.uniform(size=(1, 8))}
    fig = rl_plots.aggregate_values(scores, task_bootstrap=True, title="Final eval")
    assert fig._suptitle.get_text() == "Final eval"
    fig = rl_plots.performance_profile(scores, np.linspace(0, 1, 5), task_bootstrap=True, title="Final eval")
    assert fig.axes[0].get_title() == "Final eval"


def test_scores_from_csv_skips_wandb_min_max_columns():
    scores = rng.uniform(size=(1, 3, 4))
    df = export_csv(scores, ["a"])
    df["a - success_rate/task_0__MIN"] = 0.0
    np.testing.assert_allclose(rl_plots.scores_from_csv(df, ["a"]), scores)


@pytest.mark.parametrize("n_methods", [1, 2, 6])
def test_aggregate_title_and_label_clear_the_panels(n_methods):
    scores = {f"m{i}": rng.uniform(size=(1, 8)) for i in range(n_methods)}
    fig = rl_plots.aggregate_values(scores, task_bootstrap=True, title="Final eval")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel = fig.axes[0]
    assert fig._suptitle.get_window_extent(renderer).y0 > panel.title.get_window_extent(renderer).y1
    ticks_bottom = min(t.get_window_extent(renderer).y0 for t in panel.get_xticklabels() if t.get_text())
    xlabel = [t for t in fig.texts if t.get_text() == "Score"][0]
    assert xlabel.get_window_extent(renderer).y1 < ticks_bottom
