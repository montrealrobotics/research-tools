"""
RL plots built on rlplot (github.com/mantle2048/rlplot): rliable's aggregate metrics with stratified-bootstrap 95%
confidence intervals, drawn in rlplot's style.

Scores are one array per method, of shape (runs, tasks) at one point of training or (runs, tasks, points) over it:

    scores = {"Ours": scores_from_csv(df, ours_runs), "Baseline": scores_from_csv(df, baseline_runs)}
    final = {method: s[..., -1] for method, s in scores.items()}   # (runs, tasks) at the last point

    curve(ax, scores["Ours"], x, "Ours", color)        an aggregate over training, with its band
    aggregate_values(final)                            Mean, IQM, ... of each method, with intervals
    performance_profile(final, tau)                    fraction of runs x tasks above each score
    probability_of_improvement(final)                  P(X > Y) for each pair of methods
    save(fig, "data/name")                             .svg, .png and .pdf

With one run per method the runs give no spread: pass task_bootstrap=True to resample tasks too
(probability_of_improvement can't, so it needs several runs per method).
"""
import contextlib
import io
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from rlplot import library as rly
from rlplot import metrics, plot_utils

from make_plots import flush_axes, get_tasks, save  # save is part of this module's interface

AGGREGATES = {"Mean": metrics.aggregate_mean, "IQM": metrics.aggregate_iqm, "Median": metrics.aggregate_median,
              "Optimality gap": metrics.aggregate_optimality_gap}
REPS = 5000


def scores_from_csv(df, jobs, prefix=" - success_rate/", tasks=None):
    """(runs, tasks, points) from a wandb_export.py CSV: each run's logged values of '<run><prefix><task>'.
    Runs are cut to the shortest run's length."""
    tasks = tasks or get_tasks(df, prefix)
    missing = [job for job in jobs if not tasks or any(job + prefix + task not in df for task in tasks)]
    if missing:
        raise ValueError(f"no '<run>{prefix}<task>' columns for {missing}")
    runs = [[df[job + prefix + task].dropna().to_numpy() for task in tasks] for job in jobs]
    points = min(len(values) for run in runs for values in run)
    return np.array([[values[:points] for values in run] for run in runs])


def _per_point(aggregate):
    return lambda scores: np.array([aggregate(scores[..., i]) for i in range(scores.shape[-1])])


@contextlib.contextmanager
def _quiet():
    """rlplot prints a banner for each plot, with its own defaults rather than our labels."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def curve(ax, scores, x, label, color, aggregate="Mean", task_bootstrap=False, marker="o"):
    """One method's aggregate score over training (runs, tasks, points) at x, with its 95% band. No smoothing."""
    point, interval = rly.get_interval_estimates({label: scores}, _per_point(AGGREGATES[aggregate]), reps=REPS,
                                                 task_bootstrap=task_bootstrap)
    with _quiet():
        plot_utils.plot_metric_curve(x, point, interval, algorithms=[label], colors={label: color}, ax=ax)
    ax.lines[-1].set(marker=marker, markersize=7, markeredgecolor="white")


def aggregate_values(scores, aggregates=("Mean", "IQM"), colors=None, task_bootstrap=False, xlabel="Score",
                     title=None):
    """Each method's aggregates of (runs, tasks) scores, as intervals with the point estimate marked."""
    point, interval = rly.get_interval_estimates(
        scores, lambda s: np.array([AGGREGATES[a](s) for a in aggregates]), reps=REPS, task_bootstrap=task_bootstrap)
    with _quiet():
        fig, axes = plot_utils.plot_metric_value(point, interval, metric_names=list(aggregates),
                                                 algorithms=list(scores), colors=colors, xlabel=xlabel, max_ticks=3,
                                                 subfigure_width=4.5, row_height=0.9,
                                                 xlabel_y_coordinate=0.11 - 0.83 / (0.9 * len(scores)))
    axes = np.atleast_1d(axes)
    for ax in axes:
        flush_axes(ax)
    if title:  # 0.45 in above the axes, clear of the metric names, however many methods there are
        fig.suptitle(title, fontsize=20, y=axes[0].get_position().y1 + 0.45 / fig.get_figheight(), va="bottom")
    return fig


def performance_profile(scores, tau, colors=None, task_bootstrap=False, xlabel=r"Score ($\tau$)",
                        ylabel=r"Fraction of runs x tasks $> \tau$", title=None):
    """The fraction of runs x tasks whose (runs, tasks) score is above each threshold in tau."""
    profiles, intervals = rly.create_performance_profile(scores, tau, reps=REPS, task_bootstrap=task_bootstrap)
    fig, ax = plt.subplots(figsize=(7, 5))
    with _quiet():
        plot_utils.plot_performance_profiles(profiles, tau, performance_profile_cis=intervals, colors=colors, ax=ax,
                                             xlabel=xlabel, ylabel=ylabel, alpha=0.1)
    flush_axes(ax)
    if ax.get_legend():  # beside the plot: the bands fill the axes
        ax.get_legend().set_loc("center left")
        ax.get_legend().set_bbox_to_anchor((1.02, 0.5))
    if title:
        ax.set_title(title, fontsize=20)
    return fig


def probability_of_improvement(scores, colors=None):
    """P(X > Y) on a random task, for each pair of methods, from their (runs, tasks) scores. Its interval resamples
    runs only, so each method needs several runs."""
    if min(len(s) for s in scores.values()) < 2:
        raise ValueError("probability_of_improvement needs at least 2 runs per method")
    pairs = {f"{x},{y}": (scores[x], scores[y]) for x, y in combinations(scores, 2)}
    point, interval = rly.get_interval_estimates(pairs, metrics.probability_of_improvement, reps=REPS)
    with _quiet():
        fig, _ = plot_utils.plot_probability_of_improvement(point, interval, colors=colors)
    return fig
