"""
The house style (rlplot's: open axes, a light grid under the data, a frameless legend) and line plots of a W&B chart
export ("Step", then "<run name> - <key>" columns; see wandb_export.py).

    df = pd.read_csv("data/sac.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    jobs = get_jobs(df, " - charts/episodic_return")                      # the runs (seeds) in the export
    add_plot(ax, df, " - charts/episodic_return", "SAC", jobs, color="#386cb0")
    render_plot(ax, fig, "SAC on Humanoid", ylabel="Return", outpath="data/sac_humanoid")

add_plot draws the mean over the jobs with seaborn's 95% band. For sparse metrics (a success rate per round), use
res=1, global_key="Step", dropna=True. For rliable's aggregates over tasks, use rl_plots.py.
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rlplot.plot_utils import _annotate_and_decorate_axis

sns.set_theme(style="white", font_scale=1.2)


def get_jobs(df, key):
    """The run names with a '<run><key>' column (W&B's '<run><key>__MIN' and __MAX columns don't end in key)."""
    return [c[:-len(key)] for c in df.columns if c.endswith(key)]


def get_tasks(df, prefix=" - success_rate/"):
    """The task names in the '<run><prefix><task>' columns, in natural order (task_2 before task_10), leaving out
    W&B's __MIN/__MAX columns."""
    tasks = {c.split(prefix, 1)[1] for c in df.columns if prefix in c and "__M" not in c}
    return sorted(tasks, key=lambda t: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", t)])


def window_means(values, res):
    """The means of consecutive windows of res values; a partial last window is dropped."""
    values = np.asarray(values, dtype=float)
    n = len(values) // res * res
    return values[:n].reshape(-1, res).mean(axis=1)


def get_data_frame(df, key, jobs, res=10, global_key=None, key_suffix=" - global_step", dropna=False):
    """
    Every job's (step, value) rows for one key, averaged over windows of res rows: the long table that sns.lineplot
    averages over jobs. A job's steps are its own step column, job + key_suffix, or global_key if given.

    :param dropna: keep only the rows where the job logged the key, at their logged steps (sparse metrics, or jobs of
                   different lengths in one CSV). Without it every row is kept and gaps take the previous value; row i
                   of a job is at step i * (its last step / last row), and each window is drawn at the jobs' mean
                   step, so seaborn averages the jobs there.
    """
    def steps_of(job):
        return df[global_key or job + key_suffix]

    if dropna:
        tables = []
        for job in jobs:
            logged = pd.DataFrame({0: steps_of(job), 1: df[job + key]}).dropna()
            tables.append(pd.DataFrame({0: window_means(logged[0], res), 1: window_means(logged[1], res)}))
        return pd.concat(tables, ignore_index=True)

    rows = np.arange(len(df))
    last_steps = [steps_of(job).ffill().iloc[-1] for job in jobs]
    steps = np.mean([window_means(rows * last / rows[-1], res) for last in last_steps], axis=0)
    return pd.concat([pd.DataFrame({0: steps, 1: window_means(df[job + key].ffill().bfill(), res)}) for job in jobs],
                     ignore_index=True)


def add_plot(ax, df, key, label, jobs, color, res=10, lw=3, linestyle="-", marker=None, global_key=None,
             key_suffix=" - global_step", dropna=False):
    """
    One method: the mean of its jobs (seeds) for one key, with seaborn's 95% band, as faint as rlplot's.

    :param marker: a marker on each point, for sparse metrics, e.g. "o"
    The other parameters are get_data_frame's.
    """
    data = get_data_frame(df, key, jobs, res, global_key, key_suffix, dropna).rename(columns={0: "Steps", 1: label})
    sns.lineplot(data=data, x="Steps", y=label, ax=ax, label=label, color=color, linewidth=lw, linestyle=linestyle,
                 marker=marker, markeredgecolor="white", err_kws={"alpha": 0.1})


def render_plot(ax, fig, title, ylabel="Return", xlabel="Steps", outpath=None, show=True, sci_x=True,
                legend_loc="best"):
    """
    Finish a figure in the house style and save it as .svg, .png and .pdf.

    :param title: the figure's title; also its file name, data/<title>, unless outpath is given
    :param outpath: the path to save to, without the extension
    :param show: plt.show() before saving
    :param sci_x: scientific notation on the x axis (off for small counts, e.g. rounds)
    :param legend_loc: where the legend goes, or "outside" for beside the plot (always, with more than 4 entries)
    """
    if sci_x:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 3))
    _annotate_and_decorate_axis(ax, xlabel=xlabel, ylabel=ylabel, labelsize=18, ticklabelsize=14, legend=False)
    flush_axes(ax)
    ax.set_title(title, fontsize=20)
    if legend_loc == "outside" or len(ax.get_legend_handles_labels()[0]) > 4:
        legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, handlelength=1.5, fontsize=16)
        fig.canvas.draw()  # widen the figure by the legend, so the plot keeps its size
        fig.set_figwidth(fig.get_figwidth() + legend.get_window_extent().width / fig.dpi)
    else:
        ax.legend(loc=legend_loc, frameon=False, handlelength=1.5, fontsize=16)
    fig.tight_layout(pad=0.5)
    if show:
        plt.show()
    if outpath is None:
        outpath = "data/" + title.replace(" ", "_").replace(".", "").replace("/", "_")
    save(fig, outpath)


def flush_axes(ax):
    """Undo rlplot's offset axes, so the grid meets them, and draw the grid under the data."""
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", 0))
    ax.set_axisbelow(True)


def save(fig, outpath):
    """Save fig as outpath.svg, .png and .pdf (outpath without the extension)."""
    for ext in ("svg", "png", "pdf"):
        fig.savefig(f"{outpath}.{ext}", bbox_inches="tight")
