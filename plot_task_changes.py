"""
Template: how each task's success changed between two rounds (by default the first and the last), per method.

One row per task. Each method is a line from an open marker (first round) to a filled one (last round), averaged
over its seeds. Tasks are sorted by the first method's last round. Styled by make_plots.render_plot.

The input CSV has "<run name> - success_rate/<task>" columns (from wandb_export.py or a W&B chart export):

    uv run python wandb_export.py <entity>/<project> --ids <id> <id> <id> --keys "success_rate/*" \\
        --round --out data/success.csv
    uv run python plot_task_changes.py data/success.csv \\
        --method "Ours=<run name>,<run name>" --method "Baseline=<run name>" --out data/success_per_task
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from make_plots import get_tasks, render_plot


def task_changes(df, tasks, jobs, prefix=" - success_rate/", first=0, last=-1):
    """Each task's value (in %) at rounds first and last, averaged over the jobs (seeds). Columns: task, first, last."""
    def at(row):
        return np.mean([[df[job + prefix + task].dropna().iloc[row] for task in tasks] for job in jobs], axis=0)
    return pd.DataFrame({"task": tasks, "first": at(first) * 100, "last": at(last) * 100})


def add_task_changes(ax, changes, order, label, color, offset=0.0):
    """One method: a line per task from an open marker (first) to a filled one (last)."""
    changes = changes.set_index("task").loc[order]
    y = np.arange(len(order)) + offset
    ax.hlines(y, changes["first"], changes["last"], color=color, lw=3, alpha=0.5)
    ax.scatter(changes["first"], y, s=90, facecolor="white", edgecolor=color, lw=2, zorder=3)
    ax.scatter(changes["last"], y, s=90, color=color, edgecolor="white", lw=1, zorder=3, label=label)


def plot_task_changes(df, methods, title, prefix=" - success_rate/", first=0, last=-1, outpath=None, show=True):
    """
    Plot each task's change between rounds first and last, one row per task, and save it with render_plot.

    :param methods: [(label, jobs, color)]; color None takes the next seaborn color
    :return: the first and last value of each task, per method
    """
    tasks = get_tasks(df, prefix)
    tables = {label: task_changes(df, tasks, jobs, prefix, first, last) for label, jobs, _ in methods}
    order = list(tables[methods[0][0]].sort_values("last", ascending=False)["task"])

    fig, ax = plt.subplots(figsize=(8, 9))
    offsets = np.linspace(-0.18, 0.18, len(methods)) if len(methods) > 1 else [0.0]  # a task's rows stay together
    for i, ((label, _, color), offset) in enumerate(zip(methods, offsets)):
        color = color or sns.color_palette()[i]
        add_task_changes(ax, tables[label], order, label, color, offset)

    ax.set_yticks(np.arange(len(order)), order)
    ax.set_xlim(-3, 103)
    ax.set_ylim(len(order) + 1.2, -0.7)  # first task at the top, room for the legend below the last
    render_plot(ax, fig, title, ylabel="", xlabel="Success (%): open = first, filled = last", outpath=outpath,
                show=show, sci_x=False, legend_loc="lower right")
    return pd.concat({label: t.set_index("task") for label, t in tables.items()}, axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv")
    parser.add_argument("--method", action="append", required=True, help='"label=run name,run name,..."; repeatable')
    parser.add_argument("--prefix", default=" - success_rate/")
    parser.add_argument("--first", type=int, default=0, help="round to start from")
    parser.add_argument("--last", type=int, default=-1, help="round to end at")
    parser.add_argument("--title", default="Success per task")
    parser.add_argument("--out", default=None, help="path without extension (default data/<title>)")
    parser.add_argument("--no_show", action="store_true")
    args = parser.parse_args()

    methods = [(label, runs.split(","), None) for label, runs in (m.split("=", 1) for m in args.method)]
    table = plot_task_changes(pd.read_csv(args.csv), methods, args.title, args.prefix, args.first, args.last,
                              args.out, show=not args.no_show)
    print(table.round(1).to_string())
