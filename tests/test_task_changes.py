"""plot_task_changes draws each task's first and last value, averaged over seeds, on that task's row."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from conftest import export_csv

from make_plots import get_tasks
from plot_task_changes import plot_task_changes, task_changes

rng = np.random.default_rng(0)


def test_get_tasks_in_natural_order():
    df = pd.DataFrame(columns=["a - success_rate/task_10", "a - success_rate/task_2", "a - success_rate"])
    assert get_tasks(df) == ["task_2", "task_10"]


def test_task_changes_averages_seeds():
    scores = rng.uniform(size=(2, 3, 5))
    df = export_csv(scores, ["s0", "s1"])
    table = task_changes(df, get_tasks(df), ["s0", "s1"])
    np.testing.assert_allclose(table["first"], scores[..., 0].mean(axis=0) * 100)
    np.testing.assert_allclose(table["last"], scores[..., -1].mean(axis=0) * 100)


def test_each_row_shows_its_tasks_values(tmp_path):
    ours, base = rng.uniform(size=(2, 5, 4)), rng.uniform(size=(1, 5, 4))
    df = pd.concat([export_csv(ours, ["s0", "s1"]), export_csv(base, ["b"]).drop(columns="Step")], axis=1)
    table = plot_task_changes(df, [("Ours", ["s0", "s1"], "C0"), ("Base", ["b"], "C1")], "t",
                              outpath=str(tmp_path / "t"), show=False)
    ax = plt.gcf().axes[0]
    order = [t.get_text() for t in ax.get_yticklabels()]
    assert order == list(table[("Ours", "last")].sort_values(ascending=False).index)  # best task on top
    # scatters, in drawing order: Ours first, Ours last, Base first, Base last
    for k, (method, when) in enumerate([("Ours", "first"), ("Ours", "last"), ("Base", "first"), ("Base", "last")]):
        xy = ax.collections[1 + 3 * (k // 2) + k % 2].get_offsets()  # each method: hlines, then two scatters
        np.testing.assert_allclose(xy[:, 0], table[(method, when)].loc[order])
        np.testing.assert_allclose(np.round(xy[:, 1]), np.arange(len(order)))  # its own task's row
