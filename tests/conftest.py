import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def band(ax, x):
    """The lower and upper edge of the first fill_between band on ax, at each x."""
    vertices = ax.collections[0].get_paths()[0].vertices
    return np.array([[vertices[np.isclose(vertices[:, 0], xi), 1].min() for xi in x],
                     [vertices[np.isclose(vertices[:, 0], xi), 1].max() for xi in x]])


def export_csv(scores, runs, prefix=" - success_rate/"):
    """A wandb_export.py-style table from (runs, tasks, points) scores, with empty rows between the logs, as W&B
    writes when other keys are logged at other steps."""
    n_runs, n_tasks, n_points = scores.shape
    table = {"Step": np.arange(2 * n_points)}
    for r, run in enumerate(runs):
        for t in range(n_tasks):
            column = np.full(2 * n_points, np.nan)
            column[::2] = scores[r, t]
            table[f"{run}{prefix}task_{t}"] = column
    return pd.DataFrame(table)
