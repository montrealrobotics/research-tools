"""wandb_export.wide keeps each run's logged values under '<run> - <key>', by step or by round."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wandb_export import wide


def history():
    """Collection every 3 steps, a training loss every step."""
    return pd.DataFrame({"_step": np.arange(9), "loss": np.arange(9) * 0.1,
                         "success_rate": [0.1, np.nan, np.nan, 0.2, np.nan, np.nan, 0.3, np.nan, np.nan],
                         "success_rate/a": [0.0, np.nan, np.nan, 0.5, np.nan, np.nan, 1.0, np.nan, np.nan]})


def test_by_step_keeps_the_steps_each_key_was_logged():
    table = wide([SimpleNamespace(name="r")], [history()], ["success_rate*"])
    assert list(table["Step"]) == [0, 3, 6]
    assert list(table["r - success_rate/a"]) == [0.0, 0.5, 1.0]
    assert "r - loss" not in table


def test_by_round_indexes_each_runs_nth_log():
    other = history().assign(_step=lambda h: h["_step"] * 100)  # the same rounds at other steps
    table = wide([SimpleNamespace(name="r"), SimpleNamespace(name="s")], [history(), other], ["success_rate"],
                 by_round=True)
    assert list(table["Step"]) == [0, 1, 2]
    assert list(table["r - success_rate"]) == list(table["s - success_rate"]) == [0.1, 0.2, 0.3]
    assert list(table["s - global_step"]) == [0, 300, 600]


def test_wide_refuses_runs_with_the_same_name():
    run = SimpleNamespace(name="r", id="1")
    rows = pd.DataFrame({"_step": [0], "loss": [1.0]})
    with pytest.raises(ValueError, match="share a name"):
        wide([run, SimpleNamespace(name="r", id="2")], [rows, rows], ["loss"])
