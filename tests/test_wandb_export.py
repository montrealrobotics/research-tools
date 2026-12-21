"""wandb_export.wide keeps each run's logged values under '<run> - <key>', by step or by round."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wandb_export import history as fetch_history, wide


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


class FakeRun:
    """A finished W&B run whose history has `steps` rows."""
    def __init__(self, steps):
        self.id, self.state, self.summary = "abc", "finished", {"_step": steps - 1}
        self.rows = [{"_step": s, "loss": float(s)} for s in range(steps)]

    def scan_history(self, page_size):
        return self.rows


def test_history_reads_the_cache_of_a_finished_run(tmp_path):
    fetch_history(FakeRun(3), tmp_path)
    run = FakeRun(3)
    run.rows = []  # a refetch would return nothing
    assert len(fetch_history(run, tmp_path)) == 3


def test_history_refetches_a_finished_run_that_logged_past_the_cache(tmp_path):
    fetch_history(FakeRun(3), tmp_path)  # cached, then the run is resumed for one more eval
    assert list(fetch_history(FakeRun(4), tmp_path)["_step"]) == [0, 1, 2, 3]
