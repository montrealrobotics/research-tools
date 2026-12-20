"""render_plot's finish: a grid that covers the plot area under the data, axes on its edges, a legend off the data,
and the three files."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import rl_plots
from make_plots import render_plot


def curves(n_methods=2):
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(0)
    for i in range(n_methods):
        rl_plots.curve(ax, rng.uniform(20 + 10 * i, 60 + 10 * i, size=(1, 16, 6)), np.arange(6), f"M{i}", f"C{i}",
                       task_bootstrap=True)
    ax.set_ylim(0, 100)
    return fig, ax


def test_grid_covers_the_plot_under_the_data(tmp_path):
    fig, ax = curves()
    render_plot(ax, fig, "t", outpath=str(tmp_path / "t"), show=False, sci_x=False)
    gridlines = ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines()
    assert gridlines and all(g.get_visible() for g in gridlines)
    assert ax.get_axisbelow() is True
    for side in ("left", "bottom"):  # no gap between the axes and the grid
        assert ax.spines[side].get_position() == ("outward", 0)
    for side in ("top", "right"):
        assert not ax.spines[side].get_visible()


@pytest.mark.parametrize("n_methods", [2, 6])
def test_legend_does_not_cover_the_data(tmp_path, n_methods):
    fig, ax = curves(n_methods)
    render_plot(ax, fig, "t", outpath=str(tmp_path / "t"), show=False, sci_x=False, legend_loc="upper left")
    fig.canvas.draw()
    legend = ax.get_legend().get_window_extent()
    assert len(ax.get_legend().get_texts()) == n_methods
    for line in ax.lines:
        points = ax.transData.transform(line.get_xydata())
        assert not any(legend.contains(*p) for p in points), line.get_label()


def test_saves_svg_png_and_pdf(tmp_path):
    fig, ax = curves()
    render_plot(ax, fig, "t", outpath=str(tmp_path / "t"), show=False)
    for ext in ("svg", "png", "pdf"):
        assert (tmp_path / f"t.{ext}").stat().st_size > 0


def test_legend_outside_goes_beside_the_plot(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="a")
    render_plot(ax, fig, "t", outpath=str(tmp_path / "t"), show=False, legend_loc="outside")
    fig.canvas.draw()
    assert ax.get_legend().get_window_extent().x0 > ax.get_window_extent().x1
