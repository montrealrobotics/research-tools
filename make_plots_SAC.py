"""
Six estimates of the start-state value V(s0) over SAC's training, one figure per environment, from the W&B exports
data/<title>.csv; saved as data/<title>.svg/.png/.pdf.

    uv run python make_plots_SAC.py
"""
import matplotlib.pyplot as plt
import pandas as pd

from make_plots import add_plot, get_jobs, render_plot

TITLES = ["SAC_on_ALE_SpaceInvaders", "SAC_on_LunarLander", "SAC_on_Humanoid-v4"]
CURVES = [  # (logged key, label, color, line style)
    (" - charts/replay_best_returns", r"$V^{ \hat{\pi}^{*} }(s_0)$ (replay)", "#E15759", "--"),
    (" - charts/episodic_return", r"$V^{ \hat{\pi}^{\theta} }(s_0)$ (avg)", "#666666", "-"),
    (" - charts/avg_top_returns_global", r"$V^{ \hat{\pi}^{*}_{ D_{\infty} } }(s_0)$ (best)", "#A0CBE8", "-"),
    (" - charts/avg_top_returns_local", r"$V^{ \hat{\pi}^{*}_{D} }(s_0)$ (recent)", "#C36FC3", "-"),
    (" - charts/replay_top_k_returns_stochastic", r"$V^{ \hat{\pi}^{*} }(s_0)$ (top replay)", "#651275", ":"),
    (" - charts/deterministic_returns", r"$V^{ \hat{\pi}^{\theta} }(s_0)$ (deterministic)", "#f0027f", "--"),
]

if __name__ == "__main__":
    for title in TITLES:
        df = pd.read_csv(f"data/{title}.csv")
        jobs = get_jobs(df, " - charts/global_optimality_gap")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key, label, color, linestyle in CURVES:
            add_plot(ax, df, key, label, jobs, color, linestyle=linestyle)
        render_plot(ax, fig, title.replace("_", " "))
