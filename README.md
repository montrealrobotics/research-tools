# Research Tools

The lab's common plotting library, so every results plot shares one data pipeline and one style:

| Module | What it does |
|---|---|
| `wandb_export.py` | W&B runs to a CSV in the format of W&B's chart export |
| `rl_plots.py` | rliable's aggregates with stratified-bootstrap 95% intervals, on [rlplot](https://github.com/mantle2048/rlplot) |
| `make_plots.py` | the house style (`render_plot`) and line plots of an export (`add_plot`) |
| `plot_task_changes.py` | each task's change between two rounds, per method |

`plot_biped.py` and `make_plots_SAC.py` are worked examples. Requires [uv](https://docs.astral.sh/uv/): `uv sync`,
then `uv run python <script>`. From another project: `uv run --project ~/playground/research-tools python ...`
(research-tools is not an installed package: add it to `sys.path`).

## 1. From W&B to a CSV

```bash
uv run python wandb_export.py <entity>/<project> --ids <run id> <run id> --keys success_rate "success_rate/*" \
    --round --out data/success.csv
```

The CSV has a "Step" column, then "<run name> - <key>" columns. `--round` indexes the rows by the n-th log of the first
key, so runs that log on different step scales line up. Each run's full history is cached beside the CSV
(`wandb_cache/`); the key comes from `WANDB_API_KEY` or `~/.netrc`. Keep the CSV beside the report so the plot can be
remade.

## 2. RL plots (`rl_plots.py`)

Scores are one array per method, (runs, tasks) or (runs, tasks, points); `scores_from_csv(df, runs)` reads them from
the export.

| Function | Plot |
|---|---|
| `curve(ax, scores, x, label, color)` | an aggregate (Mean, IQM, ...) over training with its band, unsmoothed |
| `aggregate_values(scores)` | Mean and IQM of each method, as intervals |
| `performance_profile(scores, tau)` | the fraction of runs x tasks above each score |
| `probability_of_improvement(scores)` | P(X > Y) for each pair of methods (needs 2+ runs per method) |
| `save(fig, path)` | .svg, .png and .pdf |

With one run per method, pass `task_bootstrap=True` so the intervals resample tasks. A band is the 95% interval of
the aggregate at that point, not a standard deviation: with few, varied tasks it is wide and can be uneven.

## 3. Style and line plots (`make_plots.py`)

```python
df = pd.read_csv("data/sac.csv")
fig, ax = plt.subplots(figsize=(8, 5))
jobs = get_jobs(df, " - charts/episodic_return")            # the runs (seeds) in the export
add_plot(ax, df, " - charts/episodic_return", "SAC", jobs, color="#386cb0")
render_plot(ax, fig, "SAC on Humanoid", ylabel="Return", outpath="data/sac_humanoid")
```

`render_plot` finishes any single-axis figure in rlplot's style (open axes, a light grid under the data, a frameless
legend; `legend_loc="outside"` puts the legend beside the plot, as it does with more than 4 entries) and saves it.
`add_plot` draws the mean over a method's runs with seaborn's 95% band. For sparse metrics (a success rate per round)
use `res=1, global_key="Step", dropna=True`: too few points to smooth.

## 4. Per-task changes (`plot_task_changes.py`)

One row per task: a line from an open marker (first round) to a filled one (last round), per method, averaged over its
seeds.

```bash
uv run python plot_task_changes.py data/success.csv --method "Ours=<run name>,<run name>" \
    --method "Baseline=<run name>" --title "Success per task" --out data/success_per_task
```

From Python: `plot_task_changes(df, [(label, runs, color), ...], title, outpath=...)`.

## Tests

`uv run pytest tests` checks that the plots draw the data they are given: lines are the aggregate at each point, bands
are that point's 95% interval, bars and profiles match a direct computation, line plots place each run at its own
steps, per-task rows show their own task, the grid covers the plot under the data, and legends stay off the data.

## Examples

### Biped walking (`plot_biped.py`): SMiRL vs ICM

From `safe.csv` (one row per seed, one value per 20,000 env steps). Saves `file0` and `file1`.

| Label | Description |
|-------|-------------|
| **Reward + SMiRL (ours)** | Task reward combined with SMiRL intrinsic motivation (entropy minimisation over observed states) |
| **Reward + ICM** | Task reward combined with the Intrinsic Curiosity Module |
| **Reward** | Task reward only (vanilla RL baseline) |

Lower is better: SMiRL quickly stabilises the agent and eliminates falls, while ICM and the reward-only baseline keep
falling.

![Walk task: % Episodes w/ Falls](file0.png)

Higher is better: SMiRL reaches near-perfect walk reward early and keeps it; ICM plateaus much lower.

![Walk task: Walk Reward](file1.png)

### SAC return analysis (`make_plots_SAC.py`)

Six estimates of the start-state value over SAC's training, from the W&B exports `data/<title>.csv`.

| Label | Description |
|-------|-------------|
| **V(s₀) (avg)** | Mean episodic return of the current policy |
| **V(s₀) (deterministic)** | Return of the deterministic (greedy) policy |
| **V(s₀) (best)** | Best return seen across all replay data globally |
| **V(s₀) (recent)** | Best return seen in the most recent replay buffer |
| **V(s₀) (replay)** | Average return over all replay buffer episodes |
| **V(s₀) (top replay)** | Average return over the top-k replay buffer episodes |

![SAC on Humanoid-v4](data/SAC_on_Humanoid-v4.png)
