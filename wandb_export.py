"""
W&B runs to a local CSV in the format of W&B's chart export (the data/*.csv files here):
a "Step" column, then "<run name> - <key>" columns, one per run and key, and "<run name> - global_step" (the run's
own step, W&B's _step). Rows are the steps at which any of the runs logged one of the keys; a run's column is empty
where it didn't. Read it with make_plots (get_jobs(df, " - <key>"), add_plot(..., global_key="Step", dropna=True)),
rl_plots.scores_from_csv or plot_task_changes.

    uv run python wandb_export.py <entity>/<project> --ids <id> <id> --keys success_rate "success_rate/*" \\
        --round --out data/success.csv
    uv run python wandb_export.py <entity>/<project> --group <group> --keys loss --out data/loss.csv

--round numbers the rows by the n-th time each run logged the first key (0, 1, 2, ...) instead of by step, so runs
that log on different step scales (e.g. one collection round every 4,000 vs 50,000 steps) line up by round.

Each run's full history is cached in <out dir>/wandb_cache/<run id>.csv, refreshed while the run is running or has
logged past the cache;
--refresh fetches again. The W&B key comes from WANDB_API_KEY or ~/.netrc.
"""
import argparse
import fnmatch
import re
from pathlib import Path

import pandas as pd
import wandb


def fetch_runs(project, ids=(), groups=(), name=None):
    """The runs with these ids, in these groups, or whose name matches the regex name; each once."""
    api = wandb.Api(timeout=120)
    runs = [api.run(f"{project}/{run_id}") for run_id in ids]
    for group in groups:
        runs += list(api.runs(project, filters={"group": group}))
    if name is not None:
        runs += [run for run in api.runs(project) if re.search(name, run.name)]
    return list({run.id: run for run in runs}.values())


def history(run, cache_dir, refresh=False):
    """A run's every logged row, cached on disk. Refetched while the run is running, or once it has logged past the
    cache (a finished run resumed later, e.g. for one more eval)."""
    path = Path(cache_dir) / f"{run.id}.csv"
    if path.exists() and not refresh and run.state != "running":
        cached = pd.read_csv(path)
        if cached["_step"].max() >= run.summary.get("_step", -1):
            return cached
    rows = pd.DataFrame(list(run.scan_history(page_size=2000)))
    rows = rows.sort_values("_step").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)
    return rows


def wide(runs, histories, keys, by_round=False):
    """The chart-export table: Step, then '<run name> - <key>' and '<run name> - global_step' for each run."""
    names = [run.name for run in runs]
    if len(set(names)) < len(names):
        shared = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"runs share a name, so their columns would mix: {shared}")
    tables = []
    for run, rows in zip(runs, histories):
        run_keys = [c for pattern in keys for c in rows.columns if fnmatch.fnmatchcase(c, pattern)]
        marker = run_keys[:1] if by_round else run_keys  # by round: the rows where the first key was logged
        logged = rows[rows[marker].notna().any(axis=1)]
        steps = range(len(logged)) if by_round else logged["_step"].to_numpy()
        table = pd.DataFrame({f"{run.name} - {k}": logged[k].to_numpy() for k in run_keys},
                             index=pd.Index(steps, name="Step"))
        table[f"{run.name} - global_step"] = logged["_step"].to_numpy()
        tables.append(table)
    return pd.concat(tables, axis=1).sort_index().reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("project", help="entity/project")
    parser.add_argument("--ids", nargs="*", default=[], help="run ids")
    parser.add_argument("--group", action="append", default=[], help="every run of this group, repeatable")
    parser.add_argument("--name", default=None, help="every run whose name matches this regex")
    parser.add_argument("--keys", nargs="+", required=True, help="logged keys; shell-style patterns allowed")
    parser.add_argument("--round", action="store_true", help="index rows by round (n-th log of the first key)")
    parser.add_argument("--out", required=True, help="CSV path")
    parser.add_argument("--refresh", action="store_true", help="fetch the histories again")
    args = parser.parse_args()

    runs = fetch_runs(args.project, args.ids, args.group, args.name)
    cache = Path(args.out).parent / "wandb_cache"
    histories = [history(run, cache, args.refresh) for run in runs]
    for run, rows in zip(runs, histories):
        print(f"{run.id} {run.name}: {run.state}, step {run.summary.get('_step')}, {len(rows)} rows")
    table = wide(runs, histories, args.keys, args.round)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"{len(table)} rows, {table.shape[1]} columns: {args.out}")
