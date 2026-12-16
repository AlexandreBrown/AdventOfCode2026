"""Summarize a completed Day 12 benchmark and refresh the project report."""

import argparse
from collections import Counter
import csv
from fcntl import flock, LOCK_EX
from html import escape
import json
from pathlib import Path
import re
from shutil import copy2
from subprocess import check_output

from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from benchmark import CURRICULUM_METHODS, MAZES, METHODS, ROLLOUTS, ROOT
from benchmark_train import REFERENCES
from inspect_recursive_policy import PolicyInspection


LABELS = dict(zip(METHODS, (
    "Recursive options",
    "Tabular Q-learning", "DQN", "PPO", "Neural doorway HRL", "Forward–Backward",
), strict=True))
ANCHORS = dict(zip(METHODS, (
    "best", "tabular", "dqn", "ppo", "doorway", "fb",
), strict=True))
COLORS = dict(zip(METHODS, (
    "#087559", "#4b6476", "#245d91", "#ac4657", "#3d8791", "#5f7043",
), strict=True))
LABELS.update({"dqn-curriculum": "DQN with curriculum", "ppo-curriculum": "PPO with curriculum"})
ANCHORS.update({method: method for method in CURRICULUM_METHODS})
COLORS.update({"dqn-curriculum": "#c06a00", "ppo-curriculum": "#007685"})
FB_METHODS = {
    ("entrance", "global"): "fb-entrance-global",
    ("entrance", "regional"): "fb-entrance-regional",
    ("coverage", "global"): "fb-coverage-global",
    ("coverage", "regional"): "fb-coverage-regional",
}
LABELS.update(zip(FB_METHODS.values(), (
    "FB · global z", "FB · regional z",
    "FB coverage · global z", "FB coverage · regional z",
), strict=True))
FB_RESULT_LABELS = dict(zip(FB_METHODS.values(), (
    "West starts · global z", "West starts · regional z",
    "Mixed starts · global z", "Mixed starts · regional z",
), strict=True))
COLORS.update(zip(FB_METHODS.values(), ("#79630e", "#8b5aa1", "#1a723f", "#147ea0"), strict=True))
ALL_METHODS = (*METHODS, *FB_METHODS.values(), *CURRICULUM_METHODS)
SIDE = dict(zip((w for _, _, w in MAZES), ("25", "125", "5⁸", "5¹⁰", "19⁸", "19¹⁰"), strict=True))
rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c6d5e1",
    "axes.labelcolor": "#263f53", "axes.titlecolor": "#172b40", "axes.titleweight": "bold",
    "text.color": "#172b40", "xtick.color": "#50677d", "ytick.color": "#50677d",
    "grid.color": "#c3d4df", "font.size": 10,
})
TIMES = (0, 1, 5, 10, 15)
WALL_CLOCK = "elapsed_s"
TRAINING_TIME = "End-to-end training time"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint_time(row, trace, started):
    if row.get("checkpoint_elapsed_s"):
        return float(row["checkpoint_elapsed_s"])
    if started is not None:
        return max(0.0, trace.stat().st_mtime - started)
    return None


def _evaluation_fields(row, width):
    fields = {key: int(row[key]) if row.get(key) not in ("", None) else None
              for key in ("cycle_start", "cycle_length", "simulated_actions")}
    fields["eval_budget"] = int(row.get("eval_budget") or 2 * REFERENCES[width])
    column = row.get("furthest_column")
    fields["eastward_progress_pct"] = 100 * int(column) / (width - 1) if column is not None else None
    return fields


def _read_runs(root):
    runs = []
    for job in _read(root / "manifest.json")["jobs"]:
        method, width, seed = (job[key] for key in ("method", "width", "seed"))
        folder = root / job.get("run_dir", f"{method}/{width}/{seed}")
        state_path = folder / "state.json"
        state = _read(state_path) if state_path.exists() else {}
        status = state.get("status", "pending")
        wall_s = state.get("wall_s")
        started = state_path.stat().st_mtime - wall_s if wall_s is not None else None
        rows = []
        if (folder / "checkpoints.csv").exists():
            with (folder / "checkpoints.csv").open(encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    trace = folder / row["checkpoint"] / "trace.json"
                    rows.append({
                        "s": int(row["checkpoint_s"]), "actual_s": float(row["train_s"]),
                        WALL_CLOCK: _checkpoint_time(row, trace, started),
                        "steps": int(row["train_steps"]),
                        "moves": int(row["eval_steps"]) if row["reached_exit"] == "True" else None,
                        "column": int(row["furthest_column"]),
                        "eval_steps": int(row["eval_steps"]),
                        "eval_return": float(row["eval_return"]),
                        "wall_hits": int(row["wall_hits"]),
                        "training_stage": row["training_stage"],
                        "train_return": float(row["mean_train_return"]) if row["mean_train_return"] else None,
                        "loss": float(row["train_loss"]) if row["train_loss"] else None,
                        "eval_stop": row["eval_stop"],
                        **_evaluation_fields(row, width),
                        "trace": trace,
                    })
        elif method == "recursive" and status == "complete":
            policy_path = folder / "policy.json"
            policy = _read(policy_path) if policy_path.exists() else {}
            evaluation_path = folder / "recursive-evaluation.json"
            evaluation = _read(evaluation_path) if evaluation_path.exists() else {}
            moves = policy.get("moves")
            if evaluation:
                moves = evaluation["eval_steps"] if evaluation["reached_exit"] else None
            elapsed = policy.get("train_seconds")
            rows = [{
                "s": elapsed, "actual_s": elapsed, WALL_CLOCK: wall_s,
                "steps": policy.get("primitive_experiences"),
                "moves": moves, "column": evaluation.get("furthest_column", width - 1 if moves is not None else None),
                "eval_steps": evaluation.get("eval_steps", moves),
                "eval_return": evaluation.get("eval_return", -moves if moves is not None else None),
                "wall_hits": evaluation.get("wall_hits", 0 if moves is not None else None),
                "training_stage": "recursive model",
                "train_return": None, "loss": None,
                "eval_stop": evaluation.get("eval_stop", "exit" if moves is not None else "no crossing"),
                **_evaluation_fields(evaluation or {"furthest_column": width - 1 if moves is not None else None}, width),
                "trace": policy_path if moves is not None else None,
            }]
        runs.append(job | {"status": status, "rows": rows})
    return runs


def _fb_runs(root):
    runs = []
    for maze, depth, seed, starts in _read(root / "manifest.json")["jobs"]:
        name = f"{maze}-{depth}-{starts}-{seed}"
        folder = root / name
        log = next(path for suffix in ("-retry", "-extra", "")
                   if (path := root / f"{name}{suffix}.log").exists())
        began = float(check_output(["stat", "-c", "%W", str(log)], text=True).strip())
        policies = {"global": [], "regional": []}
        with (folder / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                width = int(row["width"])
                second = int(row["checkpoint_s"])
                weights = folder / f"checkpoint-{second}s.pt"
                policies[row["inference"]].append({
                    "s": second, "actual_s": float(row["train_s"]),
                    WALL_CLOCK: weights.stat().st_mtime - began,
                    "steps": int(row["steps"]),
                    "moves": int(row["eval_steps"]) if row["reached_exit"] == "True" else None,
                    "column": int(row["furthest_column"]),
                    "eval_steps": int(row["eval_steps"]), "eval_return": float(row["eval_return"]),
                    "wall_hits": int(row["wall_hits"]), "training_stage": starts,
                    "train_return": None, "loss": float(row["loss"]), "eval_stop": row["eval_stop"],
                    **_evaluation_fields(row, width), "trace": None, "weights": weights,
                })
        for inference, rows in policies.items():
            runs.append({"maze": maze, "expansions": depth, "seed": seed, "width": width,
                         "method": FB_METHODS[starts, inference], "inference": inference,
                         "device": "cpu", "status": "complete", "rows": rows})
    return runs


def _fb_trace(run, row):
    import torch

    from curriculum import MazeStage
    from greedy_evaluation import greedy_episode
    from train_regional_fb import ColumnFB

    torch.set_num_threads(1)
    env = MazeStage(run["maze"], run["expansions"]).build_env("cpu", None)
    model = ColumnFB(env.nb_levels, mask_walls=True)
    saved = torch.load(row["weights"], weights_only=True, map_location="cpu")
    model.network.load_state_dict(saved["model"])
    model.task.copy_(saved["global_task"])

    def choose(env, obs):
        state = model.get_state(env, obs)
        if run["inference"] == "global":
            return model.get_action(state)
        band = int(state["column"]) // saved["band_width"]
        return model.get_q_values(state, saved["regional_tasks"][band]).argmax()

    episode = greedy_episode(env, choose, row["eval_budget"])
    expected = (row["column"], row["eval_steps"], row["moves"] is not None)
    actual = tuple(episode.result[key] for key in ("furthest_column", "eval_steps", "reached_exit"))
    if actual != expected:
        raise ValueError(f"FB trace differs from stored evaluation for {row['weights']}")
    return episode.progress_trace()


def _trace(run, row):
    if "weights" in row:
        return _fb_trace(run, row)
    if run["method"] == "recursive":
        return _reference_trace(row["trace"])
    return _read(row["trace"])


def _at(run, seconds, clock="s"):
    eligible = [row for row in run["rows"] if row[clock] is not None and row[clock] <= seconds]
    return max(eligible, key=lambda row: row[clock]) if eligible else None


def _score(row, width):
    if row is None or row["moves"] is None:
        return 0.0
    return float(np.clip(2 - row["moves"] / REFERENCES[width], 0, 1))


def _iqm(values):
    values = np.sort(values, axis=-1)
    count = values.shape[-1]
    ranks = np.arange(count)
    weights = np.minimum(ranks + 1, count * .75) - np.maximum(ranks, count * .25)
    return np.average(values, axis=-1, weights=np.maximum(0, weights))


def _pool(runs, method, width=None):
    return [r for r in runs if r["method"] == method and (width is None or r["width"] == width)]


def _curve(group, seconds, metric):
    records = []
    for t in seconds:
        rows = [(r, _at(r, t, WALL_CLOCK)) for r in group]
        if not rows or any(row is None and r["status"] != "complete" for r, row in rows):
            records.append(np.nan)
        elif metric == "success":
            records.append(np.mean([bool(row and row["moves"] is not None) for _, row in rows]))
        else:
            records.append(_iqm([_score(row, r["width"]) for r, row in rows]))
    return records


def _wall_events(group, limit):
    return sorted({0, limit, *(row[WALL_CLOCK] for run in group for row in run["rows"]
                              if row[WALL_CLOCK] is not None and row[WALL_CLOCK] < limit)})


def _compare(runs, output):
    figure = Figure(figsize=(11, 5.1), layout="constrained")
    detail, axis = figure.subplots(1, 2, width_ratios=(1, 2.6), sharey=True)
    rng = np.random.default_rng(42)
    maze_count = len(MAZES)
    for method in (item for item in ALL_METHODS if _pool(runs, item)):
        group = _pool(runs, method)
        times = _wall_events(group, 900)
        if method == "recursive":
            early = _wall_events(group, 8)
            detail.step(early, _curve(group, early, "score"), where="post",
                        color=COLORS[method], lw=2)
        axis.plot(np.asarray(times) / 60, _curve(group, times, "score"),
                  label=LABELS[method], color=COLORS[method],
                  linestyle="--" if method in CURRICULUM_METHODS else "-",
                  lw=2, drawstyle="steps-post")
        if len(group) == maze_count * 5 and set(r["status"] for r in group) == {"complete"} and method != "recursive":
            lows, highs = [], []
            index = rng.integers(0, 5, size=(300, maze_count, 5))
            for seconds in times:
                scores = np.array([[_score(_at(r, seconds, WALL_CLOCK), width) for r in group if r["width"] == width]
                                   for _, _, width in MAZES])
                samples = scores[np.arange(maze_count)[None, :, None], index].reshape(300, maze_count * 5)
                low, high = np.quantile(_iqm(samples), (.025, .975))
                lows.append(low)
                highs.append(high)
            axis.fill_between(np.asarray(times) / 60, lows, highs, color=COLORS[method], alpha=.10, step="post")
    figure.suptitle("Time to a usable maze policy", fontsize=16, weight="bold")
    detail.set(title="Recursive options · all six mazes", xlabel=f"{TRAINING_TIME} (s)",
               ylabel="Normalized score (IQM)", xlim=(0, 8), ylim=(0, 1.025),
               xticks=[0, 2, 4, 6, 8], yticks=np.linspace(0, 1, 6))
    axis.set(title="All methods · all six mazes", xlabel=f"{TRAINING_TIME} (min)", xlim=(0, 15))
    axis.set_xticks(TIMES)
    for panel in (axis, detail):
        panel.grid(alpha=.5, axis="y")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=3, loc="outside lower center")
    figure.savefig(output / "benchmark-iqm.png", dpi=150)


def _reference_trace(path):
    policy = _read(path)
    room_size = 5 if policy["map"] == "sample" else 19
    inspector = PolicyInspection(policy, room_size)
    moves = policy["moves"]
    samples = {int(x) for x in np.geomspace(1, moves, 550)}
    samples.update(moves * index // 700 for index in range(1, 701))
    xs = sorted(x for x in samples if x)
    cols = [inspector.step(x)["to"][1] for x in xs]
    return [[0, 0], *zip(xs, np.maximum.accumulate(cols).tolist(), strict=True)]


def _best(group):
    rows = [(run, row) for run in group for row in run["rows"]
            if row["column"] is not None and row["s"] > 0]
    if not rows:
        return None
    return max(rows, key=lambda item: (
        item[1]["moves"] is not None, -(item[1]["moves"] or 0), item[1]["column"], -item[1]["actual_s"],
    ))


def _move_axis(axis, last):
    if last <= 500:
        axis.set_xlim(0, max(10, last) * 1.05)
        axis.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        return
    max_power = int(np.log10(max(last, 10)))
    interval = max(1, (max_power + 2) // 4)
    ticks = [0, *(10**i for i in range(1, max_power + 1, interval))]
    if last >= 10 * ticks[-1]:
        ticks.append(last)
    axis.set_xscale("symlog", linthresh=10)
    axis.set(xlim=(0, max(10, last) * 1.12), xticks=ticks)
    axis.set_xticklabels([_compact_number(n) for n in ticks])


def _compact_number(number):
    for scale, suffix in ((10**12, "T"), (10**9, "B"), (10**6, "M"), (10**3, "k")):
        if number >= scale:
            return f"{number / scale:,.0f}{suffix}"
    return str(number)


def _by_maze(runs, output, metric):
    rows = len(MAZES) // 2
    figure = Figure(figsize=(11, 7.8 if rows > 1 else 4.2), layout="constrained")
    axes = figure.subplots(rows, 2, sharey=True, sharex=metric != "best").flat
    titles = {"best": "Eastward progress of the best checkpoints",
              "success": "Exit success by maze",
              "score": "Normalized greedy score by maze"}
    figure.suptitle(titles[metric], fontsize=16)
    for axis, (_, _, width) in zip(axes, MAZES, strict=True):
        last = 0
        for method in (item for item in ALL_METHODS if _pool(runs, item)):
            group = _pool(runs, method, width)
            label = LABELS[method]
            if metric == "best":
                chosen = _best(group)
                if chosen is None:
                    continue
                run, row = chosen
                x, columns = zip(*_trace(run, row), strict=True)
                last = max(last, x[-1])
                axis.plot(x, np.asarray(columns) / (width - 1), color=COLORS[method],
                          label=label, lw=1.4, drawstyle="steps-post",
                          linestyle="--" if method in CURRICULUM_METHODS else "-")
                axis.scatter([x[-1]], [columns[-1] / (width - 1)], color=COLORS[method], s=12)
            else:
                times = _wall_events(group, 900)
                axis.plot(np.asarray(times)/60, _curve(group, times, metric), color=COLORS[method],
                          label=label, drawstyle="steps-post",
                          linestyle="--" if method in CURRICULUM_METHODS else "-")
        axis.set(title=f"{SIDE[width]} × {SIDE[width]}", ylim=(0, 1.03),
                 yticks=[0, .25, .5, .75, 1])
        axis.grid(alpha=.20)
        if metric in ("success", "best"):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        if metric == "best":
            _move_axis(axis, last)
        else:
            axis.set(xlim=(0, 15), xticks=[0, 5, 10, 15])
    for axis in figure.axes[-2:]:
        axis.set_xlabel("Single-cell moves" if metric == "best" else f"{TRAINING_TIME} (min)")
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    figure.supylabel({"best": "Eastward progress", "success": "Seeds reaching the exit",
                     "score": "Normalized score (IQM)"}[metric])
    figure.savefig(output / f"benchmark-{metric}.png", dpi=150)


def _fb_progress(runs, output):
    figure = Figure(figsize=(10.5, 4.2), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for axis, width in zip(axes, (25, 125), strict=True):
        for (_, inference), method in FB_METHODS.items():
            progress = {}
            for run in _pool(runs, method, width):
                for row in run["rows"]:
                    second = row["s"]
                    progress[second] = max(progress.get(second, 0), row["eastward_progress_pct"])
            seconds = sorted(progress)
            axis.plot([s / 60 for s in seconds], [progress[s] for s in seconds],
                      color=COLORS[method], label=LABELS[method],
                      linestyle="--" if inference == "regional" else "-", marker=".", markersize=4)
        axis.set(title=f"{width} × {width} maze", xlim=(0, 45), ylim=(0, 100),
                 xticks=[0, 15, 30, 45], xlabel="Training time (min)")
        axis.yaxis.set_major_formatter(PercentFormatter(100))
        axis.grid(alpha=.25)
    axes[0].set_ylabel("Best eastward progress across seeds")
    figure.suptitle("FB over the full 45-minute training budget", fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.savefig(output / "benchmark-fb-progress.png", dpi=150)


def _largest_prefix(runs, output):
    figure = Figure(figsize=(10.5, 4.5), layout="constrained")
    axis = figure.subplots()
    width = 19**10
    last = 0
    for method in ALL_METHODS:
        if method == "recursive":
            continue
        selected = _best(_pool(runs, method, width))
        if selected is None:
            continue
        run, row = selected
        x, cols = zip(*_trace(run, row), strict=True)
        pct = 100 * np.asarray(cols) / (width - 1)
        last = max(last, x[-1])
        axis.step(x, pct, where="post", color=COLORS[method], label=LABELS[method],
                  linestyle="--" if method in CURRICULUM_METHODS else "-", lw=1.6)
        axis.scatter(x[-1], pct[-1], color=COLORS[method], s=20, zorder=3)
    axis.set(title="Cell-by-cell evaluation on the 19¹⁰ × 19¹⁰ maze",
             xlabel="Single-cell moves", ylabel="Eastward progress",
             ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    _move_axis(axis, last)
    axis.grid(axis="y", alpha=.5)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(output / "benchmark-largest-prefix.png", dpi=150)


def _curriculum(runs, output, base):
    figure = Figure(figsize=(10, 7.6), layout="constrained")
    axes = figure.subplots(3, 2, sharex=True, sharey=True).flat
    comparisons = (
        (base, "From scratch", "#214a80", "-"),
        (f"{base}-curriculum", "With curriculum", "#a44812", "--"),
    )
    for axis, (_, _, width) in zip(axes, MAZES, strict=True):
        for method, name, color, style in comparisons:
            group = _pool(runs, method, width)
            times = _wall_events(group, 3000)
            axis.plot(np.asarray(times) / 60, _curve(group, times, "success"),
                      label=name, color=color, linestyle=style, linewidth=2, drawstyle="steps-post")
        axis.set(title=f"{SIDE[width]} × {SIDE[width]}", xlim=(0, 50), ylim=(0, 1.03),
                 xticks=[0, 15, 30, 45], yticks=[0, .25, .5, .75, 1])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.20)
    figure.suptitle(f"{LABELS[base]} with and without curriculum")
    for axis in figure.axes[-2:]:
        axis.set_xlabel(f"{TRAINING_TIME} (min)")
    figure.supylabel("Seeds reaching the exit")
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.savefig(output / f"benchmark-{base}-curriculum.png", dpi=150)


def _training(runs, output):
    figure = Figure(figsize=(11, 10), layout="constrained")
    panels = figure.subplots(4, 2, sharex=True).flat
    methods = (*ROLLOUTS, *CURRICULUM_METHODS)
    for axis, method in zip(panels, methods):
        for _, _, width in MAZES:
            group = _pool(runs, method, width)
            points = sorted({row["s"] for r in group for row in r["rows"] if row["s"] > 0})
            means, times = [], []
            for point in points:
                records = [row for r in group for row in r["rows"] if row["s"] == point and
                           row["train_return"] is not None and row[WALL_CLOCK] is not None]
                values = [row["train_return"] for row in records]
                means.append(np.median(values) if values else np.nan)
                times.append(np.median([row[WALL_CLOCK] for row in records]) if values else np.nan)
            axis.plot(np.asarray(times) / 60, means, marker=".", label=f"{SIDE[width]} × {SIDE[width]}")
        axis.set_title(LABELS[method], loc="left")
        axis.set(xlim=(0, 50), xticks=[0, 15, 30, 45])
        axis.grid(alpha=.20)
    figure.axes[-1].axis("off")
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.axes[-1].legend(handles, labels, loc="center", frameon=False)
    figure.suptitle("Training episode return by method and maze")
    figure.supxlabel(f"{TRAINING_TIME} (min)")
    figure.supylabel("Median episode return")
    figure.savefig(output / "benchmark-training.png", dpi=150)


def _result_cell(wins, count, column):
    if count == 5:
        text = f"✓ {len(wins) * 20}%" if wins else "× 0%"
        style = "pass" if wins else "fail"
    else:
        text, style = f"{count}/5 completed", "skip"
    detail = ""
    if wins:
        detail = f'<span class="moves">{min(wins):,}</span>'
    elif column is not None:
        detail = f'<span class="moves">{column:,} tiles east</span>'
    return f'<td class="{style}">{text}{detail}</td>'


def _results(runs):
    bodies = [[], []]
    records = []
    first_fb = next((key for key in FB_RESULT_LABELS if _pool(runs, key)), None)
    for method in (item for item in ALL_METHODS if _pool(runs, item)):
        cells = [[], []]
        for _, _, width in MAZES:
            group = _pool(runs, method, width)
            available = [r for r in group if r["status"] == "complete" and r["rows"]]
            valid = [row for r in available if (row := _at(r, 900, WALL_CLOCK)) is not None]
            wins = [row["moves"] for row in valid if row["moves"] is not None]
            any_wins = []
            for run in available:
                lengths = [row["moves"] for row in run["rows"] if row["s"] > 0 and row["moves"] is not None]
                if lengths:
                    any_wins.append(min(lengths))
            best = _best(group)
            progress_15 = max((row["eastward_progress_pct"] for row in valid
                               if row["eastward_progress_pct"] is not None), default=None)
            best_progress = best[1]["eastward_progress_pct"] if best else None
            cells[0].append(_result_cell(wins, len(valid), max((row["column"] for row in valid), default=None)))
            cells[1].append(_result_cell(any_wins, len(available), best[1]["column"] if best else None))
            records.append({
                "method": method, "maze_width": width, "seeds_completed": len(valid),
                "eval_budget": 2 * REFERENCES[width],
                "eastward_progress_at_15min_pct": progress_15,
                "seeds_reached_exit": len(wins), "shortest_moves_at_15min": min(wins, default=None),
                "seeds_with_exit_at_any_checkpoint": len(any_wins),
                "best_full_run_seed": best[0]["seed"] if best else None,
                "best_full_run_moves": best[1]["moves"] if best else None,
                "best_full_run_eastward_progress_pct": best_progress,
                "best_full_run_train_s": best[1]["actual_s"] if best else None,
                "best_full_run_elapsed_s": best[1][WALL_CLOCK] if best else None,
            })
        for body, row in zip(bodies, cells, strict=True):
            if method == first_fb:
                body.append('<tr class="result-group"><th colspan="7"><a href="#fb">Forward–Backward</a></th></tr>')
            if method in FB_RESULT_LABELS:
                label = f'<tr class="result-variant"><th scope="row">{escape(FB_RESULT_LABELS[method])}</th>'
            else:
                label = f'<tr><th scope="row"><a href="#{ANCHORS[method]}">{escape(LABELS[method])}</a></th>'
            body.append(label + "".join(row) + "</tr>")
    return ("\n        ".join(body) for body in bodies), records


def _publish(tables):
    path = ROOT.parent / "index.html"
    html = path.read_text(encoding="utf-8")
    for name, body in zip(("checkpoint", "best"), tables, strict=True):
        pattern = rf'(<tbody id="results-{name}"[^>]*>).*?(</tbody>)'
        html, replacements = re.subn(pattern, lambda match: f"{match[1]}\n        {body}\n      {match[2]}",
                                     html, flags=re.S)
        if replacements != 1:
            raise ValueError(f"Expected one report table named {name}")
    pending = path.with_suffix(".html.tmp")
    pending.write_text(html, encoding="utf-8")
    pending.replace(path)


def _render(args):
    runs = _read_runs(args.sweep)
    if args.fb_runs:
        runs = [run for run in runs if run["method"] != "fb"]
        runs.extend(_fb_runs(args.fb_runs))
    if args.publish and any(run["status"] == "pending" for run in runs):
        print("Report publication will run when both queues finish.", flush=True)
        return
    output = ROOT / "artifacts" if args.publish else args.sweep / "plots"
    output.mkdir(parents=True, exist_ok=True)
    tables, records = _results(runs)
    with (output / "benchmark-results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _compare(runs, output)
    for metric in ("score", "best", "success"):
        _by_maze(runs, output, metric)
    _largest_prefix(runs, output)
    if args.fb_runs:
        _fb_progress(runs, output)
    for base in ("dqn", "ppo"):
        _curriculum(runs, output, base)
    _training(runs, output)
    if args.publish:
        data = [
            {"method": r["method"], "maze_width": r["width"], "seed": r["seed"], "device": r["device"],
             **{k: value for k, value in row.items() if k not in ("trace", "weights")}}
            for r in runs for row in r["rows"]
        ]
        if data:
            with (output / "benchmark-checkpoints.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        manifest = _read(args.sweep / "manifest.json")
        if args.fb_runs:
            manifest["jobs"] = [job for job in manifest["jobs"] if job["method"] != "fb"]
            manifest["fb_comparison"] = _read(args.fb_runs / "manifest.json")
        (output / "benchmark-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        full_policy = _best(_pool(runs, "recursive", 19**10))
        if full_policy and full_policy[1]["trace"]:
            copy2(full_policy[1]["trace"], output / "full-policy.json")
        replay = args.sweep / "full-maze.mp4"
        if replay.is_file() and not (output / "full-maze.mp4").exists():
            copy2(replay, output / "full-maze.mp4")
        _publish(tables)
        summary = Counter(run["status"] for run in runs)
        pending = args.sweep / "summary.publish.tmp"
        pending.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        pending.replace(args.sweep / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--fb-runs", type=Path, help="Completed 45-minute FB comparison")
    args = parser.parse_args()
    if args.fb_runs is None:
        completed = args.sweep / "regional-fb-runs"
        if completed.is_dir():
            args.fb_runs = completed
    if args.publish:
        with (args.sweep / "publish.lock").open("w", encoding="utf-8") as lock:
            flock(lock, LOCK_EX)
            _render(args)
    else:
        _render(args)


if __name__ == "__main__":
    main()
