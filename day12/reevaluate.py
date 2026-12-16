"""Re-evaluate saved checkpoints with a budget of twice the recursive solution."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import cache
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from curriculum import MazeStage
from greedy_evaluation import build_checkpoint_agent, checkpoint_policy, greedy_episode, load_checkpoint
from inspect_recursive_policy import PolicyInspection, greedy_rollout


def _folder(root, job):
    return root / job.get("run_dir", f'{job["method"]}/{job["width"]}/{job["seed"]}')


def _evaluate_recursive(folder, job, reference):
    policy = json.loads((folder / "policy.json").read_text())
    options = policy["options"]

    @cache
    def count(key):
        record = options["/".join(map(str, key))]
        moves = sum(count(tuple(action["option"])) if "option" in action else 1
                    for action in record["actions"])
        if moves != record["moves"]:
            raise ValueError(f"Invalid option length in {folder}: {key}")
        return moves

    room_size = 5 if job["maze"] == "sample" else 19
    moves = count(tuple(policy["root_option"]))
    greedy_rollout(policy, room_size)
    exit_col = PolicyInspection(policy, room_size).step(moves)["to"][1]
    if exit_col != job["width"] - 1 or moves != reference:
        raise ValueError(f"Unexpected crossing in {folder}")
    return {"reached_exit": True, "eval_steps": moves, "eval_budget": 2 * reference,
            "furthest_column": exit_col, "eval_return": -moves, "wall_hits": 0,
            "eval_stop": "exit"}


def _evaluate_job(root, output, job, reference):
    torch.set_num_threads(1)
    source = _folder(root, job)
    target = output / source.relative_to(root)
    target.mkdir(parents=True, exist_ok=True)
    method = job["method"].removesuffix("-curriculum")
    if method == "recursive":
        result = _evaluate_recursive(source, job, reference)
        (target / "recursive-evaluation.json").write_text(json.dumps(result))
        return 1, 1, 0

    env = MazeStage(job["maze"], job["expansions"]).build_env(job["device"], None)
    state_path = source / "state.json"
    wall_s = json.loads(state_path.read_text())["wall_s"]
    started = state_path.stat().st_mtime - wall_s
    with (source / "checkpoints.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    agent = None
    for row in rows:
        checkpoint = row["checkpoint"]
        saved = torch.load(source / checkpoint / "weights.pt", map_location=env.device, weights_only=True)
        if agent is None:
            agent = build_checkpoint_agent(env, saved, method)
        else:
            load_checkpoint(agent, saved, method)
        episode = greedy_episode(env, checkpoint_policy(agent, method), 2 * reference)
        row.update(episode.result)
        if not row.get("checkpoint_elapsed_s"):
            trace = source / checkpoint / "trace.json"
            row["checkpoint_elapsed_s"] = max(0, trace.stat().st_mtime - started)
        directory = target / checkpoint
        directory.mkdir(exist_ok=True)
        (directory / "trace.json").write_text(json.dumps(episode.progress_trace()))
    with (target / "checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), sum(row["reached_exit"] for row in rows), sum(bool(row["cycle_length"]) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    jobs = json.loads((args.sweep / "manifest.json").read_text())["jobs"]
    reference = {job["width"]: json.loads((_folder(args.sweep, job) / "policy.json").read_text())["moves"]
                 for job in jobs if job["method"] == "recursive" and job["seed"] == 3}
    args.output.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    totals = [0, 0, 0]
    with ProcessPoolExecutor(args.workers, mp_context=context) as cpu, ProcessPoolExecutor(1, mp_context=context) as gpu:
        futures = {}
        for job in jobs:
            executor = gpu if job["device"] == "cuda" else cpu
            task = executor.submit(_evaluate_job, args.sweep, args.output, job, reference[job["width"]])
            futures[task] = job
        for i, task in enumerate(as_completed(futures), 1):
            try:
                results = task.result()
            except Exception as error:
                raise RuntimeError(f"Evaluation failed for {futures[task]}") from error
            totals = [a + b for a, b in zip(totals, results, strict=True)]
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs evaluated. {totals[0]} evaluations, {totals[1]} exits, {totals[2]} exact loops.", flush=True)
    (args.output / "summary.json").write_text(json.dumps(dict(zip(("evaluations", "exits", "loops"), totals))))


if __name__ == "__main__":
    main()
