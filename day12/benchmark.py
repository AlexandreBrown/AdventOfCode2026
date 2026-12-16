"""Run the six-maze, five-seed benchmark on a bounded worker queue."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, time


MAZES = [("sample", 0, 25), ("sample", 1, 125), ("sample", 6, 5**8),
         ("sample", 8, 5**10), ("full", 6, 19**8), ("full", 8, 19**10)]
SEEDS = (3, 11, 23, 37, 42)
ROLLOUTS = ("tabular", "dqn", "ppo", "hrl", "fb")
METHODS = ("recursive", *ROLLOUTS)
CURRICULUM_METHODS = ("dqn-curriculum", "ppo-curriculum")
ROOT = Path(__file__).resolve().parent


def _command(job, output):
    method, maze, expansions, _, seed, device = job
    common = ["--map", maze, "--expansions", str(expansions)]
    if method == "recursive":
        return ["recursive_options.py", *common, "--output", str(output / "policy.json")]
    curriculum = method in CURRICULUM_METHODS
    command = ["benchmark_train.py", method.removesuffix("-curriculum"), maze,
               str(expansions), str(seed), str(output), "--device", device]
    return command + ["--curriculum"] if curriculum else command


def _write(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def _run_worker(job, root, cpu, deadline):
    method, _, _, width, seed, device = job
    output = root / method / str(width) / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    command = _command(job, output)
    script, *args = command
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "TQDM_DISABLE": "1"}
    started = monotonic()
    timeout = min(3300, deadline - started)
    state = {"method": method, "width": width, "seed": seed, "device": device, "cpu": cpu}
    if timeout <= 0:
        return state | {"status": "deadline", "wall_s": 0}
    with (output / "run.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.run(
                ["taskset", "-c", str(cpu), sys.executable, str(ROOT / script), *args],
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False,
            )
            status = "complete" if process.returncode == 0 else f"exit {process.returncode}"
        except subprocess.TimeoutExpired:
            status = "job timeout"
    return state | {"status": status, "wall_s": round(monotonic() - started, 3)}


def _run_lane(jobs, cores, root, deadline):
    # One sequential queue per core keeps concurrent jobs on separate physical cores.
    for index, cpu in enumerate(cores):
        yield _lane_worker, jobs[index::len(cores)], root, cpu, deadline


def _lane_worker(jobs, root, cpu, deadline):
    results = []
    for job in jobs:
        state = _run_worker(job, root, cpu, deadline)
        method, width, seed = (state[key] for key in ("method", "width", "seed"))
        _write(root / method / str(width) / str(seed) / "state.json", state)
        print(json.dumps(state), flush=True)
        results.append(state)
    return results


def _jobs(gpu_method):
    jobs = []
    for seed in SEEDS:
        for maze, expansions, width in MAZES:
            for method in METHODS:
                # One GPU lane runs up to three maze sizes so it clears within the deadline.
                # All five seeds for a method and maze share the same hardware.
                device = "cuda" if method == gpu_method and width in (5**8, 19**8, 19**10) else "cpu"
                jobs.append((method, maze, expansions, width, seed, device))
    # Finish recursive options first and fill the queue with varied rollout jobs.
    return sorted(jobs, key=lambda job: job[0] != "recursive")


def _curriculum_jobs(direct_jobs):
    return [
        (f"{method}-curriculum", maze, expansions, width, seed, device)
        for method, maze, expansions, width, seed, device in direct_jobs
        if method in ("dqn", "ppo")
    ]


def _job_records(jobs):
    return [
        {"method": m, "maze": p, "expansions": e, "width": w, "seed": s, "device": d}
        for m, p, e, w, s, d in jobs
    ]


def _extend_curriculum(root, cores, max_cpu_workers):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    keys = ("method", "maze", "expansions", "width", "seed", "device")
    existing = {tuple(job[key] for key in keys) for job in manifest["jobs"]}
    order = [tuple(job[key] for key in keys) for job in manifest["jobs"]]
    jobs = [job for job in _curriculum_jobs(order) if job not in existing]
    if not jobs:
        raise ValueError("All curriculum jobs are already in the manifest")
    busy_cores = set(manifest["cpu_cores"] + manifest["gpu_cores"])
    available = [cpu for cpu in cores if cpu not in busy_cores]
    gpu_cores = available[-1:] if any(job[-1] == "cuda" for job in jobs) else []
    cpu_cores = [cpu for cpu in available if cpu not in gpu_cores][:max_cpu_workers]
    if not cpu_cores or (any(job[-1] == "cuda" for job in jobs) and not gpu_cores):
        raise ValueError("No dedicated CPU cores are available for the added jobs")
    manifest.setdefault("started_at", path.stat().st_mtime)
    manifest["jobs"].extend(_job_records(jobs))
    manifest["curriculum_cpu_cores"] = cpu_cores
    manifest["curriculum_gpu_cores"] = gpu_cores
    _write(path, manifest)
    return jobs, cpu_cores, gpu_cores, manifest["started_at"]


def _physical_cores():
    representatives = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topology / name).read_text() for name in ("physical_package_id", "core_id"))
        representatives.setdefault(key, cpu)
    return list(representatives.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", choices=("dqn", "ppo", "hrl", "fb"))
    parser.add_argument("--cpu-workers", type=int, default=10)
    parser.add_argument("--extend-curriculum", action="store_true",
                        help="Add missing DQN and PPO curriculum jobs to an existing sweep")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cores = _physical_cores()
    if args.extend_curriculum:
        jobs, cpu_cores, gpu_cores, started = _extend_curriculum(root, cores, args.cpu_workers)
    else:
        if (root / "manifest.json").exists():
            parser.error("Choose a new output folder, or use --extend-curriculum")
        gpu_cores = cores[-2:] if args.gpu else []
        cpu_cores = [cpu for cpu in cores if cpu not in gpu_cores][:args.cpu_workers]
        if not cpu_cores:
            parser.error("At least one CPU worker is required")
        jobs = _jobs(args.gpu)
        jobs += _curriculum_jobs(jobs)
        started = time()
        _write(root / "manifest.json", {
            "jobs": _job_records(jobs), "cpu_cores": cpu_cores, "gpu_cores": gpu_cores,
            "started_at": started, "max_training_s_per_seed": 2700, "comparison_s": 900,
        })
    deadline = monotonic() + max(0, started + 23 * 3600 - time())
    print(f"Queued {len(jobs)} jobs across CPU cores {cpu_cores} and GPU lanes {gpu_cores}", flush=True)
    cpu_jobs = [job for job in jobs if job[-1] == "cpu"]
    gpu_jobs = [job for job in jobs if job[-1] == "cuda"]
    lane_workers = [*_run_lane(cpu_jobs, cpu_cores, root, deadline),
                    *_run_lane(gpu_jobs, gpu_cores, root, deadline)]
    results = []
    with ThreadPoolExecutor(max_workers=len(lane_workers)) as executor:
        futures = [executor.submit(worker, *params) for worker, *params in lane_workers]
        for future in as_completed(futures):
            results.extend(future.result())
    if not args.extend_curriculum:
        _write(root / "summary.json", Counter(row["status"] for row in results))
    subprocess.run([sys.executable, str(ROOT / "benchmark_report.py"), str(root), "--publish"], check=True)


if __name__ == "__main__":
    main()
