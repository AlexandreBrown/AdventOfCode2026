"""Run one timed rollout baseline using the regular Day 12 trainers."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from batch_env import BatchedWorkshopEnv
from curriculum import MazeStage
from forward_backward import ForwardBackwardAgent, ForwardBackwardTrainer
from greedy_evaluation import greedy_episode
from solution import _build_agent, _checkpoint_writer, _train_stage


REFERENCES = {25: 40, 125: 222, 5**8: 774688, 5**10: 19472200,
              19**8: 1023962619830, 19**10: 952603973905150}
BENCHMARK_STAGES = (
    MazeStage("sample", 0), MazeStage("sample", 1), MazeStage("sample", 6),
    MazeStage("sample", 8), MazeStage("full", 6), MazeStage("full", 8),
)
CURRICULUM_SECONDS = 225


def curriculum_schedule(target, limit):
    """Spend a fixed warm-up budget on the smaller mazes, from smallest to largest."""
    smaller = BENCHMARK_STAGES[:BENCHMARK_STAGES.index(target)]
    # Keep the observation encoder identical to the direct run for this target.
    previous = tuple(stage for stage in smaller if stage.expansions <= target.expansions)
    previous = previous or (MazeStage("sample", -1),)
    warmup = min(CURRICULUM_SECONDS, limit / 4)
    return [
        (stage, warmup * index / len(previous))
        for index, stage in enumerate(previous, 1)
    ] + [(target, limit)]


def options(args):
    method = args.method
    return SimpleNamespace(
        method=method, steps=1_000_000_000, num_envs=32, rollout_steps=128,
        tabular_anneal_steps=120_000,
        encoder="mlp" if method == "fb" else "cnn",
        view_size=7 if method in ("dqn", "ppo") else 9,
        view_mode="room", context_stride=3, optimizer="adam", muon_lr=None,
        final_epsilon=0.1, target_update_interval=100, smoke=False,
        learning_rate=0.0003 if method == "ppo" else 0.0005,
        gamma=0.99 if method == "tabular" else 0.995,
        entropy_weight=0.02, minibatch_size=128, replay_capacity=32_768,
        mask_doorways=True, learn_entrances=True, output=args.out,
        seed=args.seed, device=args.device,
    )


def _rank(result):
    if result["reached_exit"]:
        return (2, -result["eval_steps"])
    return (1, result["furthest_column"])


class BenchmarkMonitor:
    """Measure training time separately from bounded evaluation and file writes."""

    def __init__(self, args, agent, eval_env, save, target_stage):
        self.args = args
        self.agent = agent
        self.eval_env = eval_env
        self.save = save
        self.target_stage = target_stage
        self.reference = REFERENCES[eval_env.max_grid_size]
        self.eval_limit = 2 * self.reference
        self.next_evaluation = float("inf")
        self.seconds = 0.0
        self.started = None
        self.offset = 0
        self.stage_end = args.limit
        self.rows = []
        self.marks = sorted(set(
            (0, *[t for t in (60, 225, 300, 600, 900, 1200, 1500, 1800, 2100, 2400) if t < args.limit],
             min(args.limit, 900), args.limit)
        ))
        if args.pilot:
            self.marks = []
        self.evaluated = set()
        self.batch_totals = None
        self.recent_returns = []
        self.loss = None
        self.stop = ""
        self.stage = "direct"
        self.policy = agent.policy() if args.method == "hrl" else self._primitive_policy

    def _primitive_policy(self, env, obs):
        return self.agent.get_action(self.agent.get_state(env, obs))

    def _write(self, data):
        path = self.args.out / "checkpoints.csv"
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(data)

    def evaluate(self, seconds, step):
        if self.args.pilot:
            return
        if self.args.method == "fb" and self.agent.replay.count:
            self.agent.infer_reward()
        episode = greedy_episode(self.eval_env, self.policy, self.eval_limit)
        result, trace = episode.result, episode.progress_trace()
        checkpoint = self.args.out / f"at-{seconds:04d}"
        checkpoint.mkdir(exist_ok=True)
        self.save(checkpoint / "weights.pt", step, self.stage)
        (checkpoint / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
        row = {
            "checkpoint_s": seconds, "train_s": round(self.seconds, 3), "train_steps": step,
            "training_stage": self.stage, "mean_train_return": self._training_return(),
            "train_loss": self.loss,
            **result, "checkpoint": checkpoint.name,
        }
        self.rows.append(row)
        self.evaluated.add(seconds)
        self._write(row)
        print(json.dumps(row), flush=True)

    def _training_return(self):
        if not self.recent_returns:
            return None
        return sum(self.recent_returns) / len(self.recent_returns)

    def begin_stage(self, label, end, offset):
        self.stage = label
        self.stage_end = end
        self.offset = offset
        self.batch_totals = None
        self.started = perf_counter()

    def record_step(self, step, transition, final=False, loss=None):
        return self.record_batch(step, transition, loss, final)

    def record_batch(self, step, transition, loss=None, final=False):
        if loss is not None:
            self.loss = loss
        rewards = transition["reward"].reshape(-1)
        if self.batch_totals is None:
            self.batch_totals = torch.zeros_like(rewards)
        self.batch_totals += rewards
        done = (transition["terminated"] | transition["truncated"]).reshape(-1)
        if bool(done.any()):
            self.recent_returns.extend(self.batch_totals[done].tolist())
            self.recent_returns = self.recent_returns[-100:]
            self.batch_totals[done] = 0

        elapsed = self.seconds + perf_counter() - self.started
        due = [mark for mark in self.marks if mark <= elapsed and mark not in self.evaluated]
        if not (due or elapsed >= self.stage_end or final):
            return True
        if self.args.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.seconds += perf_counter() - self.started
        if not self.args.pilot:
            for mark in due:
                self.evaluate(mark, self.offset + step if self.args.method == "fb" else step)
            self._stop_if_converged()
        self.started = perf_counter()
        return not (self.stop or self.seconds >= self.stage_end or final)

    def _stop_if_converged(self):
        if self.stage != self.target_stage:
            return
        rows = self.rows
        if self.args.curriculum:
            rows = [row for row in rows if row["training_stage"] == self.target_stage]
        if len(rows) < 2:
            return
        if all(row["reached_exit"] and row["eval_steps"] == self.reference for row in rows[-2:]):
            self.stop = "matched reference at two checkpoints"
        if rows[-1]["checkpoint_s"] >= 900 and not self.stop:
            recent = rows[-3:]
            if len(recent) < 3:
                return
            if recent[0]["checkpoint_s"] >= 600 and len({_rank(row) for row in recent}) == 1:
                self.stop = "greedy evaluation plateau after 15 minutes"


def _save_fb(agent, path, step, stage):
    torch.save({"model": agent.network.state_dict(), "task": agent.task.detach().cpu(),
                "step": step, "stage": stage}, path)


def _run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = options(args)
    target = MazeStage(args.maze, args.expansions)
    device = torch.device(args.device)
    eval_env = target.build_env(device, None)
    reference = REFERENCES[eval_env.max_grid_size]
    episode_limit = min(2 * reference, 4096)
    schedule = curriculum_schedule(target, args.limit) if args.curriculum else [(target, args.limit)]
    envs = [stage.build_env(device, episode_limit) for stage, _ in schedule]
    settings.schedule = [
        {"stage": stage.label, "width": env.max_grid_size, "end_s": end}
        for (stage, end), env in zip(schedule, envs, strict=True)
    ]
    (args.out / "schedule.json").write_text(json.dumps(settings.schedule, indent=2), encoding="utf-8")
    for env in envs:
        env.stall_steps = min(256, episode_limit)
    envs[0].set_seed(args.seed)
    if args.method == "fb":
        agent = ForwardBackwardAgent(eval_env.nb_levels, 9, "mlp", device, mask_walls=True)
        save = lambda path, step, stage: _save_fb(agent, path, step, stage)
    else:
        agent = _build_agent(settings, envs[0], eval_env.nb_levels)
        save = _checkpoint_writer(settings, agent, eval_env.nb_levels)
        if args.method in ("dqn", "hrl"):
            manager = agent.manager if args.method == "hrl" else agent
            manager.epsilon_decay_steps = 240_000 if args.method == "dqn" else 120_000

    monitor = BenchmarkMonitor(args, agent, eval_env, save, target.label)
    monitor.evaluate(0, 0)
    step = 0
    for (stage, end), env in zip(schedule, envs, strict=True):
        monitor.begin_stage(stage.label, end, step)
        if args.method == "fb":
            batch = BatchedWorkshopEnv(env, settings.num_envs)
            step += ForwardBackwardTrainer().train(batch, settings.steps, agent, monitor)
        else:
            step += _train_stage(settings, env, agent, monitor, step)

    summary = {"train_steps": step, "train_s": monitor.seconds,
               "stop": monitor.stop or "training budget", "checkpoints": len(monitor.rows)}
    (args.out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    print(json.dumps(summary), flush=True)


def _reassigned(output):
    """Retire a stale queue entry when its job has moved to another run folder."""
    output = output.resolve()
    if len(output.parents) < 3:
        return False
    sweep = output.parents[2]
    manifest = sweep / "manifest.json"
    if not manifest.is_file():
        return False
    directory = output.relative_to(sweep).as_posix()
    for job in json.loads(manifest.read_text(encoding="utf-8"))["jobs"]:
        original = f'{job["method"]}/{job["width"]}/{job["seed"]}'
        if directory == original:
            return job.get("run_dir", original) != original
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("tabular", "dqn", "ppo", "hrl", "fb"))
    parser.add_argument("maze", choices=("sample", "full"))
    parser.add_argument("expansions", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=2700)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.curriculum and args.method not in ("dqn", "ppo"):
        parser.error("The curriculum comparison supports DQN and PPO")
    if _reassigned(args.out):
        print("This queue entry moved to a different run directory.")
        raise SystemExit(75)
    _run(args)


if __name__ == "__main__":
    main()
