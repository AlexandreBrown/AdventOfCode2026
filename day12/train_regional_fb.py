"""Compare global and local task inference under two exploration distributions."""

import argparse
import csv
from fcntl import flock, LOCK_SH
from pathlib import Path
from time import perf_counter

import torch

from batch_env import BatchedWorkshopEnv
from benchmark_train import REFERENCES
from curriculum import MazeStage
from forward_backward import ForwardBackwardAgent, ForwardBackwardTrainer
from greedy_evaluation import greedy_episode


TRAINING_SECONDS = 45 * 60
CHECKPOINT_SECONDS = (60, 225, 300, 600, 900, 1200, 1500, 1800, 2100, 2400)


class CoverageWorkshop(BatchedWorkshopEnv):
    """Keep entrance starts and add uniformly sampled open tiles in three regions."""

    def _sample_starts(self, count):
        positions, room_ids = super()._sample_starts(count)
        groups = torch.randint(8, (count,), device=self.device)
        last = self.max_grid_size - 1
        strip = min(4 * self.room_size, last)
        for mask, left, right in (
            ((groups == 4) | (groups == 5), 0, last),
            (groups == 6, 0, strip),
            (groups == 7, last - strip, last),
        ):
            while bool(mask.any()):
                n = int(mask.sum())
                rows = torch.randint(self.max_grid_size, (n,), device=self.device)
                cols = torch.randint(left, right, (n,), device=self.device)
                local = self.env.compute_local_pos_from_global_pos(torch.stack((rows, cols), dim=-1))
                rooms = self.env._get_mundane_room_id(local)
                open_cells = self.env.rooms_instance[rooms, local[:, -1, 0], local[:, -1, 1]]
                accepted = mask.nonzero().flatten()[open_cells]
                positions[accepted] = local[open_cells]
                room_ids[accepted] = rooms[open_cells]
                mask[accepted] = False
        return positions, room_ids


class ColumnFB(ForwardBackwardAgent):
    def get_state(self, env, obs):
        state = super().get_state(env, obs)
        layout = getattr(env, "env", env)
        state["column"] = layout.convert_agent_pos_to_global_pos(obs["agent_pos"])[..., 1]
        return state


class RegionalPolicy:
    """Hold one task vector per column band for an entire greedy evaluation."""

    def __init__(self, agent, band_width, seed, samples=2_048):
        self.agent = agent
        self.band_width = band_width
        self.seed = seed
        self.samples = samples
        self.tasks = {}
        self.populations = {}
        self.replay = agent.replay.storage[:len(agent.replay)]
        self.columns = self.replay["state", "column"]

    def __call__(self, env, obs):
        state = self.agent.get_state(env, obs)
        band = int(state["column"]) // self.band_width
        if band not in self.tasks:
            self.tasks[band] = self._task_for_band(band)
        return self.agent.get_q_values(state, self.tasks[band]).argmax()

    def _task_for_band(self, band):
        left = (band - 1) * self.band_width
        right = (band + 2) * self.band_width
        eligible = ((self.columns >= left) & (self.columns < right)).nonzero().flatten()
        self.populations[band] = len(eligible)
        if not len(eligible):
            return self.agent.task
        generator = torch.Generator(device=self.columns.device).manual_seed(self.seed + band)
        draws = torch.randint(len(eligible), (min(self.samples, len(eligible)),),
                              generator=generator, device=self.columns.device)
        return self.agent.project_reward(self.replay[eligible[draws]])


class FBComparison:
    def __init__(self, args, env, agent):
        self.args = args
        self.env = env
        self.agent = agent
        self.reference = REFERENCES[env.max_grid_size]
        self.band_width = 2 * env.room_size
        self.started = perf_counter()
        self.training_seconds = 0.0
        checkpoints = [second for second in CHECKPOINT_SECONDS if second < args.seconds]
        self.remaining = iter([*checkpoints, args.seconds])
        self.mark = next(self.remaining)
        self.next_evaluation = float("inf")

    def record_batch(self, steps, transition, loss, final):
        elapsed = self.training_seconds + perf_counter() - self.started
        if elapsed < self.mark and not final:
            return True

        self.training_seconds = elapsed
        devices = [self.agent.device.index or 0] if self.agent.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.args.seed + int(self.mark))
            self.agent.infer_reward()
        self.evaluate(steps, loss)
        if final or self.mark == self.args.seconds:
            return False

        self.mark = next(self.remaining)
        self.started = perf_counter()
        return True

    def _global_action(self, env, obs):
        return self.agent.get_action(self.agent.get_state(env, obs))

    def evaluate(self, steps, loss):
        regional = RegionalPolicy(self.agent, self.band_width, self.args.seed)
        exit_samples = int(regional.replay["terminated"].sum())
        covered_bands = len((regional.columns // self.band_width).unique())
        rows = []
        for name, policy in (("global", self._global_action), ("regional", regional)):
            episode = greedy_episode(self.env, policy, 2 * self.reference)
            rows.append({
                "width": self.env.max_grid_size, "seed": self.args.seed,
                "exploration": self.args.exploration, "inference": name,
                "checkpoint_s": self.mark, "train_s": round(self.training_seconds, 3), "steps": steps,
                "loss": loss, "exit_samples_in_replay": exit_samples, "bands_in_replay": covered_bands,
                "regional_tasks_used": len(regional.tasks), "regional_samples_at_start": regional.populations.get(0),
                **episode.result,
            })
        path = self.args.output / "metrics.csv"
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
        torch.save({
            "model": self.agent.network.state_dict(), "global_task": self.agent.task,
            "regional_tasks": regional.tasks, "band_width": self.band_width,
        }, self.args.output / f"checkpoint-{self.mark:g}s.pt")
        print(f"{self.args.exploration} {self.env.max_grid_size} seed {self.args.seed} "
              f"{self.mark:g}s: " + ", ".join(f"{r['inference']}={r['furthest_column']}" for r in rows),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maze", choices=("sample", "full"))
    parser.add_argument("expansions", type=int)
    parser.add_argument("exploration", choices=("entrance", "coverage"))
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=TRAINING_SECONDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.seconds < 2:
        parser.error("Use at least two seconds of training")
    claim = args.output.parent / ".claims" / (args.output.name + ".lock")
    if claim.is_file():
        with claim.open("r") as lock:
            flock(lock, LOCK_SH)
            if (args.output / f"checkpoint-{args.seconds}s.pt").is_file():
                print(f"Using the completed run in {args.output}", flush=True)
                return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "device.txt").write_text(args.device + "\n", encoding="utf-8")
    torch.set_num_threads(1)
    stage = MazeStage(args.maze, args.expansions)
    target = stage.build_env(args.device, None)
    if target.max_grid_size not in REFERENCES:
        parser.error("Choose one of the benchmark maze sizes")
    limit = min(2 * REFERENCES[target.max_grid_size], 4096)
    workshop = stage.build_env(args.device, limit)
    workshop.stall_steps = min(256, limit)
    workshop.set_seed(args.seed)
    batch_cls = CoverageWorkshop if args.exploration == "coverage" else BatchedWorkshopEnv
    env = batch_cls(workshop, 32)
    agent = ColumnFB(target.nb_levels, device=args.device, mask_walls=True)
    monitor = FBComparison(args, target, agent)
    ForwardBackwardTrainer().train(env, 1_000_000_000, agent, monitor)


if __name__ == "__main__":
    main()
