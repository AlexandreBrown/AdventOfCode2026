import csv
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
from tensordict import TensorDict
from tqdm import tqdm

from evaluation import MazeEvaluator
from maze_rendering import BACKGROUND


class TrainingMonitor:
    """Log completed episodes and periodically save a greedy evaluation."""

    def __init__(
        self,
        evaluator: MazeEvaluator,
        output_root: Path,
        eval_every: int,
        difficulty_evaluators: dict[str, MazeEvaluator] | None = None,
        save_weights=None,
        method: str = "RL",
        media: bool = True,
    ):
        if eval_every < 1:
            raise ValueError("The evaluation interval must be positive")

        output_root.mkdir(parents=True, exist_ok=True)
        self.run_dir = Path(mkdtemp(prefix="run-", dir=output_root))
        self.evaluator = evaluator
        self.save_weights = save_weights
        self.method = method.upper()
        self.media = media
        self.difficulty_evaluators = difficulty_evaluators or {}
        self.eval_every = eval_every
        self.next_evaluation = eval_every
        self.last_evaluation = 0
        self.stage = "training maze"
        self.training_episodes = []
        self.evaluations = []
        self.difficulty_results = []
        self.episode_returns = []
        self.episode_steps = []
        self.episode_wall_hits = []
        self.latest_loss = None
        self.last_logged_episode = 0
        tqdm.write(f"Training artifacts: {self.run_dir.resolve()}")

    @property
    def running_return(self) -> float | None:
        recent = self.training_episodes[-20:]
        if recent:
            return sum(episode["episode_return"] for episode in recent) / len(recent)
        return None

    def start_stage(self, evaluator, label, difficulty_evaluators=None) -> None:
        self.evaluator = evaluator
        self.stage = label
        if difficulty_evaluators is not None:
            self.difficulty_evaluators = difficulty_evaluators
        self.episode_returns = []
        self.episode_steps = []
        self.episode_wall_hits = []
        self.latest_loss = None

    def record_step(
        self, step: int, td: TensorDict, final: bool = False, loss: float | None = None
    ) -> float | None:
        return self.record_batch(step, td, loss, final)

    def record_batch(
        self, step: int, td: TensorDict, loss: float | None = None, final: bool = False
    ) -> float | None:
        if loss is not None:
            self.latest_loss = float(loss)
        rewards = td["reward"].reshape(-1).tolist()
        terminated = td["terminated"].reshape(-1).tolist()
        truncated = td["truncated"].reshape(-1).tolist()
        hit_wall = td["info"]["hit_wall"].reshape(-1).tolist()
        if not self.episode_returns:
            count = len(rewards)
            self.episode_returns = [0.0] * count
            self.episode_steps = [0] * count
            self.episode_wall_hits = [0] * count

        for slot, reward in enumerate(rewards):
            self.episode_returns[slot] += reward
            self.episode_steps[slot] += 1
            self.episode_wall_hits[slot] += int(hit_wall[slot])
            if terminated[slot] or truncated[slot]:
                self._finish_episode(step, slot, terminated[slot], truncated[slot])

        if step > self.last_evaluation and (step >= self.next_evaluation or final):
            self._evaluate(step)
            self.last_evaluation = step
            self.next_evaluation = (step // self.eval_every + 1) * self.eval_every
        return self.running_return

    def _finish_episode(self, step: int, slot: int, terminated: bool, truncated: bool) -> None:
        episode = {
            "training_step": step,
            "stage": self.stage,
            "episode": len(self.training_episodes) + 1,
            "episode_return": self.episode_returns[slot],
            "steps": self.episode_steps[slot],
            "wall_hits": self.episode_wall_hits[slot],
            "terminated": terminated,
            "truncated": truncated,
        }
        self.training_episodes.append(episode)
        self._append_csv("training_episodes.csv", episode)
        self.episode_returns[slot] = 0.0
        self.episode_steps[slot] = 0
        self.episode_wall_hits[slot] = 0

    def _evaluate(self, step: int) -> None:
        directory = self.run_dir / f"step_{step:08d}"
        if self.save_weights is not None:
            weights = self.run_dir / "weights"
            weights.mkdir(exist_ok=True)
            self.save_weights(weights / f"step_{step:08d}.pt", step, self.stage)
        evaluation = self.evaluator.evaluate(directory, media=self.media)
        new_episodes = self.training_episodes[self.last_logged_episode:]
        mean_return = None
        success_rate = None
        if new_episodes:
            mean_return = sum(ep["episode_return"] for ep in new_episodes) / len(new_episodes)
            success_rate = sum(ep["terminated"] for ep in new_episodes) / len(new_episodes)

        record = {
            "training_step": step,
            "stage": self.stage,
            "training_episodes": len(new_episodes),
            "mean_training_return": mean_return,
            "training_success_rate": success_rate,
            "current_episode_return": float(np.mean(self.episode_returns)),
            "current_episode_steps": float(np.mean(self.episode_steps)),
            "training_loss": self.latest_loss,
            **asdict(evaluation),
        }
        self.evaluations.append(record)
        self._append_csv("evaluations.csv", record)
        self.last_logged_episode = len(self.training_episodes)
        self._record_difficulty(step, self.stage, evaluation)
        self._plot_maze_metrics(directory, self.stage, self.evaluator.maze_title)
        for label, evaluator in self.difficulty_evaluators.items():
            if label != self.stage:
                maze_directory = directory / f"maze_{label}"
                result = evaluator.evaluate(maze_directory, media=self.media)
                self._record_difficulty(step, label, result)
                self._plot_maze_metrics(maze_directory, label, evaluator.maze_title)
        self._plot_difficulties()

        if mean_return is None:
            training = "no completed training episodes"
        else:
            training = (
                f"{len(new_episodes)} training episodes, mean return {mean_return:.2f}, "
                f"success {success_rate:.0%}"
            )
        baseline = evaluation.bfs_status
        if evaluation.bfs_reachable_rollouts is not None:
            baseline = (
                f"{evaluation.bfs_reachable_rollouts} of {evaluation.n_eval_rollouts} "
                "entrances have an exit route"
            )
            if evaluation.bfs_best_steps is not None:
                baseline += f", shortest route {evaluation.bfs_best_steps} moves"
        best = ""
        if evaluation.best_successful_moves is not None:
            best = f", best crossing {evaluation.best_successful_moves} moves"
        tqdm.write(
            f"Step {step:,} | {training} | eval mean return {evaluation.mean_return:.2f}, "
            f"{evaluation.successful_rollouts} of {evaluation.n_eval_rollouts} exits, "
            f"{evaluation.mean_steps:.1f} mean actions{best} "
            f"| BFS {baseline}"
        )

    def _record_difficulty(self, step: int, label: str, result) -> None:
        record = {"training_step": step, "difficulty": label, **asdict(result)}
        self.difficulty_results.append(record)
        self._append_csv("difficulty_progress.csv", record)

    def _difficulty_history(self) -> dict:
        history = {}
        for record in self.difficulty_results:
            label = record["difficulty"]
            history.setdefault(label, []).append(record)
        return history

    def _plot_difficulties(self) -> None:
        figure = Figure(figsize=(9, 7), layout="constrained", facecolor=BACKGROUND)
        distance, success = figure.subplots(2, 1, sharex=True)
        figure.suptitle(f"{self.method} greedy progress across curriculum mazes", fontsize=16)
        for label, records in self._difficulty_history().items():
            steps = [record["training_step"] for record in records]
            width = records[-1]["maze_width"]
            label = f"{label} ({width:,} × {width:,})"
            distance.plot(steps, [record["max_col"] for record in records], marker="s", label=label)
            success.plot(steps, [record["success_rate"] for record in records], marker="s", label=label)
        self._format_axes(distance, "Furthest column reached", integer=True)
        self._format_axes(success, "Exit success rate", percent=True)
        distance.set_ylabel("Furthest column reached")
        success.set_ylabel("Exit success rate")
        success.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        success.set_ylim(-0.08, 1.08)
        success.set_xlabel("Training environment steps")
        distance.legend(loc="best", frameon=False)
        for axis in (distance, success):
            axis.grid(alpha=0.22)
        figure.savefig(self.run_dir / "progress.png", dpi=135)

    def _append_csv(self, filename: str, row: dict) -> None:
        path = self.run_dir / filename
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _plot_maze_metrics(self, folder, label, maze_title):
        training = [row for row in self.training_episodes if row["stage"] == label]
        evaluation = [row for row in self.difficulty_results if row["difficulty"] == label]
        self._plot_metrics(
            folder / "training_metrics.png", f"{self.method} training metrics\n{maze_title}",
            training, [("episode_return", "Episode return"), ("steps", "Actions per episode"),
                       ("terminated", "Exit success rate")], smooth=True,
        )
        self._plot_metrics(
            folder / "evaluation_metrics.png", f"{self.method} greedy evaluation\n{maze_title}",
            evaluation, [("mean_return", "Mean rollout return"), ("max_col", "Furthest column reached"),
                         ("success_rate", "Exit success rate")], smooth=False,
        )

    def _plot_metrics(self, path, title, records, fields, smooth):
        figure = Figure(figsize=(10, 8), layout="constrained", facecolor=BACKGROUND)
        axes = figure.subplots(len(fields), 1, sharex=True)
        figure.suptitle(title, fontsize=16, fontweight="bold")
        steps = np.array([row["training_step"] for row in records])
        for axis, (key, ylabel) in zip(axes, fields, strict=True):
            self._format_axes(axis, ylabel, percent=key in ("terminated", "success_rate"),
                              integer=key in ("steps", "max_col"))
            values = np.array([row[key] for row in records], dtype=float)
            if not len(values):
                axis.text(0.5, 0.5, "Waiting for completed training episodes",
                          transform=axis.transAxes, ha="center")
            elif smooth:
                window = min(20, len(values))
                mean = np.convolve(values, np.ones(window) / window, mode="valid")
                axis.plot(steps, values, color="#81a5c7", alpha=0.45, label="Episode")
                axis.plot(steps[window - 1:], mean, color="#14578c", label=f"{window}-episode mean")
            else:
                axis.plot(steps, values, color="#bd5a14", marker="s")
            if key in ("steps", "max_col") and len(values) and np.ptp(values) < 2:
                axis.set_ylim(max(0, float(values.min()) - 1), float(values.max()) + 1)
        if smooth and records:
            axes[0].legend(loc="best", frameon=False)
        if not smooth and 1 <= len(steps) <= 6:
            axes[-1].set_xticks(steps)
        axes[-1].set_xlabel("Training environment steps")
        figure.savefig(path, dpi=135)

    def _format_axes(self, axis, label, percent=False, integer=False):
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        if percent:
            axis.set_ylim(-0.05, 1.05)
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=integer, min_n_ticks=1))
            if integer:
                axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
