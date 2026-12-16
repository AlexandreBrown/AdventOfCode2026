import csv
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch
from imageio_ffmpeg import get_ffmpeg_exe
from matplotlib import rc_context
from matplotlib.animation import FFMpegWriter
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.text import Text
from tensordict import TensorDict

from env import WorkshopEnv
from maze_rendering import (
    ACTION_NAMES,
    BACKGROUND,
    BFS,
    DIRECTIONS,
    MazeMap,
    MazeRenderer,
    MazeView,
    Position,
)

@dataclass(frozen=True)
class RolloutFrame:
    position: Position
    total_return: float = 0.0
    action: int | None = None
    hit_wall: bool = False
    observation: np.ndarray | None = None


@dataclass(frozen=True)
class RolloutResult:
    episode_return: float
    steps: int
    moves: int
    wall_hits: int
    terminated: bool
    truncated: bool
    stalled: bool
    start_row: int
    start_col: int
    end_row: int
    end_col: int
    bfs_status: str
    bfs_start_steps: int | None
    max_col: int
    progress: float


@dataclass(frozen=True)
class EvaluationRollout:
    frames: list[RolloutFrame]
    result: RolloutResult
    bfs_route: list[Position] | None


@dataclass(frozen=True)
class EvaluationResult:
    n_eval_rollouts: int
    successful_rollouts: int
    success_rate: float
    mean_return: float
    mean_steps: float
    mean_wall_hits: float
    best_successful_moves: int | None
    bfs_status: str
    bfs_reachable_rollouts: int | None
    bfs_best_steps: int | None
    max_col: int
    max_progress: float
    maze_width: int
    optimality: str


class MazeEvaluator:
    """Evaluate a policy from a repeatable set of workshop entrances."""

    def __init__(
        self,
        env: WorkshopEnv,
        policy: Callable[[WorkshopEnv, TensorDict], torch.Tensor],
        n_eval_rollouts: int = 5,
        max_steps: int = 120,
        max_map_side: int = 64,
        fps: int = 10,
        seed: int = 42,
        compare_bfs: bool = False,
        max_bfs_tiles: int = 250_000,
        exploration_policy: Callable | None = None,
        observation_view: Callable | None = None,
        q_values: Callable | None = None,
        entrance_value: Callable | None = None,
        stall_steps: int | None = None,
    ):
        if min(n_eval_rollouts, max_steps, max_map_side, fps, max_bfs_tiles) < 1:
            raise ValueError("Rollout count, evaluation limits, and frame rate must be positive")

        self.env = WorkshopEnv(
            nb_expand=env.nb_expand,
            device=torch.device("cpu"),
            max_step=max_steps,
            step_penalty=env.step_penalty,
            wall_penalty=env.wall_penalty,
            input_path=env.input_path,
        )
        self.policy = policy
        self.env.progress_weight = env.progress_weight
        self.exploration_policy = exploration_policy
        self.observation_view = observation_view
        self.q_value_source = q_values
        self.entrance_value = entrance_value
        self.stall_steps = stall_steps
        self.seed = seed
        self.fps = fps
        self.max_steps = max_steps
        self.maze = MazeMap(self.env, max_map_side)
        self.renderer = MazeRenderer()
        self.bfs_status = "disabled"
        self.bfs_distances = None
        self.bfs_best_steps = None
        self.start_rows = self._sample_start_rows(seed, n_eval_rollouts)
        family = "Sample" if env.input_path.name == "small_test_input.txt" else env.input_path.stem
        width = self.maze.width
        self.maze_title = f"{family} maze ({width:,} × {width:,}, expansion {env.nb_expand})"

        if compare_bfs:
            if self.maze.width**2 > max_bfs_tiles:
                self.bfs_status = "size_limit"
            else:
                self.bfs_status = "available"
                self.bfs_distances = self._compute_bfs_distances()
                entrances = self.bfs_distances[:, 0]
                reachable = entrances[entrances >= 0]
                if reachable.size:
                    self.bfs_best_steps = int(reachable.min())

    def evaluate(self, output_dir: Path, media: bool = True) -> EvaluationResult:
        output_dir.mkdir(parents=True, exist_ok=False)
        starts = self._rank_entrances(output_dir, media)
        rollouts = self._collect_rollouts(self.policy, media, starts)
        self._write_rollouts_csv(output_dir / "rollouts.csv", rollouts)

        successes = [rollout for rollout in rollouts if rollout.result.terminated]
        if media:
            self._save_media(output_dir, rollouts, successes, starts)
        return self._summarize(rollouts, successes)

    def _rank_entrances(self, output_dir: Path, media: bool) -> list[int]:
        if self.entrance_value is None:
            return self.start_rows

        candidates = sorted(set(self.start_rows))
        if self.maze.width <= 625:
            rows = np.arange(self.maze.width)
            open_tiles = self.maze.open_tiles(rows, np.array([0]))[:, 0]
            candidates = rows[open_tiles].tolist()

        scores = []
        with torch.inference_mode():
            for row in candidates:
                td = self.env.reset(start_row=row)
                value = float(self.entrance_value(self.env, td["obs"]))
                scores.append((row, value))
        scores.sort(key=lambda entry: entry[1], reverse=True)
        with (output_dir / "entrances.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["entrance_row", "learned_value", "selected"])
            for index, (row, value) in enumerate(scores):
                writer.writerow([row, value, index == 0])

        chosen = scores[0][0]
        if media:
            view = self.maze.camera((chosen, 0))
            figure = Figure(figsize=(8, 7), layout="constrained", facecolor=BACKGROUND)
            axis = figure.subplots()
            self.renderer.draw(axis, view, [(chosen, 0)])
            rows = [row for row, _ in scores if view.rows[0] <= row <= view.rows[-1]]
            for row in rows:
                x, y = view.project((row, 0))
                if row != chosen:
                    axis.scatter(x, y, color="#16745a", s=30, zorder=6)
            figure.suptitle(f"{self.maze_title}\nLearned entrance choice: row {chosen}", fontweight="bold")
            figure.savefig(output_dir / "entrance_choice.png", dpi=130)
        starts = [chosen] + [row for row in self.start_rows if row != chosen]
        return (starts + self.start_rows)[:len(self.start_rows)]

    def _collect_rollouts(self, policy, media: bool, starts) -> list[EvaluationRollout]:
        devices = []
        if torch.cuda.is_initialized():
            devices = list(range(torch.cuda.device_count()))
        with torch.random.fork_rng(devices=devices):
            torch.default_generator.manual_seed(self.seed)
            if devices:
                torch.cuda.manual_seed_all(self.seed)
            return [self._rollout(start_row, policy, media) for start_row in starts]

    def _save_media(self, output_dir: Path, rollouts, successes, starts) -> None:
        representative = min(successes, key=lambda rollout: rollout.result.steps, default=rollouts[0])
        self._save_route(output_dir / "route.png", representative)
        route_dir = output_dir / "routes"
        route_dir.mkdir()
        for index, rollout in enumerate(rollouts, start=1):
            self._save_route(route_dir / f"rollout_{index:02d}.png", rollout)
        self._q_cache = {}
        training = None
        if self.exploration_policy is not None:
            training = self._collect_rollouts(self.exploration_policy, True, starts)
            self._write_rollouts_csv(output_dir / "train_rollouts.csv", training)
        all_rollouts = rollouts if training is None else rollouts + training
        q_norm = self._q_normalization(all_rollouts)
        self._save_q_heatmap(output_dir / "q_values.png", representative.frames, q_norm)
        observation = representative.frames[0].observation
        if observation is not None:
            figure = Figure(figsize=(4, 4), layout="constrained", facecolor=BACKGROUND)
            figure.suptitle(self.maze_title, fontsize=10)
            axis = figure.subplots()
            self.renderer.draw_observation(axis, observation)
            figure.savefig(output_dir / "policy_view.png", dpi=130)
        self._record_video(output_dir / "eval.mp4", rollouts, q_norm, "Greedy evaluation")
        if training is not None:
            self._record_video(output_dir / "train.mp4", training, q_norm, "Exploratory policy")
        self._q_cache.clear()

    def _summarize(self, rollouts, successes) -> EvaluationResult:
        results = [rollout.result for rollout in rollouts]
        bfs_reachable = None
        if self.bfs_distances is not None:
            bfs_reachable = sum(result.bfs_start_steps is not None for result in results)
        best_moves = min((rollout.result.moves for rollout in successes), default=None)
        optimality = "unverified"
        if self.bfs_best_steps is not None:
            if best_moves is None:
                optimality = "exit not reached"
            elif best_moves == self.bfs_best_steps:
                optimality = "matches BFS optimum"
            else:
                optimality = "longer than BFS optimum"
        return EvaluationResult(
            n_eval_rollouts=len(rollouts),
            successful_rollouts=len(successes),
            success_rate=len(successes) / len(rollouts),
            mean_return=fmean(result.episode_return for result in results),
            mean_steps=fmean(result.steps for result in results),
            mean_wall_hits=fmean(result.wall_hits for result in results),
            best_successful_moves=best_moves,
            bfs_status=self.bfs_status,
            bfs_reachable_rollouts=bfs_reachable,
            bfs_best_steps=self.bfs_best_steps,
            max_col=max(result.max_col for result in results),
            max_progress=max(result.progress for result in results),
            maze_width=self.maze.width,
            optimality=optimality,
        )

    def _sample_start_rows(self, seed: int, count: int) -> list[int]:
        # Keep the original seeded entrance first and sample the others locally.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            td = self.env.reset()
        first_row, _ = self._position(td["obs"])

        rng = Random(seed)
        room_size = self.maze.room_size
        room_count = self.maze.width // room_size
        first_room = first_row // room_size
        other_rooms = rng.sample(range(room_count - 1), min(count - 1, room_count - 1))
        room_rows = [room + (room >= first_room) for room in other_rooms]
        while len(room_rows) < count - 1:
            remaining = count - 1 - len(room_rows)
            room_rows.extend(rng.sample(range(room_count), min(remaining, room_count)))

        starts = [first_row]
        for room in room_rows:
            top = room * room_size
            rows = np.arange(top, top + room_size, dtype=np.int64)
            open_left = self.maze.open_tiles(rows, np.array([0]))[:, 0]
            doors = rows[open_left].tolist()
            if not doors:
                raise ValueError(f"Workshop room at row {top} has no left entrance")
            starts.append(rng.choice(doors))
        return starts

    def _write_rollouts_csv(self, path: Path, rollouts: list[EvaluationRollout]) -> None:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["rollout", *asdict(rollouts[0].result)])
            writer.writeheader()
            for index, rollout in enumerate(rollouts, start=1):
                writer.writerow({"rollout": index, **asdict(rollout.result)})

    @torch.inference_mode()
    def _rollout(self, start_row: int, policy, media: bool) -> EvaluationRollout:
        td = self.env.reset(start_row=start_row)
        view = self._observation(td["obs"], media)
        frames = [RolloutFrame(self._position(td["obs"]), observation=view)]
        terminated = False
        truncated = False
        furthest_col = 0
        last_progress = 0
        stalled = False
        for step in range(1, self.max_steps + 1):
            action = policy(self.env, td["obs"])
            action_index = int(action)
            td = self.env.step(torch.tensor(action_index))
            frames.append(
                RolloutFrame(
                    position=self._position(td["obs"]),
                    total_return=frames[-1].total_return + float(td["reward"]),
                    action=action_index,
                    hit_wall=bool(td["info"]["hit_wall"]),
                    observation=self._observation(td["obs"], media),
                )
            )
            terminated = bool(td["terminated"])
            truncated = bool(td["truncated"])
            col = frames[-1].position[1]
            if col > furthest_col:
                furthest_col = col
                last_progress = step
            if self.stall_steps is not None and step - last_progress >= self.stall_steps:
                stalled = not (terminated or truncated)
                truncated = True
            if terminated or truncated:
                break

        start = frames[0].position
        end = frames[-1].position
        bfs_route = self._bfs_route(start)
        wall_hits = sum(frame.hit_wall for frame in frames)
        steps = len(frames) - 1
        bfs_status = self.bfs_status
        if bfs_status == "available" and bfs_route is None:
            bfs_status = "unreachable"
        max_col = max(frame.position[1] for frame in frames)

        result = RolloutResult(
            episode_return=frames[-1].total_return,
            steps=steps,
            moves=steps - wall_hits,
            wall_hits=wall_hits,
            terminated=terminated,
            truncated=truncated,
            stalled=stalled,
            start_row=start[0],
            start_col=start[1],
            end_row=end[0],
            end_col=end[1],
            bfs_status=bfs_status,
            bfs_start_steps=len(bfs_route) - 1 if bfs_route else None,
            max_col=max_col,
            progress=max_col / max(self.maze.width - 1, 1),
        )
        return EvaluationRollout(frames, result, bfs_route)

    def _observation(self, obs: TensorDict, media: bool) -> np.ndarray | None:
        if not media or self.observation_view is None:
            return None
        view = self.observation_view(self.env, obs)
        if isinstance(view, torch.Tensor):
            view = view.detach().cpu().numpy()
        view = np.asarray(view)
        return view.reshape(view.shape[-2:])

    def _position(self, obs: TensorDict) -> Position:
        row, col = self.env.convert_agent_pos_to_global_pos(obs["agent_pos"]).tolist()
        return row, col

    def _compute_bfs_distances(self) -> np.ndarray:
        width = self.maze.width
        coords = np.arange(width, dtype=np.int64)
        floor = self.maze.open_tiles(coords, coords)
        distances = np.full(floor.shape, -1, dtype=np.int32)
        distances[floor[:, -1], -1] = 0
        queue = deque((int(row), width - 1) for row in np.flatnonzero(floor[:, -1]))

        while queue:
            row, col = queue.popleft()
            next_distance = distances[row, col] + 1
            for dr, dc in DIRECTIONS:
                r, c = row + dr, col + dc
                if 0 <= r < width and 0 <= c < width and floor[r, c] and distances[r, c] < 0:
                    distances[r, c] = next_distance
                    queue.append((r, c))
        return distances

    def _bfs_route(self, start: Position) -> list[Position] | None:
        distances = self.bfs_distances
        if distances is None or distances[start] < 0:
            return None

        width = self.maze.width
        route = [start]
        while distances[route[-1]] > 0:
            row, col = route[-1]
            next_distance = distances[row, col] - 1
            for dr, dc in DIRECTIONS:
                r, c = row + dr, col + dc
                if 0 <= r < width and 0 <= c < width and distances[r, c] == next_distance:
                    route.append((r, c))
                    break
        return route

    def _q_values(self, view: MazeView) -> np.ndarray | None:
        if self.q_value_source is None:
            return None
        values = self.q_value_source(self.env, view)
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        return np.asarray(values)

    def _view_q_values(self, view: MazeView) -> np.ndarray | None:
        key = (int(view.rows[0]), int(view.cols[0]))
        if key not in self._q_cache:
            self._q_cache[key] = self._q_values(view)
        return self._q_cache[key]

    def _q_normalization(self, rollouts) -> Normalize | None:
        if self.q_value_source is None:
            return None
        minimum = float("inf")
        maximum = float("-inf")
        for rollout in rollouts:
            for frame in rollout.frames:
                view = self.maze.camera(frame.position)
                values = self._view_q_values(view)[view.floor]
                minimum = min(minimum, float(values.min()))
                maximum = max(maximum, float(values.max()))
        return self._normalize(minimum, maximum)

    def _normalize(self, minimum: float, maximum: float) -> Normalize:
        if minimum == maximum:
            minimum -= 0.5
            maximum += 0.5
        return Normalize(vmin=minimum, vmax=maximum)

    def _bfs_caption(self, result: RolloutResult) -> tuple[str, str]:
        if result.bfs_start_steps is not None:
            return f"BFS shortest route has {result.bfs_start_steps} moves", BFS
        if result.bfs_status == "unreachable":
            return "BFS found no route from this entrance", "#a03146"
        if result.bfs_status == "size_limit":
            return "BFS skipped because of map size", "#475569"
        return "BFS comparison off", "#475569"

    def _save_route(self, path: Path, rollout: EvaluationRollout) -> None:
        result = rollout.result
        route = [frame.position for frame in rollout.frames]
        view = self.maze.route_overview(route + (rollout.bfs_route or []))
        figure = Figure(figsize=(7, 7), layout="constrained", facecolor=BACKGROUND)
        axis = figure.subplots()
        self.renderer.draw(axis, view, route, reference=rollout.bfs_route)
        outcome = self._outcome(result)
        figure.suptitle(
            f"{self.maze_title}\nEntrance row {result.start_row}\n"
            f"{outcome} in {result.steps} actions, return {result.episode_return:.2f}",
            fontweight="bold",
        )
        baseline, color = self._bfs_caption(result)
        axis.set_title(baseline, loc="left", fontsize=10, color=color)
        figure.legend(
            handles=self.renderer.path_legend(show_bfs=rollout.bfs_route is not None),
            loc="outside lower center", ncol=4, frameon=False,
        )
        figure.savefig(path, dpi=130)

    def _outcome(self, result):
        if result.terminated:
            return "Exit reached"
        if result.stalled:
            return "Stopped after no progress"
        return "Time limit reached"

    def _save_q_heatmap(
        self, path: Path, frames: list[RolloutFrame], q_norm: Normalize | None
    ) -> None:
        if q_norm is None:
            return

        route = [frame.position for frame in frames]
        view = self.maze.camera(route[-1])
        values = self._view_q_values(view)

        figure = Figure(figsize=(7, 6), layout="constrained", facecolor=BACKGROUND)
        figure.suptitle(self.maze_title, fontweight="bold")
        axis = figure.subplots()
        image = self.renderer.draw(axis, view, route, q_values=values, q_norm=q_norm)
        figure.colorbar(image, ax=axis, label="Q-value", shrink=0.8)
        figure.savefig(path, dpi=130)

    def _record_video(
        self,
        path: Path,
        rollouts: list[EvaluationRollout],
        q_norm: Normalize | None,
        label: str,
    ) -> None:
        show_bfs = any(rollout.bfs_route is not None for rollout in rollouts)
        panels = 1 + int(q_norm is not None) + int(self.observation_view is not None)
        figure = Figure(figsize=(4.8 * panels + 2, 6.2), facecolor=BACKGROUND)
        FigureCanvasAgg(figure)
        maze_axis, q_axis, observation_axis = self._add_video_axes(figure, panels, q_norm)

        figure.text(0.055, 0.95, self.maze_title, fontsize=16, fontweight="bold")
        title = figure.text(0.055, 0.905, "", fontsize=12, fontweight="bold")
        caption = figure.text(0.055, 0.865, "", fontsize=10)
        baseline = figure.text(0.055, 0.825, "", fontsize=10)
        figure.legend(
            handles=self.renderer.path_legend(show_bfs=show_bfs), loc="lower center",
            bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False,
        )
        writer = FFMpegWriter(
            fps=self.fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2"],
        )

        with rc_context({"animation.ffmpeg_path": get_ffmpeg_exe()}):
            with writer.saving(figure, str(path), dpi=100):
                for index, rollout in enumerate(rollouts, start=1):
                    title.set_text(
                        f"{label} {index} of {len(rollouts)}    "
                        f"Entrance row {rollout.result.start_row}"
                    )
                    text, color = self._bfs_caption(rollout.result)
                    baseline.set_text(text)
                    baseline.set_color(color)
                    self._write_rollout_frames(
                        writer, maze_axis, q_axis, observation_axis, caption, rollout, q_norm
                    )

    def _add_video_axes(self, figure: Figure, panels: int, q_norm: Normalize | None):
        widths = [1] * panels
        if q_norm is not None:
            widths.append(0.06)
        grid = figure.add_gridspec(
            1, len(widths), width_ratios=widths,
            left=0.055, right=0.93, bottom=0.14, top=0.75, wspace=0.17,
        )
        maze_axis = figure.add_subplot(grid[0, 0])
        observation_axis = None
        if self.observation_view is not None:
            observation_axis = figure.add_subplot(grid[0, 1])
        q_axis = None
        if q_norm is not None:
            q_axis = figure.add_subplot(grid[0, panels - 1])
            color_axis = figure.add_subplot(grid[0, panels])
            scale = ScalarMappable(norm=q_norm, cmap="viridis")
            figure.colorbar(scale, cax=color_axis, label="Q-value")
        return maze_axis, q_axis, observation_axis

    def _write_rollout_frames(
        self,
        writer: FFMpegWriter,
        maze_axis: Axes,
        q_axis: Axes | None,
        observation_axis: Axes | None,
        caption: Text,
        rollout: EvaluationRollout,
        q_norm: Normalize | None,
    ) -> None:
        trail: list[Position] = []
        for step, frame in enumerate(rollout.frames):
            trail.append(frame.position)
            view = self.maze.camera(frame.position)
            bfs_route = rollout.bfs_route
            self.renderer.draw(
                maze_axis, view, trail, action=frame.action, blocked=frame.hit_wall,
                reference=bfs_route,
            )
            if q_axis is not None:
                values = self._view_q_values(view)
                self.renderer.draw(q_axis, view, trail, q_values=values, q_norm=q_norm)
            if observation_axis is not None:
                self.renderer.draw_observation(observation_axis, frame.observation)

            action = ACTION_NAMES[frame.action] if frame.action is not None else "Start"
            if frame.hit_wall:
                action += " blocked"
            if step == len(rollout.frames) - 1:
                action += f"    {self._outcome(rollout.result)}"
            row, col = frame.position
            caption.set_text(
                f"Step {step:03d}    {action}    Row {row}, column {col}    "
                f"Return {frame.total_return:.2f}"
            )
            writer.grab_frame()


class TabularMazeEvaluator(MazeEvaluator):
    """Show the greedy tabular policy and its best Q-value at each visible tile."""

    def __init__(
        self,
        env: WorkshopEnv,
        agent,
        n_eval_rollouts: int = 5,
        max_steps: int = 120,
        max_map_side: int = 64,
        fps: int = 10,
        seed: int = 42,
        compare_bfs: bool = False,
        max_bfs_tiles: int = 250_000,
        exploration_policy: Callable | None = None,
        stall_steps: int | None = None,
    ):
        self.agent = agent
        if exploration_policy is None:
            exploration_policy = self._exploratory_action
        super().__init__(
            env,
            self._greedy_action,
            n_eval_rollouts=n_eval_rollouts,
            max_steps=max_steps,
            max_map_side=max_map_side,
            fps=fps,
            seed=seed,
            compare_bfs=compare_bfs,
            max_bfs_tiles=max_bfs_tiles,
            exploration_policy=exploration_policy,
            entrance_value=self._entrance_value,
            stall_steps=stall_steps,
        )

    def _entrance_value(self, env, obs):
        state = self.agent.get_state(env, obs)
        return self.agent.q_values(state).max()

    def _greedy_action(self, env: WorkshopEnv, obs: TensorDict) -> torch.Tensor:
        state = self.agent.get_state(env, obs)
        return self.agent.get_action(state)

    def _exploratory_action(self, env: WorkshopEnv, obs: TensorDict) -> torch.Tensor:
        state = self.agent.get_state(env, obs)
        return self.agent.get_exploration_action(state)

    def _q_values(self, view: MazeView) -> np.ndarray:
        table = self.agent.Q
        if isinstance(table, dict):
            return np.array([
                [float(self.agent.q_values(int(row) * self.maze.width + int(col)).max())
                 for col in view.cols]
                for row in view.rows
            ])
        indices = view.rows[:, None] * self.maze.width + view.cols[None, :]
        indices = torch.as_tensor(indices, device=table.device)
        return table[indices].amax(dim=-1).cpu().numpy()

    def _q_normalization(self, rollouts) -> Normalize:
        table = self.agent.Q
        if isinstance(table, dict):
            values = [0.0, *(float(row.max()) for row in table.values())]
            return self._normalize(min(values), max(values))
        low, high = torch.aminmax(table.detach().amax(dim=1))
        return self._normalize(float(low), float(high))
