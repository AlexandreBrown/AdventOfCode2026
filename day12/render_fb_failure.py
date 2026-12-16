"""Replay a saved Forward–Backward failure with the maze and greedy action scores."""

import argparse
import csv
from pathlib import Path

from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle
import torch

from curriculum import MazeStage
from forward_backward import ForwardBackwardAgent
from maze_rendering import ACTION_NAMES, MazeMap


BACKGROUND = "#0b1625"
WALL = "#23374b"
FLOOR = "#d9e5ee"
TEXT = "#f2f8fb"
MUTED = "#a1b9cc"
ROUTE = "#1eb9c5"
CHOICE = "#ffc765"
LOOP = "#f8a6ab"
FPS = 18


@torch.inference_mode()
def replay(env, checkpoint, steps):
    agent = ForwardBackwardAgent(env.nb_levels, 9, "mlp", "cpu", mask_walls=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    agent.network.load_state_dict(saved["model"])
    agent.task.copy_(saved["task"])
    td = env.reset(start_row=env.max_grid_size // 2)
    positions, values, actions = [], [], []
    furthest, cycle = [], None
    seen = {}
    hits = 0
    for step in range(steps + 1):
        obs = td["obs"]
        row, col = env.convert_agent_pos_to_global_pos(obs["agent_pos"]).tolist()
        position = (col, row)
        positions.append(position)
        furthest.append(max(col, furthest[-1] if furthest else 0))
        if cycle is None and position in seen:
            cycle = seen[position], step
        seen.setdefault(position, step)
        state = agent.get_state(env, obs)
        scores = agent.get_q_values(state)
        action = int(scores.argmax())
        values.append([float(q) if legal else None for q, legal in zip(scores, state["legal"], strict=True)])
        actions.append(action)
        if step < steps:
            td = env.step(torch.tensor(action))
            hits += int(td["info"]["hit_wall"])
            if td["terminated"]:
                raise ValueError("The selected checkpoint reached the exit")
    return positions, values, actions, furthest, cycle, hits


class FailureVideo:
    def __init__(self, grid, trace, seed, checkpoint_s):
        self.positions, self.values, self.actions, self.furthest, self.cycle, _ = trace
        self.last = len(self.positions) - 1
        self.figure = Figure(figsize=(14, 9), dpi=100, facecolor=BACKGROUND)
        FigureCanvasAgg(self.figure)
        self.figure.text(.06, .941, "ADVENT OF CODE  /  DAY 12", color=ROUTE, size=12, weight="bold")
        self.figure.text(.06, .878, "When the greedy policy gets stuck", color=TEXT, size=30, weight="bold")
        self.figure.text(.061, .831, f"Forward–Backward  /  125 × 125 maze  /  Seed {seed}  /  {checkpoint_s}s checkpoint",
                         color=MUTED, size=14)
        self.overview = self._maze(grid, [.06, .245, .36, .54], "Entire maze",
                                   palette=("#172a3d", "#7d98ae"))
        self.local = self._maze(grid, [.44, .245, .36, .54], "Local view")
        cols, rows = zip(*self.positions, strict=True)
        left, right = max(-.5, min(cols) - 3.5), max(cols) + 3.5
        top, bottom = min(rows) - 3.5, max(rows) + 3.5
        self.local.set(xlim=(left, right), ylim=(bottom, top))
        self.overview.add_patch(Rectangle((left, top), right-left, bottom-top,
                                          fill=False, edgecolor=CHOICE, linewidth=1.7))
        exit_row = grid.shape[0] // 2
        self.overview.plot(grid.shape[1] - 1, exit_row, marker="D", ms=7, color="#70e3a9", clip_on=False)
        self.overview.annotate("Exit", (grid.shape[1] - 1, exit_row), xytext=(-8, -10),
                               textcoords="offset points", ha="right", va="top", color=TEXT, fontsize=9,
                               bbox={"facecolor": BACKGROUND, "edgecolor": "none", "pad": 2})
        self.lines = [axis.plot([], [], lw=2.8, color=ROUTE, solid_capstyle="round", zorder=4)[0]
                      for axis in (self.overview, self.local)]
        self.agents = [axis.plot([], [], marker="o", ms=7, color=CHOICE, markeredgecolor=BACKGROUND, zorder=7)[0]
                       for axis in (self.overview, self.local)]
        self.loop, = self.local.plot([], [], color=LOOP, lw=5.5, solid_capstyle="round", alpha=.78, zorder=5)
        self.arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=14,
                                     lw=2.4, color=CHOICE, shrinkA=5, shrinkB=0, zorder=8)
        self.local.add_patch(self.arrow)
        self.figure.text(.805, .663, "Greedy scores", color=TEXT, weight="bold", size=12)
        self.figure.text(.805, .630, "Q(s, a) for this task", color=MUTED, size=10)
        self.score_labels = [self.figure.text(.805, .580 - .043 * i, "", color=MUTED, size=11)
                             for i in range(4)]
        self.phase = self.figure.text(.06, .167, "", color=TEXT, weight="bold", size=20)
        self.detail = self.figure.text(.061, .118, "", color=MUTED, size=12)
        self.stats = self.figure.text(.061, .064, "", color=TEXT, size=12, weight="bold")
        rail = self.figure.add_axes([.061, .04, .878, .008])
        rail.set(xlim=(0, self.last), ylim=(0, 1))
        rail.axis("off")
        rail.add_patch(Rectangle((0, 0), self.last, 1, color="#2b455a", ec="none"))
        self.progress = Rectangle((0, 0), 0, 1, color=ROUTE, ec="none")
        rail.add_patch(self.progress)

    def _maze(self, grid, rect, title, palette=(WALL, FLOOR)):
        axis = self.figure.add_axes(rect)
        axis.set_title(title, color=TEXT, fontsize=13, loc="left", pad=9, weight="bold")
        axis.imshow(grid, cmap=ListedColormap(palette), vmin=0, vmax=1,
                    interpolation="nearest", origin="upper")
        axis.set(xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_color("#425e78")
        return axis

    def frame(self, step, skip=False, final=False):
        x, y = self.positions[step]
        cols, rows = zip(*self.positions[:step+1], strict=True)
        for line, agent in zip(self.lines, self.agents, strict=True):
            line.set_data(cols, rows)
            agent.set_data([x], [y])
        start, repeat = self.cycle
        if step >= repeat:
            self.loop.set_data(*zip(*self.positions[start:repeat], strict=True))
        else:
            self.loop.set_data([], [])
        for index, (label, score) in enumerate(zip(self.score_labels, self.values[step], strict=True)):
            value = f"{score:+.2f}" if score is not None else "wall"
            label.set_text(f"{ACTION_NAMES[index]:<6}  {value:>6}")
            label.set_color(CHOICE if index == self.actions[step] and not final else MUTED)
        self.arrow.set_visible(step < self.last)
        if step < self.last:
            next_x, next_y = self.positions[step + 1]
            self.arrow.set_positions((x, y), (x + .75 * (next_x-x), y + .75 * (next_y-y)))
        if final:
            title, detail = "✕ Exit unreached", "The policy is still alternating between the same two cells at the evaluation limit."
        elif skip:
            title, detail = "Fast-forward through the loop", "The rest of the rollout repeats the same two cell moves."
        elif step >= repeat:
            title, detail = "A two-cell loop", "Returning to the same tile produces the same greedy choice."
        else:
            title, detail = "Following the greedy policy", "Gold shows the next action. Teal shows the path already taken."
        self.phase.set_text(title)
        self.phase.set_color(LOOP if step >= repeat else TEXT)
        self.detail.set_text(detail)
        self.stats.set_text(f"Move {step} / {self.last}     |     Furthest column {self.furthest[step]} / 124")
        self.progress.set_width(step)

    def write(self, path, poster):
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        with writer.saving(self.figure, path, self.figure.dpi):
            self._hold(writer, 0, FPS)
            last_regular = self.cycle[1] + 7
            for step in range(1, last_regular + 1):
                self._hold(writer, step, 6)
            self.frame(last_regular, skip=True)
            for _ in range(2 * FPS):
                writer.grab_frame(facecolor=BACKGROUND)
            for step in range(self.last - 3, self.last):
                self._hold(writer, step, 6)
            self.frame(self.last, final=True)
            for _ in range(3 * FPS):
                writer.grab_frame(facecolor=BACKGROUND)
        self.frame(self.cycle[1] + 1)
        self.figure.savefig(poster, dpi=self.figure.dpi, facecolor=BACKGROUND)

    def _hold(self, writer, step, frames):
        self.frame(step)
        for _ in range(frames):
            writer.grab_frame(facecolor=BACKGROUND)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Saved 125 × 125 FB benchmark run folder")
    parser.add_argument("--checkpoint", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with (args.run / "checkpoints.csv").open(encoding="utf-8", newline="") as stream:
        record = next(row for row in csv.DictReader(stream) if int(row["checkpoint_s"]) == args.checkpoint)
    env = MazeStage("sample", 1).build_env("cpu", None)
    data = replay(env, args.run / record["checkpoint"] / "weights.pt", int(record["eval_steps"]))
    _, _, _, furthest, cycle, hits = data
    if (record["reached_exit"] != "False" or furthest[-1] != int(record["furthest_column"])
            or hits != int(record["wall_hits"]) or cycle is None
            or any(p != data[0][i - (cycle[1] - cycle[0])] for i, p in enumerate(data[0]) if i >= cycle[1])):
        raise ValueError("Replay does not match the stored failure and repeat cycle")
    grid = MazeMap(env, 125).camera((62, 0)).floor
    render = FailureVideo(grid, data, int(args.run.name), args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render.write(args.output, args.output.with_name(f"{args.output.stem}-cover.png"))
    print(f"Verified {len(furthest) - 1} moves, furthest column {furthest[-1]}, repeated position on moves {cycle}")


if __name__ == "__main__":
    main()
