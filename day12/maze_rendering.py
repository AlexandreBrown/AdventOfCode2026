from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

from env import WorkshopEnv

Position = tuple[int, int]
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTION_NAMES = ("Up", "Right", "Down", "Left")

BACKGROUND = "#f4f7fc"
FLOOR = "#e3edf8"
WALL = "#192842"
ROUTE = "#146eaa"
BFS = "#9639a6"
START = "#187455"
AGENT = "#f2a139"


@dataclass(frozen=True)
class MazeView:
    rows: np.ndarray
    cols: np.ndarray
    floor: np.ndarray
    stride: int = 1

    def project(self, position: Position) -> Position:
        row, col = position
        x = (col - int(self.cols[0])) // self.stride
        y = (row - int(self.rows[0])) // self.stride
        return x, y


class MazeMap:
    """Read bounded regions from the room templates without expanding the maze."""

    def __init__(self, env: WorkshopEnv, max_side: int):
        self.width = env.max_grid_size
        self.max_side = max_side
        self.room_size = env.room_size
        self.start_room = env.init_room_id
        self.blueprint_powers = env.powers[:-1, 0].tolist()
        self.blueprints = env.rooms_recursive_blueprints.cpu().numpy()
        self.rooms = env.rooms_instance.cpu().numpy()

    def open_tiles(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        room = self._room_at(rows, cols, self.blueprint_powers)
        return self.rooms[room, rows[:, None] % self.room_size, cols[None, :] % self.room_size]

    def _room_at(self, rows: np.ndarray, cols: np.ndarray, powers: list[int]):
        row_grid = rows[:, None]
        col_grid = cols[None, :]
        room = self.start_room
        for power in powers:
            row = (row_grid // power) % self.room_size
            col = (col_grid // power) % self.room_size
            room = self.blueprints[room, row, col]
        return room

    def camera(self, position: Position) -> MazeView:
        side = min(self.width, self.max_side)
        row, col = position
        top = min(max(0, row - side // 2), self.width - side)
        left = min(max(0, col - side // 2), self.width - side)
        return self._view(top, top + side, left, left + side, stride=1)

    def route_overview(self, route: list[Position]) -> MazeView:
        if self.width <= self.max_side:
            return self.camera(route[-1])

        rows, cols = zip(*route)
        top = max(0, min(rows) - 2)
        bottom = min(self.width, max(rows) + 3)
        left = max(0, min(cols) - 2)
        right = min(self.width, max(cols) + 3)
        span = max(bottom - top, right - left)
        stride = (span + self.max_side - 1) // self.max_side
        return self._view(top, bottom, left, right, stride)

    def _view(self, top: int, bottom: int, left: int, right: int, stride: int) -> MazeView:
        rows = np.arange(top, bottom, stride, dtype=np.int64)
        cols = np.arange(left, right, stride, dtype=np.int64)
        floor = self.open_tiles(rows, cols)
        return MazeView(rows, cols, floor, stride)


class MazeRenderer:
    def draw_observation(self, axis: Axes, floor: np.ndarray) -> None:
        axis.clear()
        rows, cols = floor.shape
        axis.imshow(
            floor, cmap=ListedColormap([WALL, FLOOR]), vmin=0, vmax=1,
            interpolation="nearest",
        )
        center_row, center_col = rows // 2, cols // 2
        axis.scatter(center_col, center_row, marker="s", s=68, color=AGENT, edgecolor=WALL)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"Policy view ({rows} by {cols})", loc="left", fontweight="bold")

    def path_legend(self, show_bfs: bool) -> list[Line2D]:
        paths = [Line2D([], [], color=ROUTE, linewidth=2.5, label="Policy route")]
        if show_bfs:
            paths.append(Line2D([], [], color=BFS, linewidth=4, label="BFS route"))
        for label, color in (("Entrance", START), ("Agent", AGENT)):
            paths.append(
                Line2D([], [], marker="s", color=color, linestyle="none", label=label)
            )
        return paths

    def draw(
        self,
        ax: Axes,
        view: MazeView,
        route: list[Position],
        action: int | None = None,
        blocked: bool = False,
        q_values: np.ndarray | None = None,
        q_norm: Normalize | None = None,
        reference: list[Position] | None = None,
    ):
        ax.clear()
        ax.set_facecolor(WALL)
        if q_values is None:
            image = ax.imshow(
                view.floor, cmap=ListedColormap([WALL, FLOOR]), vmin=0, vmax=1,
                interpolation="nearest",
            )
            ax.set_title("Workshop", loc="left", fontweight="bold")
        else:
            values = np.ma.array(q_values, mask=~view.floor)
            image = ax.imshow(values, cmap="viridis", norm=q_norm, interpolation="nearest")
            ax.set_title("Highest Q-value per tile", loc="left", fontweight="bold")

        if reference:
            x, y = zip(*(view.project(pos) for pos in reference))
            ax.plot(x, y, color=BFS, linewidth=5, alpha=0.85, zorder=2)

        x, y = zip(*(view.project(pos) for pos in route))
        line, = ax.plot(x, y, color=ROUTE, linewidth=2, zorder=3)
        if q_values is not None:
            line.set_path_effects([Stroke(linewidth=3.5, foreground=FLOOR), Normal()])
        ax.scatter(x[0], y[0], marker="s", s=38, color=START, edgecolor="white", zorder=4)
        ax.scatter(
            x[-1], y[-1], marker="s", s=68, color=AGENT,
            edgecolor=WALL, linewidth=1.3, zorder=5,
        )

        if action is not None:
            dr, dc = DIRECTIONS[action]
            source_x, source_y = x[-2], y[-2]
            arrow_color = "#ed4b52" if blocked else "#f2a139"
            ax.annotate(
                "",
                xy=(source_x + dc * 0.82, source_y + dr * 0.82),
                xytext=(source_x + dc * 0.17, source_y + dr * 0.17),
                arrowprops={"arrowstyle": "-|>", "color": arrow_color, "lw": 2},
                zorder=6,
            )

        ax.set_xlim(-0.5, len(view.cols) - 0.5)
        ax.set_ylim(len(view.rows) - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#a5b4cb")
        if view.stride > 1:
            ax.set_xlabel(f"Map sampled every {view.stride:,} tiles")
        return image
