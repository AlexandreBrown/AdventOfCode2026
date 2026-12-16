"""Draw the saved goal-conditioned values and legal continuations of a room option."""

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patheffects import Normal, Stroke
from matplotlib.ticker import MaxNLocator

from inspect_recursive_policy import SIDES, _door
from recursive_options import DIRECTIONS


OUTLINE = "#14283e"


class LocalValueView:
    def __init__(self, figure, axis, env, inspection, side, route_only=False):
        self.inspection = inspection
        self.policy = inspection.policy
        self.room_size = env.room_size
        self.names = list(env.rooms_map)
        self.route_only = route_only
        self.routes = {}
        self.current_option = None
        self.option_start_step = 0
        exported = self.policy.get("primitive_goal_values")
        self.values = np.asarray(exported, dtype=float) if exported is not None else None
        maximum = float(np.nanmax(self.values)) if self.values is not None else 1
        self.scale = Normalize(0, max(1, maximum))
        self.palette = LinearSegmentedColormap.from_list(
            "goal_moves", ["#b9f4bb", "#65c6ce", "#7099da", "#bc7ad2", "#e79ac9"],
        )
        blank = np.full((side, side), np.nan)
        self.field = axis.imshow(blank, cmap=self.palette, norm=self.scale, interpolation="nearest", zorder=1)
        self.chosen, = axis.plot([], [], color="#ffc765", lw=3.0, solid_capstyle="round", zorder=5)
        self.chosen.set_path_effects([Stroke(linewidth=5.5, foreground=OUTLINE), Normal()])
        self.goal, = axis.plot([], [], marker="D", markersize=9, color="#dfffb8",
                               markeredgewidth=1.8, markeredgecolor=OUTLINE, linestyle="none", zorder=5)
        self.label = figure.text(0.883, 0.793, "", ha="right", fontsize=12, color="#ffc765", fontweight="bold")
        if self.values is not None:
            self._setup_scale(figure)

    def _setup_scale(self, figure):
        bar_axis = figure.add_axes((0.909, 0.302, 0.015, 0.417))
        bar = figure.colorbar(ScalarMappable(norm=self.scale, cmap=self.palette), cax=bar_axis,
                              ticks=MaxNLocator(nbins=5, integer=True))
        bar.outline.set_edgecolor("#48607a")
        bar.ax.tick_params(colors="#b6cbdd", labelsize=9, length=3)
        figure.text(0.918, 0.747, "Goal cost", color="#f2f8fb", ha="center", fontsize=10, fontweight="bold")
        figure.text(0.918, 0.732, "cell moves", color="#a1b9cc", ha="center", fontsize=8)
        figure.text(0.415, 0.254, "Gold: selected route", color="#ffc765", fontsize=10, fontweight="bold")
        figure.text(0.803, 0.254, "◆  Goal", color="#dfffb8", fontsize=10)

    def _active_option(self, step):
        number = max(1, step)
        move = self.inspection.step(number)
        event = move["hierarchy"][-1]
        if not event["option"].startswith("0/") and step < self.policy["moves"]:
            number = step + 1
            move = self.inspection.step(number)
            event = move["hierarchy"][-1]
        depth, template, entry, goal = map(int, event["option"].split("/"))
        if depth:
            return None

        origin = tuple(value - value % self.room_size for value in move["from"])
        index = event["decision"] - int(step < number)
        key = event["option"]
        if key not in self.routes:
            row, col = _door(entry, self.room_size)
            route = [(row, col)]
            for action in self.policy["options"][key]["actions"]:
                dr, dc = DIRECTIONS[action["move"]]
                row, col = row + dr, col + dc
                route.append((row, col))
            self.routes[key] = route
        return key, template, goal, origin, self.routes[key][index:]

    def draw(self, view, step):
        active = self._active_option(step)
        if active is None:
            self.field.set_visible(False)
            self.chosen.set_data([], [])
            self.goal.set_data([], [])
            self.label.set_text("Doorway crossing")
            self.current_option = None
            return

        key, template, goal, origin, route = active
        context = key, origin
        if context != self.current_option:
            self.current_option = context
            self.option_start_step = step
        points = [self._project(view, origin, cell) for cell in route]
        self.chosen.set_linewidth(4.2 if step - self.option_start_step < 4 else 3.0)
        self.chosen.set_data(*zip(*points))
        self.goal.set_data([points[-1][0]], [points[-1][1]])
        label = f"{SIDES[goal].title()} goal"
        if not self.route_only:
            label = f"Room {self.names[template]}  /  {label}"
        if self.values is not None:
            values = self.values[template, goal]
            label += f"  /  {int(values[route[0]])} moves"
            if self.route_only:
                selected = np.full_like(values, np.nan)
                route_rows, route_cols = zip(*route)
                selected[route_rows, route_cols] = values[route_rows, route_cols]
                values = selected
            self._draw_field(view, origin, values)
        self.label.set_text(label)
        return points[1] if len(points) > 1 else None

    def _project(self, view, origin, cell):
        row, col = cell
        return view.project((origin[0] + row, origin[1] + col))

    def _draw_field(self, view, origin, values):
        rows = view.rows - origin[0]
        cols = view.cols - origin[1]
        room = self.room_size
        same_room = ((0 <= rows) & (rows < room))[:, None] & ((0 <= cols) & (cols < room))[None, :]
        cropped = values[rows.clip(0, room - 1)[:, None], cols.clip(0, room - 1)[None, :]]
        self.field.set_data(np.where(same_room & view.floor, cropped, np.nan))
        self.field.set_visible(True)
