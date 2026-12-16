"""Make a short full-input replay with real tile walls and a doorway map."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from imageio_ffmpeg import get_ffmpeg_exe
from matplotlib import rc_context
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from env import WorkshopEnv
from inspect_recursive_policy import PolicyInspection, SIDES, greedy_rollout
from local_value_view import LocalValueView
from maze_rendering import MazeMap
from recursive_options import DIRECTIONS


BACKGROUND = "#0b1625"
WALL = "#162c44"
FLOOR = "#e5f0f6"
TEXT = "#f2f8fb"
MUTED = "#a1b9cc"
PASSAGE = "#6a859c"
ROUTE = "#1eb9c5"
CHOICE = "#ffc765"
ALTERNATIVE = "#c8a8ff"
SUCCESS = "#69e6a9"
PLAYBACK_FPS = 12
NORMAL_SECONDS = 30
FAST_FORWARD_SECONDS = 10
EXIT_HOLD_SECONDS = 5
FADE_LEVELS = (0.28, 0.68, 1.0)


def _port(row, col, side):
    dr, dc = DIRECTIONS[side]
    return col + 0.5 * dc, row + 0.5 * dr


def _junction(row, col, doors):
    if len(doors) == 2:
        dr = sum(DIRECTIONS[side][0] for side in doors)
        dc = sum(DIRECTIONS[side][1] for side in doors)
        return col + 0.22 * dc, row + 0.22 * dr
    if len(doors) == 1:
        dr, dc = DIRECTIONS[doors[0]]
        return col + 0.30 * dc, row + 0.30 * dr
    return col, row


class DoorwayMap:
    """Draw connected doors in each region as a schematic of the learned graph."""

    def __init__(self, env, policy):
        self.side = env.room_size
        self.cells = policy.get("root_blueprint")
        if self.cells is None:
            self.cells = env.rooms_recursive_blueprints[env.init_room_id].tolist()
        self.connections = policy.get("root_child_doorways")
        if self.connections is None:
            self.connections = self._recorded_connections(policy, len(env.rooms_map))

    def _recorded_connections(self, policy, template_count):
        # Older exports contain the selected options rather than every reachable pair.
        child_depth = policy["root_option"][0] - 1
        groups = [[{side} for side in range(4)] for _ in range(template_count)]
        for key in policy["options"]:
            depth, template, start, goal = map(int, key.split("/"))
            if depth == child_depth:
                group = groups[template][start] | groups[template][goal]
                for side in group:
                    groups[template][side] = group
        return [[sorted(group) for group in template] for template in groups]

    def corridors(self):
        for row, line in enumerate(self.cells):
            for col, template in enumerate(line):
                for side in range(4):
                    doors = self.connections[template][side]
                    yield _port(row, col, side), _junction(row, col, doors)

    def action_path(self, record):
        row, col = record["start_row"], record["start_col"]
        start = SIDES.index(record["start_door"])
        end = SIDES.index(record["end_door"])
        first = _port(row, col, start)
        last = _port(record["end_row"], record["end_col"], end)
        if record["kind"] == "seam crossing":
            return first, last
        doors = self.connections[self.cells[row][col]][start]
        if end not in doors:
            raise ValueError("The chosen doorway must be connected on the overview")
        return first, _junction(row, col, doors), last


class RouteComparison:
    """Trace a different root route using the saved greedy action and cost tables."""

    def __init__(self, policy, doorway_map):
        self.table = policy.get("root_greedy_actions", [])
        self.doorway_map = doorway_map
        self.size = doorway_map.side
        self.exit = (self.size // 2, self.size - 1, SIDES.index("east"))

    def alternative(self, choices, record, selected_paths):
        if not self.table:
            return None
        start = (record["start_row"], record["start_col"], SIDES.index(record["start_door"]))
        chosen_edges = {frozenset(edge) for path in selected_paths for edge in zip(path, path[1:])}
        reachable = [choice for choice in choices
                     if not choice["selected"] and choice["estimated_remaining_moves"] is not None]
        for choice in sorted(reachable, key=lambda candidate: candidate["estimated_remaining_moves"]):
            path = self._follow(start, choice)
            if path is None:
                continue
            branches = [edge for segment in path for edge in zip(segment, segment[1:])
                        if frozenset(edge) not in chosen_edges]
            if branches:
                return choice, branches
        return None

    def _follow(self, start, first_action):
        state, action = start, first_action
        paths = []
        cost = 0
        for _ in self.table:
            row, col, door = state
            destination = self._destination(state, action)
            next_row, next_col, next_door = destination
            paths.append(self.doorway_map.action_path({
                "start_row": row, "start_col": col, "start_door": SIDES[door],
                "end_row": next_row, "end_col": next_col, "end_door": SIDES[next_door],
                "kind": "room option" if action["kind"] == "option" else "seam crossing",
            }))
            cost += action["duration"]
            if destination == start and cost == 2 and first_action["kind"] == "move":
                return None
            if destination == self.exit:
                if cost != first_action["estimated_remaining_moves"]:
                    raise ValueError("The alternate route does not match its saved cost")
                return paths
            state = destination
            action = self.table[4 * (next_row * self.size + next_col) + next_door]
            if action is None:
                break
        raise ValueError("The alternate route did not reach the east exit")

    def _destination(self, state, action):
        row, col, _ = state
        side = action["side"]
        if action["kind"] == "option":
            return row, col, side
        dr, dc = DIRECTIONS[side]
        return row + dr, col + dc, (side + 2) % 4


def _scenes(total):
    opening_moves = (NORMAL_SECONDS - 1) * PLAYBACK_FPS // 2
    closing_moves = (NORMAL_SECONDS - EXIT_HOLD_SECONDS) * PLAYBACK_FPS // 2
    return (
        ("Enter through the west door", "Consecutive moves from the start of the crossing.", 1, opening_moves),
        ("Approach the east exit", "The final consecutive moves of the crossing.",
         total - closing_moves + 1, closing_moves),
    )


def replay_window(env, inspection, first, last):
    policy = inspection.policy
    env.reset(start_row=policy["entrance_row"])
    position = inspection.step(first)["from"]
    if first > 1:
        env.agent_pos = env.compute_local_pos_from_global_pos(torch.tensor(position, device=env.device))
        env.current_mundane_room_id = env._get_mundane_room_id(env.agent_pos)

    moves = []
    for number in range(first, last + 1):
        decision = inspection.step(number)
        action = SIDES.index(decision["direction"])
        result = env.step(torch.tensor(action, device=env.device))
        destination = tuple(env.convert_agent_pos_to_global_pos(result["obs"]["agent_pos"]).tolist())
        if (position != decision["from"] or destination != decision["to"]
                or bool(result["info"]["hit_wall"]) or bool(result["terminated"]) != (number == policy["moves"])):
            raise ValueError(f"Simulator disagrees with the policy at move {number}")
        moves.append({"step": number, "direction": decision["direction"],
                      "from_row": position[0], "from_col": position[1],
                      "to_row": destination[0], "to_col": destination[1]})
        position = destination
    return moves


class SocialReplay:
    def __init__(self, env, inspection, doorway_map, trace, fps, route_only=False):
        self.env = env
        self.inspection = inspection
        self.policy = inspection.policy
        self.trace = trace
        self.fps = fps
        self.route_only = route_only
        self.times = [record["cumulative_moves"] for record in trace]
        self.option_paths = [doorway_map.action_path(record) for record in trace]
        comparison = RouteComparison(self.policy, doorway_map)
        self.comparisons = [comparison.alternative(choices, record, self.option_paths[index:])
                            for index, (choices, record) in enumerate(zip(self.policy["root_decisions"], trace))]
        self.camera = MazeMap(env, 15)
        self.figure = Figure(figsize=(10.8, 10.8), dpi=100, facecolor=BACKGROUND)
        FigureCanvasAgg(self.figure)
        self.overview = self.figure.add_axes((0.055, 0.408, 0.325, 0.325))
        self.local = self.figure.add_axes((0.415, 0.278, 0.48, 0.48))
        self._setup_overview(doorway_map)
        self._setup_local()
        self.local_values = LocalValueView(
            self.figure, self.local, env, inspection, len(self.view.rows), route_only
        )
        self._setup_text()
        self._setup_fast_forward()
        self.tile_position = None
        self.fast_moves = 0

    def _setup_overview(self, doorway_map):
        side = doorway_map.side
        corridors = [] if self.route_only else list(doorway_map.corridors())
        self.overview.set_facecolor("#111e2e")
        borders = [index - 0.5 for index in range(side + 1)]
        self.overview.hlines(borders, -0.5, side - 0.5, linewidth=0.4, color="#294058")
        self.overview.vlines(borders, -0.5, side - 0.5, linewidth=0.4, color="#294058")
        self.overview.add_collection(LineCollection(corridors, colors=PASSAGE,
                                                    linewidths=1.7, capstyle="round", joinstyle="round"))
        self.travelled, = self.overview.plot([], [], color=ROUTE, lw=2.6, zorder=4)
        self.remaining, = self.overview.plot([], [], color=CHOICE, lw=1.6, alpha=0.78, zorder=4)
        self.selected, = self.overview.plot([], [], color=CHOICE, lw=3.1, zorder=5)
        self.alternative = LineCollection([], colors=ALTERNATIVE, linewidths=2.15,
                                          linestyles=(0, (2.4, 1.4)), zorder=5)
        self.overview.add_collection(self.alternative, autolim=False)
        self._style_axes(self.overview, side)
        self._setup_fork(corridors)

    def _setup_fork(self, corridors):
        self.fork = self.overview.inset_axes((0.57, 0.57, 0.41, 0.41), zorder=9)
        self.fork.set_facecolor("#111e2e")
        self.fork.set(xticks=[], yticks=[], aspect="equal")
        for spine in self.fork.spines.values():
            spine.set_color("#7a6797")
        self.fork.text(0.06, 0.89, "DOORWAY FORK", transform=self.fork.transAxes, color=TEXT,
                       fontsize=6.5, fontweight="bold", zorder=8,
                       bbox={"facecolor": "#111e2e", "edgecolor": "none", "pad": 1.9})
        self.fork.add_collection(LineCollection(corridors, colors=PASSAGE, linewidths=1.5,
                                               capstyle="round", joinstyle="round"))
        self.fork_chosen, = self.fork.plot([], [], color=CHOICE, lw=2.6, zorder=4)
        self.fork_alternate = LineCollection([], colors=ALTERNATIVE, linewidths=2.4,
                                             linestyles=(0, (2.4, 1.4)), zorder=5)
        self.fork.add_collection(self.fork_alternate, autolim=False)
        self.fork.set_visible(False)

    def _draw_fork(self, index, branches, remaining):
        record = self.trace[index]
        row, col = record["start_row"], record["start_col"]
        self.fork.set(xlim=(col - 1.35, col + 1.35), ylim=(row + 1.35, row - 1.35))
        self.fork_chosen.set_data(*zip(*remaining))
        self.fork_alternate.set_segments(branches)
        self.fork.set_visible(True)

    def _setup_local(self):
        self.view = self.camera.camera((self.policy["entrance_row"], 0))
        self.tile_image = self.local.imshow(self.view.floor & (not self.route_only), cmap=ListedColormap([WALL, FLOOR]),
                                            vmin=0, vmax=1, interpolation="nearest")
        self.trail, = self.local.plot([], [], color="#16878d", lw=3.5, solid_capstyle="round", zorder=3)
        self.agent, = self.local.plot([], [], marker="o", markersize=13, markeredgewidth=1.8,
                                      color=CHOICE, markeredgecolor=BACKGROUND, zorder=8)
        self.arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=17,
                                     color=CHOICE, lw=2.7, shrinkA=0, shrinkB=0, zorder=7)
        self.local.add_patch(self.arrow)
        self._style_axes(self.local, len(self.view.rows))
        if self.route_only:
            side = len(self.view.rows)
            borders = [index - 0.5 for index in range(side + 1)]
            self.local.hlines(borders, -0.5, side - 0.5, linewidth=0.5, color="#294058")
            self.local.vlines(borders, -0.5, side - 0.5, linewidth=0.5, color="#294058")

    def _style_axes(self, axis, side):
        axis.set(xlim=(-0.5, side - 0.5), ylim=(side - 0.5, -0.5), aspect="equal", xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_color("#385069")

    def _setup_text(self):
        label = self.figure.text
        label(0.055, 0.947, "ADVENT OF CODE   /   DAY 12", color=ROUTE, fontsize=13, fontweight="bold")
        label(0.055, 0.887, "A maze 6.13 trillion tiles wide", color=TEXT, fontsize=35, fontweight="bold")
        method = self.policy.get("replay_label", "Recursive options")
        label(0.055, 0.838, f"19¹⁰ × 19¹⁰ tiles    /    {method}", color=MUTED, fontsize=15)
        label(0.055, 0.754, "Region doorways", color=TEXT, fontsize=15, fontweight="bold")
        label(0.415, 0.793, "Local view", color=TEXT, fontsize=16, fontweight="bold")
        overview_label = "Routes compared by the policy" if self.route_only else "Door connections from the saved policy"
        label(0.055, 0.379, overview_label, color=MUTED, fontsize=10)
        self.cost_label = label(0.055, 0.349, "ESTIMATED TOTAL CROSSING", color=MUTED, fontsize=10, fontweight="bold")
        self.decision = label(0.055, 0.321, "", color=CHOICE, fontsize=15, fontweight="bold")
        self.decision_cost = label(0.055, 0.294, "", color=CHOICE, fontsize=12)
        self.other = label(0.055, 0.258, "", color=ALTERNATIVE, fontsize=15, fontweight="bold")
        self.other_cost = label(0.055, 0.231, "", color=ALTERNATIVE, fontsize=11)
        self.heading = label(0.055, 0.184, "", color=TEXT, fontsize=24, fontweight="bold")
        self.caption = label(0.055, 0.141, "", color=MUTED, fontsize=14)
        self.counter = label(0.055, 0.078, "", color=TEXT, fontsize=14, fontweight="bold")
        self.mode = label(0.945, 0.078, "", color=ROUTE, fontsize=11, ha="right", fontweight="bold")
        self.figure.add_artist(Rectangle((0.055, 0.047), 0.89, 0.009, color="#294058",
                                         transform=self.figure.transFigure))
        self.progress = Rectangle((0.055, 0.047), 0, 0.009, color=ROUTE, transform=self.figure.transFigure)
        self.figure.add_artist(self.progress)

    def _setup_fast_forward(self):
        x, y, width, height = self.local.get_position().bounds
        center_x, center_y = x + width / 2, y + height / 2
        self.fade = Rectangle((x, y), width, height, facecolor=BACKGROUND, edgecolor="none",
                              alpha=0, transform=self.figure.transFigure, zorder=7)
        self.figure.add_artist(self.fade)
        self.speed_badge = [Circle((center_x, center_y), 0.038, facecolor=BACKGROUND,
                                   edgecolor=CHOICE, linewidth=1.15, alpha=0.82,
                                   transform=self.figure.transFigure, zorder=8)]
        for offset in (-0.017, 0.001):
            left = center_x + offset
            icon = Polygon([(left, center_y - 0.012), (left + 0.019, center_y),
                            (left, center_y + 0.012)], facecolor=CHOICE, edgecolor="none",
                           transform=self.figure.transFigure, zorder=9)
            self.speed_badge.append(icon)
        for artist in self.speed_badge:
            artist.set_visible(False)
            self.figure.add_artist(artist)

    def _root_decision(self, step):
        index = min(bisect_right(self.times, step), len(self.trace) - 1)
        completed = [point for path in self.option_paths[:index] for point in path]
        if completed:
            self.travelled.set_data(*zip(*completed))
        else:
            self.travelled.set_data([], [])
        remaining = [point for path in self.option_paths[index:] for point in path]
        self.remaining.set_data(*zip(*remaining))
        self.selected.set_data(*zip(*self.option_paths[index]))

        choices = self.policy["root_decisions"][index]
        selected = next(choice for choice in choices if choice["selected"])
        prefix = self.times[index - 1] if index else 0
        chosen_cost = prefix + selected["estimated_remaining_moves"]
        self.decision.set_text(f"{self._direction_label(selected)} route")
        self.decision_cost.set_text(f"{chosen_cost:,} moves")
        self.alternative.set_segments([])
        self.other.set_text("")
        self.other_cost.set_text("")
        self.fork.set_visible(False)
        comparison = self.comparisons[index]
        if comparison is not None:
            alternative, branches = comparison
            alternate_cost = prefix + alternative["estimated_remaining_moves"]
            gap = alternate_cost - chosen_cost
            cost = f"{gap / 10**12:.2f}T" if gap >= 10**12 else f"{gap:,}"
            self.other.set_text(f"{self._direction_label(alternative)} alternate  +{cost}")
            self.other_cost.set_text(f"{alternate_cost:,} moves")
            self.alternative.set_segments(branches)
            self._draw_fork(index, branches, remaining)
        total = self.policy["moves"]
        self.counter.set_text(f"Move {step:,} / {total:,}")
        self.progress.set_width(0.89 * step / total)

    def _direction_label(self, action):
        return SIDES[action["side"]].title()

    def _draw_tiles(self, trail, direction, step):
        position = trail[-1]
        self.tile_position = position
        x, y = self.view.project(position)
        side = len(self.view.rows)
        margin = 3
        dx = x - min(max(x, margin), side - 1 - margin)
        dy = y - min(max(y, margin), side - 1 - margin)
        if dx or dy:
            center = int(self.view.rows[side // 2]) + dy, int(self.view.cols[side // 2]) + dx
            self.view = self.camera.camera(center)
            if not self.route_only:
                self.tile_image.set_data(self.view.floor)
        xs, ys = zip(*(self.view.project(cell) for cell in trail[-18:]))
        self.trail.set_data(xs, ys)
        self.agent.set_data(xs[-1:], ys[-1:])
        next_cell = self.local_values.draw(self.view, step)
        self.arrow.set_visible(next_cell is not None)
        if next_cell is not None:
            x, y = xs[-1], ys[-1]
            dx, dy = next_cell[0] - x, next_cell[1] - y
            self.arrow.set_positions((x + dx * 0.27, y + dy * 0.27), (x + dx * 0.80, y + dy * 0.80))
        elif direction and self.local_values.current_option is None:
            x, y = xs[-2], ys[-2]
            dr, dc = DIRECTIONS[SIDES.index(direction)]
            self.arrow.set_positions((x + dc * 0.12, y + dr * 0.12), (x + dc * 0.76, y + dr * 0.76))
            self.arrow.set_visible(True)

    def _start_tiles(self, position, step):
        if self.tile_position != position:
            self.view = self.camera.camera(position)
            if not self.route_only:
                self.tile_image.set_data(self.view.floor)
        trail = [position]
        self._draw_tiles(trail, "", step)
        return trail

    def _show_scene(self, writer, moves, title, caption):
        first = moves[0]
        trail = self._start_tiles((first["from_row"], first["from_col"]), first["step"] - 1)
        self.heading.set_text(title)
        self.caption.set_text(caption)
        self.mode.set_text("CELL BY CELL")
        self._root_decision(first["step"] - 1)
        if first["step"] == 1:
            for _ in range(self.fps):
                writer.grab_frame()

        for move in moves:
            trail.append((move["to_row"], move["to_col"]))
            self._root_decision(move["step"])
            self._draw_tiles(trail, move["direction"], move["step"])
            writer.grab_frame()
            writer.grab_frame()

    def _fast_forward(self, writer, begin, end):
        self.heading.set_text("Fast-forward through the maze")
        self.caption.set_text("Comparing doorway routes on the left, sampled tile moves on the right.")
        self.mode.set_text("FAST-FORWARD")
        for artist in self.speed_badge:
            artist.set_visible(True)

        burst_count = 6
        frames_per_burst = FAST_FORWARD_SECONDS * self.fps // burst_count
        moves_per_burst = 2 * (frames_per_burst - 2 * len(FADE_LEVELS))
        for burst in range(1, burst_count + 1):
            end_step = begin + (end - begin) * burst // burst_count
            start_step = end_step - moves_per_burst + 1
            moves = replay_window(self.env, self.inspection, start_step, end_step)
            self._fast_window(writer, moves)
            self.fast_moves += len(moves)

        for artist in self.speed_badge:
            artist.set_visible(False)

    def _fast_window(self, writer, moves):
        for alpha in FADE_LEVELS:
            self.fade.set_alpha(alpha)
            writer.grab_frame()

        first = moves[0]
        trail = self._start_tiles((first["from_row"], first["from_col"]), first["step"] - 1)
        self._root_decision(first["step"] - 1)
        for alpha in (*reversed(FADE_LEVELS[:-1]), 0.0):
            self.fade.set_alpha(alpha)
            writer.grab_frame()

        for index, move in enumerate(moves, 1):
            trail.append((move["to_row"], move["to_col"]))
            # Keep both moves in the trail so the accelerated view preserves each turn.
            if index % 2 == 0:
                self._root_decision(move["step"])
                self._draw_tiles(trail, move["direction"], move["step"])
                writer.grab_frame()

    def write(self, output, scenes):
        writer = FFMpegWriter(fps=self.fps, codec="libx264", extra_args=[
            "-r", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "18", "-threads", "2",
        ])
        with rc_context({"animation.ffmpeg_path": get_ffmpeg_exe()}):
            with writer.saving(self.figure, str(output), dpi=100):
                previous = 0
                for title, caption, moves in scenes:
                    if previous:
                        self._fast_forward(writer, previous, moves[0]["step"] - 1)
                    self._show_scene(writer, moves, title, caption)
                    previous = moves[-1]["step"]
                self.heading.set_text("✓ East exit reached")
                self.heading.set_color(SUCCESS)
                self.caption.set_text(f"{previous:,} moves in the complete crossing.")
                self.mode.set_text("CROSSING COMPLETE")
                self.mode.set_color(SUCCESS)
                self.progress.set_facecolor(SUCCESS)
                self.cost_label.set_visible(False)
                self.decision.set_text("")
                self.decision_cost.set_text("")
                self.other.set_text("")
                self.other_cost.set_text("")
                self.remaining.set_data([], [])
                self.selected.set_data([], [])
                self.alternative.set_segments([])
                self.fork.set_visible(False)
                for spine in self.local.spines.values():
                    spine.set_color(SUCCESS)
                xs, ys = zip(*(point for path in self.option_paths for point in path))
                self.travelled.set_data(xs, ys)
                for _ in range(EXIT_HOLD_SECONDS * self.fps):
                    writer.grab_frame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ending", action="store_true", help="Show the final cell-by-cell segment")
    parser.add_argument("--route-only", action="store_true", help="Show policy paths and costs without publishing floor grids")
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    if policy["map"] != "full" or policy["expansions"] != 8:
        parser.error("This cut uses decision examples from the full puzzle at eight expansions")
    env = WorkshopEnv(nb_expand=8, device="cpu", max_step=None, input_path=Path(__file__).with_name("puzzle_input.txt"))
    trace = greedy_rollout(policy, env.room_size)
    inspection = PolicyInspection(policy, env.room_size)
    scenes = []
    bounds = _scenes(policy["moves"])
    for title, caption, start, count in bounds[-1:] if args.ending else bounds:
        moves = replay_window(env, inspection, start, start + count - 1)
        scenes.append((title, caption, moves))
    output = args.output or args.policy.with_name(f"{args.policy.stem}-social.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    replay = SocialReplay(env, inspection, DoorwayMap(env, policy), trace, fps=PLAYBACK_FPS, route_only=args.route_only)
    with TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / output.name
        replay.write(pending, scenes)
        pending.replace(output)
    regular_moves = sum(len(moves) for _, _, moves in scenes)
    print(f"Wrote {output}, with {regular_moves} regular and {replay.fast_moves} accelerated verified tile moves")


if __name__ == "__main__":
    main()
