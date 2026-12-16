"""Learn goal-conditioned room options and reuse them at each recursive level."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from env import WorkshopEnv


DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
NORTH, EAST, SOUTH, WEST = range(4)
UNREACHABLE = 10**18


@dataclass(frozen=True)
class Transition:
    target: int
    duration: int
    move: int | None = None
    child: tuple | None = None


class RoomExperience:
    """A deterministic local environment, resettable to any open tile."""

    def __init__(self, floor):
        self.floor = floor
        self.size = len(floor)
        self.position = None
        self.samples = 0

    def reset(self, tile):
        self.position = tile

    def step(self, action):
        row, col = divmod(self.position, self.size)
        dr, dc = DIRECTIONS[action]
        row, col = row + dr, col + dc
        if 0 <= row < self.size and 0 <= col < self.size and self.floor[row][col]:
            self.position = row * self.size + col
        self.samples += 1
        return self.position, -1

    def collect(self):
        transitions = [[] for _ in range(self.size**2)]
        for row, line in enumerate(self.floor):
            for col, open_tile in enumerate(line):
                if not open_tile:
                    continue
                source = row * self.size + col
                for action in range(4):
                    self.reset(source)
                    target, reward = self.step(action)
                    if target != source:
                        transitions[source].append(Transition(target, -reward, move=action))
        return transitions

    def doorways(self):
        last = self.size - 1
        edges = [self.floor[0], [line[-1] for line in self.floor], self.floor[-1],
                 [line[0] for line in self.floor]]
        center = self.size // 2
        for edge in edges:
            if [i for i, open_tile in enumerate(edge) if open_tile] != [center]:
                raise ValueError("The recursive option abstraction requires one centered door per side")
        return [center, center * self.size + last, last * self.size + center, center * self.size]


class GoalValues:
    """Fit minimum-cost action values by replaying the option model for each goal."""

    def __init__(self, transitions, goals):
        self.transitions = transitions
        self.goals = goals
        self.sweeps = 0
        self.values = self._learn()

    def _learn(self):
        size = len(self.transitions)
        choices = max(1, max(len(edges) for edges in self.transitions))
        targets = np.zeros((size, choices), dtype=np.int32)
        durations = np.full((size, choices, 1), UNREACHABLE, dtype=np.int64)
        for source, edges in enumerate(self.transitions):
            for action, transition in enumerate(edges):
                if not 0 < transition.duration < UNREACHABLE:
                    raise ValueError("Option duration exceeds the supported integer range")
                targets[source, action] = transition.target
                durations[source, action, 0] = transition.duration

        goal_indices = np.arange(len(self.goals))
        values = np.full((size, len(self.goals)), UNREACHABLE, dtype=np.int64)
        values[self.goals, goal_indices] = 0
        for _ in range(size):
            # Negative unit rewards are represented as positive costs. This is a
            # full replay sweep of Q(s,a,g) = duration + V(s',g), with gamma=1.
            backed_up = (durations + values[targets]).min(axis=1)
            np.minimum(backed_up, UNREACHABLE, out=backed_up)
            backed_up[self.goals, goal_indices] = 0
            self.sweeps += 1
            if np.array_equal(backed_up, values):
                return values
            values = backed_up
        raise RuntimeError("Goal-value replay did not settle")

    def greedy_route(self, start, goal_side, decisions=None):
        remaining = int(self.values[start, goal_side])
        if remaining == UNREACHABLE:
            return None
        route = []
        while remaining:
            edge = self._greedy_edge(start, goal_side)
            next_value = int(self.values[edge.target, goal_side])
            if remaining != edge.duration + next_value:
                raise RuntimeError("Greedy option violates its learned value")
            if decisions is not None:
                decisions.append(self._decision(start, goal_side, edge))
            route.append(edge)
            start, remaining = edge.target, next_value
        if start != self.goals[goal_side]:
            raise RuntimeError("Greedy option ended at the wrong goal")
        return route

    def _greedy_edge(self, state, goal_side):
        return min(
            self.transitions[state],
            key=lambda edge: edge.duration + self.values[edge.target, goal_side],
        )

    def _action_cost(self, edge, goal_side):
        total = edge.duration + int(self.values[edge.target, goal_side])
        return {
            "kind": "move" if edge.child is None else "option",
            "side": edge.move if edge.child is None else edge.child[-1],
            "duration": edge.duration,
            "estimated_remaining_moves": total if total < UNREACHABLE else None,
        }

    def _decision(self, source, goal_side, selected):
        return [
            dict(self._action_cost(edge, goal_side), selected=edge is selected)
            for edge in self.transitions[source]
        ]

    def greedy_actions(self, goal_side):
        return [
            self._action_cost(self._greedy_edge(state, goal_side), goal_side)
            if 0 < remaining < UNREACHABLE else None
            for state, remaining in enumerate(self.values[:, goal_side])
        ]


class RecursiveOptions:
    def __init__(self, env):
        self.room_size = env.room_size
        self.templates = env.rooms_instance.tolist()
        self.blueprints = env.rooms_recursive_blueprints.tolist()
        self.root = env.init_room_id
        self.max_depth = env.nb_levels - 1
        self.options = {}
        self.primitive_values = {}
        self.primitive_samples = 0
        self.replay_sweeps = 0
        self.depth_results = []
        self.root_decisions = []
        self.root_greedy_actions = []

    def train(self):
        for template, floor in enumerate(self.templates):
            graph, goals, samples = self._primitive_experience(template, floor)
            self.primitive_samples += samples
            self._fit_room(0, template, graph, goals)

        for depth in range(1, self.max_depth + 1):
            previous_sweeps = self.replay_sweeps
            previous_options = len(self.options)
            for template, blueprint in enumerate(self.blueprints):
                graph = self._compose_room(depth, blueprint)
                boundary = self._boundary()
                goals = [edge[self.room_size // 2] for edge in boundary]
                self._validate_boundary(graph, boundary, goals)
                self._fit_room(depth, template, graph, goals)
            length = self.option_length(depth, self.root, WEST, EAST)
            self.depth_results.append({
                "depth": depth, "expansions": depth - 1, "width": self.room_size**(depth + 1),
                "moves": length, "templates": len(self.templates),
                "replay_sweeps_at_depth": self.replay_sweeps - previous_sweeps,
                "cumulative_replay_sweeps": self.replay_sweeps,
                "learned_options_at_depth": len(self.options) - previous_options,
            })

    def _primitive_experience(self, template, floor):
        room = RoomExperience(floor)
        graph = room.collect()
        return graph, room.doorways(), room.samples

    def _fit_room(self, depth, template, graph, goals):
        learner = GoalValues(graph, goals)
        self.replay_sweeps += learner.sweeps
        if depth == 0:
            self.primitive_values[template] = learner.values
        if (depth, template) == (self.max_depth, self.root):
            self.root_greedy_actions = learner.greedy_actions(EAST)
        for start_side, source in enumerate(goals):
            for goal_side in range(4):
                decisions = None
                if (depth, template, start_side, goal_side) == (self.max_depth, self.root, WEST, EAST):
                    decisions = self.root_decisions
                route = learner.greedy_route(source, goal_side, decisions)
                if route is not None:
                    self.options[depth, template, start_side, goal_side] = route

    def export_primitive_values(self):
        values = np.stack([self.primitive_values[template].T for template in range(len(self.templates))])
        values = values.reshape(len(self.templates), 4, self.room_size, self.room_size)
        return np.where(values < UNREACHABLE, values, None).tolist()

    def _compose_room(self, depth, blueprint):
        size = self.room_size
        graph = [[] for _ in range(size * size * 4)]
        for row, line in enumerate(blueprint):
            for col, template in enumerate(line):
                for side, (dr, dc) in enumerate(DIRECTIONS):
                    source = self._port(row, col, side)
                    r, c = row + dr, col + dc
                    if 0 <= r < size and 0 <= c < size:
                        graph[source].append(Transition(self._port(r, c, (side + 2) % 4), 1, move=side))
                    for goal_side in range(4):
                        if goal_side == side:
                            continue
                        child = (depth - 1, template, side, goal_side)
                        duration = self.option_length(*child)
                        if duration is not None:
                            target = self._port(row, col, goal_side)
                            graph[source].append(Transition(target, duration, child=child))
        return graph

    def _port(self, row, col, side):
        return (row * self.room_size + col) * 4 + side

    def _boundary(self):
        last = self.room_size - 1
        span = range(self.room_size)
        return [
            [self._port(0, i, NORTH) for i in span],
            [self._port(i, last, EAST) for i in span],
            [self._port(last, i, SOUTH) for i in span],
            [self._port(i, 0, WEST) for i in span],
        ]

    def _validate_boundary(self, graph, boundary, goals):
        # Off-center doors may lead into a dangling component. If they can
        # reach a second boundary door, the four-port abstraction is unsound.
        parents = list(range(len(graph)))

        def root(node):
            while parents[node] != node:
                parents[node] = parents[parents[node]]
                node = parents[node]
            return node

        for source, edges in enumerate(graph):
            for edge in edges:
                parents[root(source)] = root(edge.target)

        components = defaultdict(list)
        for edge in boundary:
            for port in edge:
                components[root(port)].append(port)
        for ports in components.values():
            if len(ports) > 1 and any(port not in goals for port in ports):
                raise ValueError("An off-center doorway reaches another boundary doorway")

    def option_length(self, depth, template, start, goal):
        route = self.options.get((depth, template, start, goal))
        if route is None:
            return None
        return sum(edge.duration for edge in route)

    def primitive_actions(self, option, reverse=False):
        route = self.options[option]
        transitions = reversed(route) if reverse else route
        for edge in transitions:
            if edge.child is not None:
                yield from self.primitive_actions(edge.child, reverse)
            else:
                yield (edge.move + 2) % 4 if reverse else edge.move

    def certificate(self, option):
        """Verify concrete child durations and export only the used option DAG."""
        entries = {}
        counts = {}

        def visit(key):
            if key in counts:
                return counts[key]
            duration = 0
            actions = []
            for edge in self.options[key]:
                if edge.child is not None:
                    count = visit(edge.child)
                    actions.append({"option": list(edge.child)})
                else:
                    count = 1
                    actions.append({"move": edge.move})
                if count != edge.duration:
                    raise RuntimeError("A learned option's duration disagrees with its child policy")
                duration += count
            counts[key] = duration
            label = "/".join(map(str, key))
            entries[label] = {"moves": duration, "actions": actions}
            return duration

        total = visit(option)
        result = {"root_option": list(option), "moves": total, "options": entries}
        depth, template, _, _ = option
        if depth:
            result["root_blueprint"] = self.blueprints[template]
            result["root_child_doorways"] = [
                [
                    [goal for goal in range(4) if (depth - 1, child, start, goal) in self.options]
                    for start in range(4)
                ]
                for child in range(len(self.templates))
            ]
        return result


def _check_route_ends(env, learner, option, count):
    center = env.max_grid_size // 2
    td = env.reset(start_row=center)
    for action in islice(learner.primitive_actions(option), count):
        td = env.step(torch.tensor(action))
        if td["info"]["hit_wall"]:
            raise RuntimeError("The learned route prefix hit a wall")

    # Start the last segment backwards at the center of the east edge.
    end = torch.tensor([center, env.max_grid_size - 1])
    env.agent_pos = env.compute_local_pos_from_global_pos(end)
    env.current_mundane_room_id = env._get_mundane_room_id(env.agent_pos)
    for action in islice(learner.primitive_actions(option, reverse=True), count):
        td = env.step(torch.tensor(action))
        if td["info"]["hit_wall"]:
            raise RuntimeError("The learned route suffix hit a wall")


def _plot_policy(path, env, policy):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 7), layout="constrained", facecolor="#f4f7fc")
    route_plot, depth_plot = figure.subplots(1, 2)
    size = env.room_size
    row, col = size // 2, 0
    rows, cols = [row], [col]
    root = "/".join(map(str, policy["root_option"]))
    for action in policy["options"][root]["actions"]:
        if "move" in action:
            dr, dc = DIRECTIONS[action["move"]]
            row, col = row + dr, col + dc
            rows.append(row)
            cols.append(col)
    route_plot.plot(cols, rows, linewidth=2.5, color="#146eaa")
    route_plot.scatter([cols[0], cols[-1]], [rows[0], rows[-1]], c=["#168066", "#d58a12"], zorder=3)
    ticks = list(range(0, size, max(1, size // 9)))
    route_plot.set(xticks=ticks, yticks=ticks, xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5),
                   xlabel="Child room column", ylabel="Child room row", title="Learned top-level route")
    route_plot.set_aspect("equal")
    levels = policy["curriculum"]
    depth_plot.plot([point["depth"] - 1 for point in levels], [point["moves"] for point in levels],
                    marker="s", color="#146eaa")
    depth_plot.set(yscale="log", xlabel="Recursive expansions", ylabel="Primitive moves (log scale)",
                   title="Crossing cost by expansion depth")
    for axis in (route_plot, depth_plot):
        axis.grid(alpha=0.22)
    figure.suptitle(
        f'{policy["map"].title()} maze at depth {policy["expansions"]}\n{policy["moves"]:,} primitive moves',
        fontweight="bold",
    )
    figure.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description="Learn and compose deterministic recursive room options")
    parser.add_argument("--map", choices=("demo", "sample", "full"), default="full")
    parser.add_argument("--expansions", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Save the top-level route and crossing-cost plot")
    args = parser.parse_args()
    if args.expansions < 0:
        parser.error("Expansion count must be nonnegative")

    filenames = {"demo": "demo_maze.txt", "sample": "small_test_input.txt", "full": "puzzle_input.txt"}
    input_path = Path(__file__).with_name(filenames[args.map])
    if not input_path.is_file():
        parser.error(f"Missing {input_path.name}. See the README for local benchmark inputs.")
    env = WorkshopEnv(
        nb_expand=args.expansions,
        device="cpu",
        max_step=None,
        input_path=input_path,
    )
    learner = RecursiveOptions(env)
    started = perf_counter()
    learner.train()
    train_seconds = perf_counter() - started
    root_option = (learner.max_depth, learner.root, WEST, EAST)
    result = learner.certificate(root_option)
    _check_route_ends(env, learner, root_option, min(64, result["moves"]))
    result["map"] = args.map
    result["expansions"] = args.expansions
    result["width"] = env.max_grid_size
    result["entrance_row"] = env.max_grid_size // 2
    result["exit_row"] = env.max_grid_size // 2
    result["primitive_experiences"] = learner.primitive_samples
    result["train_seconds"] = train_seconds
    result["replay_sweeps"] = learner.replay_sweeps
    result["curriculum"] = learner.depth_results
    result["root_decisions"] = learner.root_decisions
    result["root_greedy_actions"] = learner.root_greedy_actions
    result["primitive_goal_values"] = learner.export_primitive_values()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        _plot_policy(args.output.with_suffix(".png"), env, result)
    print(f'Learned crossing: {result["moves"]:,} moves on the {env.max_grid_size:,}-wide {args.map} maze')
    print(f'Primitive experiences: {learner.primitive_samples:,}, replay sweeps: {learner.replay_sweeps:,}')
    print(f'Compact policy with {len(result["options"]):,} used options: {args.output}')


if __name__ == "__main__":
    main()
