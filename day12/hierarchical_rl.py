from collections import deque
from heapq import heappop, heappush

import torch
from tqdm import tqdm

from entrance_policy import EntranceBandit
from rl_progress import EpisodeReturns


DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class RoomNavigator:
    """Plan a short route to a doorway using only the current room template."""

    def __init__(self):
        self.routes = {}

    def route(self, obs, doorway):
        path = self._route_or_none(obs, doorway)
        return path if path is not None else [doorway]

    def _route_or_none(self, obs, doorway):
        room = tuple(tuple(row) for row in obs["local_room"].tolist())
        row, col = obs["agent_pos"][-1].tolist()
        key = (room, row, col, doorway)
        if key not in self.routes:
            target = self._find_door(room, doorway)
            path = self._find_path(room, (row, col), target)
            if path is not None:
                path.append(doorway)
            self.routes[key] = path
        return self.routes[key]

    def available_routes(self, env, obs):
        row, col = env.convert_agent_pos_to_global_pos(obs["agent_pos"]).tolist()
        side = env.room_size
        last_room = env.max_grid_size - side
        within_workshop = (row >= side, True, row < last_room, col >= side)
        routes = {}
        for doorway in range(4):
            if within_workshop[doorway]:
                path = self._route_or_none(obs, doorway)
                if path is not None:
                    routes[doorway] = path
        return routes

    def _find_door(self, room, doorway):
        last = len(room) - 1
        for offset in range(len(room)):
            edge = ((0, offset), (offset, last), (last, offset), (offset, 0))
            row, col = edge[doorway]
            if room[row][col]:
                return row, col
        return None

    def _find_path(self, room, start, target):
        if target is None:
            return None

        edge = len(room)
        queue = [(self._distance(start, target), 0, start)]
        costs = {start: 0}
        previous = {}
        while queue:
            _, cost, tile = heappop(queue)
            if cost != costs[tile]:
                continue
            if tile == target:
                return self._recover_path(previous, tile)

            for action, (dr, dc) in enumerate(DIRECTIONS):
                row, col = tile[0] + dr, tile[1] + dc
                neighbor = (row, col)
                edge_cost = cost + 1
                if not (0 <= row < edge and 0 <= col < edge and room[row][col]):
                    continue
                if edge_cost >= costs.get(neighbor, float("inf")):
                    continue
                costs[neighbor] = edge_cost
                previous[neighbor] = tile, action
                priority = edge_cost + self._distance(neighbor, target)
                heappush(queue, (priority, edge_cost, neighbor))
        return None

    def _distance(self, tile, target):
        return abs(tile[0] - target[0]) + abs(tile[1] - target[1])

    def _recover_path(self, previous, tile):
        actions = []
        while tile in previous:
            tile, action = previous[tile]
            actions.append(action)
        actions.reverse()
        return actions


class DoorwayPolicy:
    """Turn doorway choices into the primitive actions used by the evaluator."""

    def __init__(self, agent, explore):
        self.agent = agent
        self.explore = explore
        self.actions = deque()

    def __call__(self, env, obs):
        if env.step_count == 0:
            self.actions.clear()
        if not self.actions:
            _, _, path = self.agent.choose_option(env, obs, self.explore)
            self.actions.extend(path)
        return torch.tensor(self.actions.popleft(), device=env.device)


class DoorwayAgent:
    def __init__(self, manager, mask_doorways=False, learn_entrances=False):
        self.manager = manager
        self.encoder = manager.encoder
        self.navigator = RoomNavigator()
        self.mask_doorways = mask_doorways
        self.learn_entrances = learn_entrances
        self.bandits = {}

    def _layout(self, env):
        return env.input_path, env.nb_levels

    def training_bandit(self, env):
        if not self.learn_entrances or env.max_grid_size > 625:
            return None
        layout = self._layout(env)
        if layout not in self.bandits:
            self.bandits[layout] = EntranceBandit(env)
        return self.bandits[layout]

    def entrance_score(self, env, obs):
        bandit = self.bandits.get(self._layout(env))
        if bandit is None:
            return None
        row = int(env.convert_agent_pos_to_global_pos(obs["agent_pos"])[0])
        return bandit.score(row)

    def _masked_action(self, state, routes, explore):
        choices = torch.tensor(list(routes), device=self.manager.device)
        if explore and float(torch.rand(())) < self.manager.epsilon:
            return choices[int(torch.randint(len(choices), ()))]
        values = self.manager.get_q_values(state)[choices]
        return choices[values.argmax()]

    def next_action_mask(self, env, obs):
        if not self.mask_doorways:
            return None
        routes = self.navigator.available_routes(env, obs)
        return torch.tensor([action in routes for action in range(4)], device=self.manager.device)

    def choose_option(self, env, obs, explore):
        state = self.manager.get_state(env, obs)
        if self.mask_doorways:
            routes = self.navigator.available_routes(env, obs)
            if routes:
                action = self._masked_action(state, routes, explore)
                return state, action, routes[int(action.item())]
        if explore:
            action = self.manager.get_exploration_action(state)
        else:
            action = self.manager.get_action(state)
        path = self.navigator.route(obs, int(action.item()))
        return state, action, path

    def policy(self, explore=False):
        return DoorwayPolicy(self, explore)


class DoorwayTrainer:
    def train(self, env, max_steps, agent, monitor=None, step_offset=0):
        bandit = agent.training_bandit(env)
        td = self._reset(env, bandit, agent.manager.epsilon)
        entrance = self._entrance_row(env, td)
        column = furthest = 0
        returns = EpisodeReturns(1, env.device)
        steps = 0
        manager = agent.manager
        with tqdm(total=max_steps, desc="HRL") as progress:
            while steps < max_steps:
                manager.set_exploration_step(steps)
                state, action, route = agent.choose_option(env, td["obs"], explore=True)
                transitions = self._follow_route(env, route, max_steps - steps)
                td = transitions[-1]
                loss = self._learn_option(agent, env, state, action, route, transitions)

                for transition in transitions:
                    steps += 1
                    running_return = returns.record(transition)
                    column += int(transition["info"]["progress"])
                    furthest = max(furthest, column)
                    if monitor is not None:
                        keep_training = monitor.record_step(
                            step_offset + steps, transition, final=steps == max_steps, loss=loss
                        )
                        if keep_training is False:
                            return steps

                progress.update(len(transitions))
                progress.set_postfix(
                    loss="warmup" if loss is None else f"{loss:.3f}",
                    train_return="pending" if running_return is None else f"{running_return:.2f}",
                    refresh=False,
                )
                if td["terminated"] or td["truncated"]:
                    if bandit is not None:
                        bandit.observe(entrance, bool(td["terminated"]), env.step_count, furthest)
                    td = self._reset(env, bandit, manager.epsilon)
                    entrance = self._entrance_row(env, td)
                    column = furthest = 0
        return steps

    def _reset(self, env, bandit, epsilon):
        row = None if bandit is None else bandit.choose(epsilon)
        td = env.reset(start_row=row)
        return td

    def _entrance_row(self, env, td):
        return int(env.convert_agent_pos_to_global_pos(td["obs"]["agent_pos"])[0])

    def _follow_route(self, env, route, max_steps):
        transitions = []
        for action in route[:max_steps]:
            td = env.step(torch.tensor(action, device=env.device))
            transitions.append(td)
            if td["terminated"] or td["truncated"] or td["info"]["hit_wall"]:
                break
        return transitions

    def _learn_option(self, agent, env, state, action, route, transitions):
        manager = agent.manager
        td = transitions[-1]
        completed = len(transitions) == len(route)
        if not (completed or td["terminated"] or td["truncated"] or td["info"]["hit_wall"]):
            return None

        reward = sum(manager.gamma**step * td["reward"] for step, td in enumerate(transitions))
        next_state = manager.get_state(env, td["obs"])
        manager.observe(
            state, action, next_state, reward, td["terminated"],
            discount=manager.gamma ** len(transitions),
            next_action_mask=agent.next_action_mask(env, td["obs"]),
        )
        return manager.update()

