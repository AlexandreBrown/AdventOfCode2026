"""Evaluate fixed greedy policies, counting loops exactly without unrolling them."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from forward_backward import ForwardBackwardAgent
from hierarchical_rl import DoorwayPolicy
from solution import _build_agent


@dataclass
class GreedyEpisode:
    positions: list
    actions: list
    furthest: list
    cycle_start: int | None
    result: dict

    def _index(self, step):
        if self.cycle_start is None or step < self.cycle_start:
            return step
        period = self.result["cycle_length"]
        return self.cycle_start + (step - self.cycle_start) % period

    def position(self, step):
        return self.positions[self._index(step)]

    def action(self, step):
        index = self._index(step - 1)
        return self.actions[index]

    def furthest_at(self, step):
        return self.furthest[min(step, len(self.actions))]

    def progress_trace(self):
        trace = [[0, self.furthest[0]]]
        for step in range(1, len(self.furthest)):
            if self.furthest[step] > trace[-1][1]:
                trace.append([step, self.furthest[step]])
        end = self.result["eval_steps"]
        if trace[-1][0] != end:
            trace.append([end, self.furthest[-1]])
        return trace


def build_checkpoint_agent(env, saved, method):
    if method == "fb":
        agent = ForwardBackwardAgent(env.nb_levels, 9, "mlp", env.device, mask_walls=True)
    else:
        settings = SimpleNamespace(**saved["settings"])
        agent = _build_agent(settings, env, settings.max_levels)
    load_checkpoint(agent, saved, method)
    return agent


def load_checkpoint(agent, saved, method):
    if method == "tabular":
        values = saved["q_table"]
        agent.Q = dict(zip(saved["q_states"], values, strict=True)) if "q_states" in saved else values
        return
    model = agent.manager if method == "hrl" else agent
    model.network.load_state_dict(saved["model"])
    model.network.eval()
    if method == "fb":
        agent.task.copy_(saved["task"])


def checkpoint_policy(agent, method):
    if method == "hrl":
        return agent.policy()

    def choose(env, obs):
        return agent.get_action(agent.get_state(env, obs))

    return choose


@torch.inference_mode()
def greedy_episode(env, policy, budget, detect_cycles=True):
    """Replay the saved policy from the benchmark entrance for at most budget moves."""
    if budget < 1 or env.max_step is not None or env.stall_steps is not None:
        raise ValueError("Use a positive budget on an environment without its own limits")
    td = env.reset(start_row=env.max_grid_size // 2)
    doorway = isinstance(policy, DoorwayPolicy)
    if doorway:
        if policy.explore:
            raise ValueError("Cycle detection requires a deterministic policy")
        policy.actions.clear()
    positions = [(env.max_grid_size // 2, 0)]
    actions, furthest = [], [0]
    rewards, walls = [0.0], [0]
    seen = {}
    exit_reached = False
    cycle_start = None
    while len(actions) < budget:
        if detect_cycles:
            # A doorway policy must repeat its pending path as well as its position.
            key = (positions[-1], tuple(policy.actions)) if doorway else positions[-1]
            if key in seen:
                cycle_start = seen[key]
                break
            seen[key] = len(actions)
        action = policy(env, td["obs"])
        td = env.step(action)
        row, col = env.convert_agent_pos_to_global_pos(td["obs"]["agent_pos"]).tolist()
        positions.append((row, col))
        actions.append(int(action))
        furthest.append(max(furthest[-1], col))
        rewards.append(rewards[-1] + float(td["reward"]))
        walls.append(walls[-1] + int(td["info"]["hit_wall"]))
        exit_reached = bool(td["terminated"])
        if exit_reached:
            break

    count = len(actions)
    reward, hits = rewards[-1], walls[-1]
    period = None
    if cycle_start is not None:
        period = count - cycle_start
        repeats, tail = divmod(budget - cycle_start, period)
        reward = rewards[cycle_start + tail] + repeats * (rewards[-1] - rewards[cycle_start])
        hits = walls[cycle_start + tail] + repeats * (walls[-1] - walls[cycle_start])
        count = budget

    return GreedyEpisode(positions, actions, furthest, cycle_start, {
        "reached_exit": exit_reached, "eval_steps": count, "eval_budget": budget,
        "furthest_column": furthest[-1], "eval_return": reward, "wall_hits": hits,
        "eval_stop": "exit" if exit_reached else "cycle to move limit" if period else "move limit",
        "cycle_start": cycle_start, "cycle_length": period, "simulated_actions": len(actions),
    })
