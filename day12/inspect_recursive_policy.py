"""Look up a primitive step in the saved recursive policy without expanding it."""

import argparse
import json
from pathlib import Path

from env import WorkshopEnv
from recursive_options import DIRECTIONS


SIDES = ("north", "east", "south", "west")


def _door(side, width):
    center, last = width // 2, width - 1
    return ((0, center), (center, last), (last, center), (center, 0))[side]


def greedy_rollout(policy, room_size):
    """Run the saved root policy, applying each child option in one action."""
    root = policy["root_option"]
    row, col = _door(root[2], room_size)
    door = root[2]
    total = 0
    trace = []
    root_key = "/".join(map(str, root))
    for action in policy["options"][root_key]["actions"]:
        start_row, start_col, start_door = row, col, door
        if "option" in action:
            child = action["option"]
            duration = policy["options"]["/".join(map(str, child))]["moves"]
            door = child[3]
            kind = "room option"
        else:
            direction = action["move"]
            dr, dc = DIRECTIONS[direction]
            row, col, door = row + dr, col + dc, (direction + 2) % 4
            duration = 1
            kind = "seam crossing"
        total += duration
        trace.append({
            "kind": kind,
            "start_row": start_row, "start_col": start_col, "start_door": SIDES[start_door],
            "end_row": row, "end_col": col, "end_door": SIDES[door],
            "cumulative_moves": total,
        })
    if (row, col) != _door(root[3], room_size) or door != root[3] or total != policy["moves"]:
        raise ValueError("The saved policy does not complete its recorded crossing")
    return trace


class PolicyInspection:
    def __init__(self, policy, room_size):
        self.policy = policy
        self.room_size = room_size

    def step(self, number):
        if not 1 <= number <= self.policy["moves"]:
            raise ValueError("Primitive step number must be between one and the crossing length")
        root = tuple(self.policy["root_option"])
        result = self._find_step(root, number, (0, 0), [])
        result["primitive_step"] = number
        return result

    def _find_step(self, key, number, origin, decisions):
        depth, template, side, goal = key
        width = self.room_size ** (depth + 1)
        child_width = width // self.room_size
        row, col = _door(side, self.room_size)
        option_key = "/".join(map(str, key))
        record = self.policy["options"][option_key]
        for index, action in enumerate(record["actions"], 1):
            child = action.get("option")
            if child is not None:
                child_key = "/".join(map(str, child))
                duration = self.policy["options"][child_key]["moves"]
                if number <= duration:
                    decisions.append({
                        "option": option_key, "region_width": width, "decision": index,
                        "target_door": SIDES[goal], "current_child": [row, col],
                        "picked_child_option": child_key, "option_duration": duration,
                        "step_within_child": number,
                    })
                    child_origin = origin[0] + row * child_width, origin[1] + col * child_width
                    return self._find_step(tuple(child), number, child_origin, decisions)
                side = child[-1]
                number -= duration
                continue

            direction = action["move"]
            dr, dc = DIRECTIONS[direction]
            if number == 1:
                offset = _door(side, child_width) if depth else (0, 0)
                scale = child_width if depth else 1
                before = origin[0] + row * scale + offset[0], origin[1] + col * scale + offset[1]
                decisions.append({
                    "option": option_key, "region_width": width, "decision": index,
                    "target_door": SIDES[goal], "move": SIDES[direction],
                })
                return {
                    "direction": SIDES[direction], "from": before,
                    "to": (before[0] + dr, before[1] + dc), "hierarchy": decisions,
                }
            row, col = row + dr, col + dc
            side = (direction + 2) % 4
            number -= 1
        raise ValueError("The saved option is shorter than its recorded duration")


def main():
    parser = argparse.ArgumentParser(description="Explain any primitive step of a recursive maze policy")
    parser.add_argument("policy", type=Path)
    parser.add_argument("--step", type=int, required=True, help="One-based primitive move number")
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    filename = "puzzle_input.txt" if policy["map"] == "full" else "small_test_input.txt"
    env = WorkshopEnv(nb_expand=policy["expansions"], device="cpu", input_path=Path(__file__).with_name(filename))
    inspection = PolicyInspection(policy, env.room_size)
    print(json.dumps(inspection.step(args.step), indent=2))


if __name__ == "__main__":
    main()
