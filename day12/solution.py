import random
import numpy as np
import torch
from tensordict import TensorDict


class Room:
    def __init__(self, name: str, raw_recursive_blueprint: str, raw_instance: str):
        self.name = name
        self.id = -1
        self.recursive_blueprint = "".join(raw_recursive_blueprint.split())
        self.instance = self._parse_raw_instance(raw_instance)

    def _parse_raw_instance(self, raw_instance: str) -> torch.Tensor:
        print(f"parsing room {self.name}'s instance...")
        instance_values = []
        for raw_instance_value in "".join(raw_instance.split()):
            if raw_instance_value == "#":
                instance_values.append(0)
            elif raw_instance_value == ".":
                instance_values.append(1)
            else:
                raise ValueError(
                    f"Unknown raw instance value '{raw_instance_value}', from raw instance: {raw_instance}"
                )

        parsed_instance = torch.tensor(instance_values, dtype=torch.bool).reshape(5, 5)
        print(f"parsed instance : \n{parsed_instance}")
        return parsed_instance


class WorkshopEnv:
    def __init__(
        self,
        nb_expand: int = 8,
        device: torch.device | None = None,
        max_step: int = 100_000_000,
        step_penalty: float = -0.01,
        wall_penalty: float = -0.05,
    ):
        if device is None:
            device = torch.accelerator.current_accelerator(
                check_available=True
            ) or torch.device("cpu")
        self.device = torch.device(device)
        with torch.device(self.device):
            self.nb_expand = nb_expand
            self.nb_levels = self.nb_expand + 1
            self.room_size = 5
            self.max_grid_size = self.room_size**self.nb_levels
            exponents = torch.arange(self.nb_expand, -1, -1, dtype=torch.long)
            self.powers = (self.room_size**exponents).unsqueeze(1)
            self.agent_pos = None
            self.step_count = 0
            self.build_workshop()
            self.action_deltas = torch.tensor(
                [  # We store the grid with (0,0) as top left so -1 means going up
                    [-1, 0],  # 0: Up
                    [0, 1],  # 1: Right
                    [1, 0],  # 2: Down
                    [0, -1],  # 3: Left
                ],
                dtype=torch.long,
            )
            self.max_step = max_step
            self.step_penalty = step_penalty
            self.wall_penalty = wall_penalty

    def build_workshop(self):
        self.rooms_map = self.create_rooms_map()

        self.rooms_recursive_blueprints = torch.tensor(
            [
                [
                    self.get_room_id_from_name(child_name)
                    for child_name in room.recursive_blueprint
                ]
                for room in self.rooms_map.values()
            ],
            dtype=torch.long,
        ).reshape(
            len(self.rooms_map.values()), self.room_size, self.room_size
        )  # (4, 5, 5)

        self.rooms_instance = torch.stack(
            [r.instance for r in self.rooms_map.values()]
        )  # (4, 5, 5), we index using (room_id, row_id, col_id)

        self.rooms_id = torch.tensor(
            [r.id for r in self.rooms_map.values()], dtype=torch.int8
        )  # (4,)

        self.init_room_id = self.rooms_map["T"].id

    def create_rooms_map(self) -> dict[str, Room]:
        rooms_map = {
            "T": Room(
                name="T",
                raw_recursive_blueprint="""
                    92tt9
                    2929t
                    TTt2T
                    ttt29
                    99t9t
                    """,
                raw_instance="""
                    ##.##
                    ##..#
                    ..#..
                    #...#
                    ##.##
                    """,
            ),
            "t": Room(
                name="t",
                raw_recursive_blueprint="""
                    t9tt9
                    9t2tt
                    t9t9t
                    tt22t
                    9tt29
                    """,
                raw_instance="""
                    ##.##
                    ##..#
                    ..#..
                    #..##
                    ##.##
                    """,
            ),
            "9": Room(
                name="9",
                raw_recursive_blueprint="""
                    92229
                    ttt9t
                    t2ttt
                    t9t29
                    9tt9t
                    """,
                raw_instance="""
                    ##.##
                    ###.#
                    ..#..
                    #.###
                    ##.##
                    """,
            ),
            "2": Room(
                name="2",
                raw_recursive_blueprint="""
                    92299
                    222t2
                    222t2
                    9t222
                    29229
                    """,
                raw_instance="""
                    ##.##
                    #..##
                    ..#..
                    ##..#
                    ##.##
                    """,
            ),
        }

        for i, room in enumerate(rooms_map.values()):
            room.id = i

        return rooms_map

    def get_room_id_from_name(self, name: str) -> int:
        return self.rooms_map[name].id

    def initialize_agent_pos(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Using coordinates system similar to Google Earth hierarchical tiling where dim 0 is the zoom level and dim 1 is the (row,col) coord inside that zoom level.
        So each coord is relative to the current zoom level :
        Ex:
        zoom level 0  |  zoom level 1     | zoom level 2
            1               2                   1

        | 0   | 1 x |=>|0 |1 |2 x |3|
        | 2   | 3   |           |--------> | 0 | 1 x | 2 | 3 |

        In the AoC case we have nb_expand + 1 zoom levels (+1 because 0 expand still means a 5x5 grid).
        So final Tensor is of shape (nb_expand+1, 2)
        Initially we spawn at one of the open entrance on first col (open = instance[i] == True).
        We randomly pick a row to zoom in (eg: in previous example, we'd pick between cells 0 and 2 from zoom level 1),
            column is always 0 for reset.
            then we zoom in one level and again randomly pick a row at col=0 (essentially zooming randomly towards left).
        """
        agent_pos = torch.zeros((self.nb_levels, 2), dtype=torch.long)

        curr_room_id = self.init_room_id
        reset_col_idx = 0  # The problem states we can only spawn from column 0

        # Move from coarse to fine zoom levels
        for level in range(self.nb_levels):
            open_rows = torch.nonzero(
                self.rooms_instance[curr_room_id, :, reset_col_idx]
            ).squeeze(1)

            rand_idx = torch.randint(low=0, high=open_rows.shape[0], size=(1,)).item()
            chosen_row = open_rows[rand_idx]

            agent_pos[level, 0] = chosen_row
            agent_pos[level, 1] = reset_col_idx

            # For the current room, we spawn at (chosen_row, reset_col_idx)
            # now look what room that would expand and set it as our current room id
            if level < self.nb_expand:
                curr_room_id = self.rooms_recursive_blueprints[
                    curr_room_id, chosen_row, reset_col_idx
                ]

        return agent_pos, curr_room_id

    def set_seed(self, seed: int):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    def reset(self, seed: int | None = None) -> TensorDict:
        if seed is not None:
            self.set_seed(seed)

        with torch.device(self.device):
            self.agent_pos, self.current_room_id = self.initialize_agent_pos()
            self.step_count = 0
            obs = self._get_obs()
            info = {}

        return TensorDict({"obs": obs, "info": info}, device=self.device)

    def _get_obs(self) -> TensorDict:
        return TensorDict(
            {
                "agent_pos": self.agent_pos.clone(),
                "local_room": self.rooms_instance[self.current_room_id].clone(),
            },
            device=self.device,
        )

    def step(self, action: torch.Tensor) -> TensorDict:
        with torch.device(self.device):
            self.step_count += 1

            old_pos = self.agent_pos
            old_global_col = self.convert_agent_pos_to_global_pos()[1]

            delta = self.action_deltas[action]  # (2,) : (d_row, d_col)

            self.agent_pos = self.compute_new_agent_pos(delta)
            last_column = self.room_size - 1
            terminated = bool(torch.all(self.agent_pos[:, 1] == last_column))
            truncated = self.step_count >= self.max_step

            new_global_col = self.convert_agent_pos_to_global_pos()[1]
            hit_wall = torch.equal(old_pos, self.agent_pos)
            progress = (new_global_col - old_global_col).float()
            reward = progress + self.step_penalty
            if hit_wall:
                reward = reward + self.wall_penalty
            if terminated:
                reward = reward + 10.0

        return TensorDict(
            {
                "obs": self._get_obs(),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": {"hit_wall": hit_wall, "progress": progress},
            },
            device=self.device,
        )

    def compute_new_agent_pos(self, delta: torch.Tensor) -> torch.Tensor:
        new_pos = self.agent_pos
        global_pos = self.convert_agent_pos_to_global_pos()

        advanced_global_pos = global_pos + delta

        is_new_pos_within_bounds = (advanced_global_pos >= 0).all() and (
            advanced_global_pos < self.max_grid_size
        ).all()
        if is_new_pos_within_bounds:
            next_pos = self.compute_local_pos_from_global_pos(advanced_global_pos)

            room_id = self.init_room_id
            is_walkable = True
            for level in range(self.nb_levels):
                level_row, level_column = next_pos[level, 0], next_pos[level, 1]
                if not self.rooms_instance[room_id, level_row, level_column]:
                    is_walkable = False
                    break
                if level < self.nb_expand:
                    room_id = self.rooms_recursive_blueprints[
                        room_id, level_row, level_column
                    ]

            if is_walkable:
                new_pos = next_pos
                self.current_room_id = room_id

        return new_pos

    def convert_agent_pos_to_global_pos(self) -> torch.Tensor:
        """
        Converts hierarchical local coord to the global coord (global_row, global_col) in the fully expanded grid
        """
        return (self.agent_pos * self.powers).sum(dim=0)

    def compute_local_pos_from_global_pos(
        self, global_pos: torch.Tensor
    ) -> torch.Tensor:
        return (global_pos.unsqueeze(0) // self.powers) % self.room_size


def run_tests():
    env = WorkshopEnv(nb_expand=0, device=torch.device("cpu"))
    td = env.reset(seed=42)

    # agent spawning checks
    assert td["obs"]["agent_pos"].tolist() == [[2, 0]]
    assert env.current_room_id == env.rooms_map["T"].id

    # Bump into top wall at (1, 0)
    td = env.step(torch.tensor(0))
    assert bool(td["info"]["hit_wall"]) is True
    assert td["obs"]["agent_pos"].tolist() == [[2, 0]]

    # expand 1 test and stuff
    env = WorkshopEnv(nb_expand=1, device=torch.device("cpu"), max_step=500)
    td = env.reset(seed=42)
    assert td["obs"]["agent_pos"].shape == (2, 2)

    # random action tests
    for _ in range(200):
        action = torch.randint(0, 4, ())
        td = env.step(action)
        pos = td["obs"]["agent_pos"]

        # Verify agent is always on a walkable tile in both levels
        outer_room = env.init_room_id
        inner_room = env.rooms_recursive_blueprints[outer_room, pos[0, 0], pos[0, 1]]
        assert env.rooms_instance[outer_room, pos[0, 0], pos[0, 1]]
        assert env.rooms_instance[inner_room, pos[1, 0], pos[1, 1]]
        assert env.current_room_id == inner_room

        if td["terminated"] or td["truncated"]:
            td = env.reset()

    # expand 8 test (rip RAM ?)
    env = WorkshopEnv(nb_expand=8, device=torch.device("cpu"), max_step=10_000)
    td = env.reset(seed=42)
    assert td["obs"]["agent_pos"].shape == (9, 2)
    for _ in range(200):
        action = torch.randint(0, 4, ())
        td = env.step(action)

    print("success!!!")


def main():
    print("hello sir")
    run_tests()


if __name__ == "__main__":
    main()
