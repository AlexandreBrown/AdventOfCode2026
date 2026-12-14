import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tensordict import TensorDict


class Room:
    def __init__(self, name: str, raw_recursive_blueprint: str, raw_instance: str):
        self.name = name
        self.id = -1
        blueprint_rows = self._parse_square_rows(raw_recursive_blueprint, "blueprint")
        self.recursive_blueprint = "".join(blueprint_rows)
        self.instance = self._parse_raw_instance(raw_instance)
        if len(blueprint_rows) != self.instance.shape[0]:
            raise ValueError(
                f'Room "{self.name}" must use the same size for both grids'
            )

    def _parse_square_rows(self, raw_grid: str, grid_name: str) -> list[str]:
        rows = ["".join(line.split()) for line in raw_grid.strip().splitlines()]
        if not rows or any(len(row) != len(rows) for row in rows):
            raise ValueError(
                f'Room "{self.name}" must have a nonempty square {grid_name}'
            )
        return rows

    def _parse_raw_instance(self, raw_instance: str) -> torch.Tensor:
        rows = self._parse_square_rows(raw_instance, "mundane grid")
        instance_values = []
        for tile in "".join(rows):
            if tile not in "#.":
                raise ValueError(f'Room "{self.name}" has an unknown tile {tile!r}')
            instance_values.append(tile == ".")
        room_size = len(rows)
        return torch.tensor(instance_values, dtype=torch.bool).reshape(
            room_size, room_size
        )


class WorkshopEnv:
    def __init__(
        self,
        nb_expand: int = 8,
        device: torch.device | None = None,
        max_step: int | None = 100_000_000,
        step_penalty: float = -0.01,
        wall_penalty: float = -0.05,
        input_path: str | Path = Path(__file__).with_name("small_test_input.txt"),
    ):
        if device is None:
            device = torch.accelerator.current_accelerator(
                check_available=True
            ) or torch.device("cpu")
        self.device = torch.device(device)
        self.input_path = Path(input_path)
        with torch.device(self.device):
            self.nb_expand = nb_expand
            # Count T's blueprint, each expansion, and the final mundane tile.
            self.nb_levels = self.nb_expand + 2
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
        self.room_size = self.rooms_map["T"].instance.shape[0]
        self.max_grid_size = self.room_size**self.nb_levels
        if self.max_grid_size > torch.iinfo(torch.long).max:
            raise ValueError("Expanded workshop is too wide for 64-bit!")

        exponents = torch.arange(self.nb_levels - 1, -1, -1, dtype=torch.long)
        self.powers = (self.room_size**exponents).unsqueeze(1)

        self.rooms_recursive_blueprints = torch.tensor(
            [
                [
                    self.get_room_id_from_name(child_name)
                    for child_name in room.recursive_blueprint
                ]
                for room in self.rooms_map.values()
            ],
            dtype=torch.long,
        ).reshape(len(self.rooms_map), self.room_size, self.room_size)

        self.rooms_instance = torch.stack(
            [r.instance for r in self.rooms_map.values()]
        )  # We index using (room_id, row, col)

        self.rooms_id = torch.tensor(
            [r.id for r in self.rooms_map.values()], dtype=torch.long
        )

        self.init_room_id = self.rooms_map["T"].id

    def create_rooms_map(self) -> dict[str, Room]:
        rooms_lines = self._read_rooms_lines()
        rooms_map = self._parse_rooms_map(rooms_lines)
        self._validate_rooms_map(rooms_map)
        return rooms_map

    def _read_rooms_lines(self) -> dict[str, list[str]]:
        room_lines: dict[str, list[str]] = {}
        current_lines: list[str] | None = None
        for raw_line in self.input_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            words = line.split()
            # The room label includes quotes and a trailing colon.
            if (
                len(words) == 2
                and words[0] == "Room"
                and len(words[1]) == 4
                and words[1].startswith('"')
                and words[1].endswith('":')
            ):
                name = words[1][1]
                if name in room_lines:
                    raise ValueError(f'Duplicate room name "{name}"')
                current_lines = []
                room_lines[name] = current_lines
            elif current_lines is not None:
                current_lines.append(line)
            elif line:
                raise ValueError(f"Expected room definitions in {self.input_path}")

        if not room_lines:
            raise ValueError(f"Expected room definitions in {self.input_path}")

        return room_lines

    def _parse_rooms_map(self, rooms_lines: dict[str, list[str]]) -> dict:
        rooms_map: dict[str, Room] = {}
        for name, lines in rooms_lines.items():
            body = "\n".join(lines)
            grids = [grid for grid in body.split("\n\n") if grid.strip()]
            if len(grids) != 2:
                raise ValueError(
                    f'Room "{name}" must have a blueprint and a mundane grid'
                )
            blueprint, instance = grids
            room = Room(name, blueprint, instance)
            room.id = len(rooms_map)
            rooms_map[name] = room

        if "T" not in rooms_map:
            raise ValueError('The workshop needs a starting room named "T"')

        return rooms_map

    def _validate_rooms_map(self, rooms_map: dict[str, Room]):
        expected_grid_shape = rooms_map["T"].instance.shape
        for room in rooms_map.values():
            if room.instance.shape != expected_grid_shape:
                raise ValueError(
                    f'Room "{room.name}" must use the same grid size as room "T"'
                )
            unknown_rooms = set(room.recursive_blueprint).difference(rooms_map)
            if unknown_rooms:
                raise ValueError(
                    f'Room "{room.name}" references unknown rooms: {unknown_rooms}'
                )

    def get_room_id_from_name(self, name: str) -> int:
        return self.rooms_map[name].id

    def compute_new_starting_agent_pos(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Pick a starting tile by zooming in along the workshop's left edge.

        Think of clicking through zoom levels in Google Earth. Open T's map first.
        Click a room to see what's inside it. If the next map still shows room names, click another room.
        Once you see walls and floors, our last click picks the tile where the agent starts.

        With zero recursive expansions, it takes two clicks, example :

          Level 0: T's blueprint                Level 1: inside room 9
          [9] 2  t  t  9                         #  #  .  #  #
           2  9  2  9  t                         #  #  #  .  #
           T  T  t  2  T                        [.] .  #  .  .
           t  t  t  2  9                         #  .  #  #  #
           9  9  t  9  t                         #  #  .  #  #
          (0, 0) picks room 9     -- zoom -->   (2, 0) picks its doorway

        So we store the grid as a set of local coordinates where each local coord is a (row,col) coord inside a zoom_level.
        So final tensor is of shape (nb_levels, 2) ex:
        [
            [0,0], # zoom level 0 , row 0 col 0
            [2,0]  # zoom level 1 , row 2 col 0
        ]

        Problem says we need to start on the workshop's left edge (stay in column 0 at every zoom).
        We pick a random row along that edge in each blueprint, then use the left doorway when you reach the final level map.
        """
        agent_pos = torch.zeros(
            (self.nb_levels, 2), dtype=torch.long, device=self.device
        )
        agent_pos[:-1, 0] = self._sample_left_edge_blueprint_rows()
        agent_pos[-1, 0], current_mundane_room_id = self._pick_free_entrance(agent_pos)
        return agent_pos, current_mundane_room_id

    def _sample_left_edge_blueprint_rows(self):
        """
        We can randomly pick all left edge rows in one shot because until we are at the mundane tile,
        all tiles have same the dimension and every row INDEX is a valid choice.
        Ex:
        t....
        2....
        T....
        t....

        We can randomly pick any row index from this blueprint regardless of previous zoom level blueprint.

        So here we return a random row index for nb_levels -1 entries (because last level is the mundane tile in which we can't pick the row in advance since we must only pick a free entrance for this one).
        """
        return torch.randint(
            low=0, high=self.room_size, size=(self.nb_levels - 1,), device=self.device
        )

    def _get_mundane_room_id(self, pos: torch.Tensor) -> torch.Tensor:
        """
        Follow the blueprint coordinates from T to the mundane room.
        Each step we look at the recursive blueprint of a room and then we pick the entry at the (row,col) currently stored for this zoom level in pos.
        So we are essentially starting from T and zooming to the stored (row,col) pos for that init zoom level 0, then at zoom level 1 we zoom into (row,col) stored for level 1, etc.
        The last pair in pos picks a tile inside that room instance so we stop just before picking the (row,col) in that actual room instance (because we only want the room id of the last/mundane room).
        """
        room_id = self.init_room_id
        for row, col in pos[:-1]:
            room_id = self.rooms_recursive_blueprints[room_id, row, col]
        return room_id

    def _pick_free_entrance(self, agent_pos: torch.Tensor):
        current_room_id = self._get_mundane_room_id(agent_pos)
        open_rows = self.rooms_instance[current_room_id, :, 0].nonzero().squeeze(1)
        entrance_idx = torch.randint(open_rows.numel(), (), device=self.device)
        return open_rows[entrance_idx], current_room_id

    def set_seed(self, seed: int):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    def reset(self, seed: int | None = None) -> TensorDict:
        if seed is not None:
            self.set_seed(seed)

        with torch.device(self.device):
            self.agent_pos, self.current_mundane_room_id = (
                self.compute_new_starting_agent_pos()
            )
            self.step_count = 0
            obs = self._get_obs()
            info = {}

        return TensorDict({"obs": obs, "info": info}, device=self.device)

    def _get_obs(self) -> TensorDict:
        return TensorDict(
            {
                "agent_pos": self.agent_pos.clone(),
                "local_room": self.rooms_instance[self.current_mundane_room_id].clone(),
            },
            device=self.device,
        )

    def step(self, action: torch.Tensor) -> TensorDict:
        with torch.device(self.device):
            self.step_count += 1

            old_pos = self.agent_pos
            old_global_col = self.convert_agent_pos_to_global_pos(self.agent_pos)[1]

            delta = self.action_deltas[action]  # (2,) : (d_row, d_col)

            self.agent_pos, self.current_mundane_room_id = (
                self._compute_next_agent_pos_and_room_id(delta)
            )
            last_column = self.room_size - 1
            terminated = bool(torch.all(self.agent_pos[:, 1] == last_column))
            if self.max_step is None:
                truncated = False
            else:
                truncated = self.step_count >= self.max_step

            new_global_col = self.convert_agent_pos_to_global_pos(self.agent_pos)[1]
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

    def compute_next_agent_pos(self, delta: torch.Tensor) -> torch.Tensor:
        """Return the position after an attempted move without updating the agent."""
        next_pos, _ = self._compute_next_agent_pos_and_room_id(delta)
        return next_pos

    def _compute_next_agent_pos_and_room_id(
        self, delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_pos = self.convert_agent_pos_to_global_pos(self.agent_pos)

        advanced_global_pos = global_pos + delta

        is_new_pos_within_bounds = (advanced_global_pos >= 0).all() and (
            advanced_global_pos < self.max_grid_size
        ).all()
        if is_new_pos_within_bounds:
            next_pos = self.compute_local_pos_from_global_pos(advanced_global_pos)
            next_mundane_room_id = self._get_mundane_room_id(next_pos)
            next_mundane_room_agent_row, next_mundane_room_agent_col = next_pos[-1]
            is_new_position_a_free_space = self.rooms_instance[
                next_mundane_room_id,
                next_mundane_room_agent_row,
                next_mundane_room_agent_col,
            ]
            if is_new_position_a_free_space:
                return next_pos, next_mundane_room_id

        return self.agent_pos, self.current_mundane_room_id

    def convert_agent_pos_to_global_pos(self, agent_pos: torch.Tensor) -> torch.Tensor:
        """
        Converts hierarchical local coord to the global coord (global_row, global_col) in the fully expanded grid
        """
        return (agent_pos * self.powers).sum(dim=0)

    def compute_local_pos_from_global_pos(
        self, global_pos: torch.Tensor
    ) -> torch.Tensor:
        return (global_pos.unsqueeze(0) // self.powers) % self.room_size


def run_tests():
    env = WorkshopEnv(nb_expand=0, device=torch.device("cpu"))
    td = env.reset(seed=42)

    # The T blueprint selects a room, then the final pair selects its doorway.
    entrance_pos = td["obs"]["agent_pos"]
    assert entrance_pos.shape == (2, 2)
    assert entrance_pos[:, 1].tolist() == [0, 0]
    assert entrance_pos[-1].tolist() == [2, 0]
    assert env.max_grid_size == 25
    entrance_room = env.rooms_recursive_blueprints[
        env.init_room_id, entrance_pos[0, 0], 0
    ]
    assert env.current_mundane_room_id == entrance_room

    # Bump into top wall at (1, 0)
    td = env.step(torch.tensor(0))
    assert bool(td["info"]["hit_wall"]) is True
    assert torch.equal(td["obs"]["agent_pos"], entrance_pos)

    # Preview crossing from room 9 to room 2, then take the same step.
    start_pos = env.compute_local_pos_from_global_pos(torch.tensor([2, 4]))
    env.agent_pos = start_pos
    env.current_mundane_room_id = env.rooms_map["9"].id
    next_pos = env.compute_next_agent_pos(torch.tensor([0, 1]))
    assert env.convert_agent_pos_to_global_pos(next_pos).tolist() == [2, 5]
    assert env.convert_agent_pos_to_global_pos(env.agent_pos).tolist() == [2, 4]
    assert env.current_mundane_room_id == env.rooms_map["9"].id
    td = env.step(torch.tensor(1))
    assert torch.equal(td["obs"]["agent_pos"], next_pos)
    assert env.current_mundane_room_id == env.rooms_map["2"].id

    # expand 1 test and stuff
    env = WorkshopEnv(nb_expand=1, device=torch.device("cpu"), max_step=500)
    td = env.reset(seed=42)
    assert td["obs"]["agent_pos"].shape == (3, 2)
    assert env.max_grid_size == 125

    # random action tests
    for _ in range(200):
        action = torch.randint(0, 4, ())
        td = env.step(action)
        pos = td["obs"]["agent_pos"]

        # Follow both blueprint pairs and check the tile in the selected room.
        first_row, first_col = pos[0]
        first_room = env.rooms_recursive_blueprints[
            env.init_room_id, first_row, first_col
        ]
        mundane_room = env.rooms_recursive_blueprints[first_room, pos[1, 0], pos[1, 1]]
        assert env.rooms_instance[mundane_room, pos[2, 0], pos[2, 1]]
        assert env.current_mundane_room_id == mundane_room

        if td["terminated"] or td["truncated"]:
            td = env.reset()

    # expand 8 test (rip RAM ?)
    env = WorkshopEnv(nb_expand=8, device=torch.device("cpu"), max_step=10_000)
    td = env.reset(seed=42)
    assert td["obs"]["agent_pos"].shape == (10, 2)
    assert env.max_grid_size == 9_765_625
    for _ in range(200):
        action = torch.randint(0, 4, ())
        td = env.step(action)

    # Time construction test
    puzzle_input = Path(__file__).with_name("puzzle_input.txt")
    devices = [torch.device("cpu")]
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is not None:
        devices.append(accelerator)
    else:
        print(
            "Skipping the GPU test because no accelerator is available (in this economy, this is understandable!)"
        )

    for device in devices:
        if device.type != "cpu":
            torch.accelerator.synchronize(device)
        start_time = perf_counter()
        env = WorkshopEnv(device=device, input_path=puzzle_input)
        if device.type != "cpu":
            torch.accelerator.synchronize(device)
        elapsed_ms = (perf_counter() - start_time) * 1_000
        print(f"Created the 19x19 WorkshopEnv on {device} in {elapsed_ms:.3f} ms")

        assert env.rooms_recursive_blueprints.shape == (36, 19, 19)
        assert env.rooms_instance.shape == (36, 19, 19)
        assert env.max_grid_size == 19**10
        td = env.reset(seed=42)
        entrance = td["obs"]["agent_pos"]
        assert env.convert_agent_pos_to_global_pos(entrance)[1].item() == 0
        assert td["obs"]["local_room"][entrance[-1, 0], 0]
        can_move_right = bool(td["obs"]["local_room"][entrance[-1, 0], 1])
        td = env.step(torch.tensor(1, device=device))
        assert td["info"]["progress"].item() == int(can_move_right)

    print("success!!!")


def main():
    run_tests()


if __name__ == "__main__":
    main()
