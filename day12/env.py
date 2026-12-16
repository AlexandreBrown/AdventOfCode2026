import random
from pathlib import Path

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


class ProgressCutoff:
    def __init__(self, patience, batch_shape, device):
        self.patience = patience
        self.furthest = torch.zeros(batch_shape, dtype=torch.long, device=device)
        self.last_progress = torch.zeros_like(self.furthest)

    def reset(self, done):
        self.furthest[done] = 0
        self.last_progress[done] = 0

    def record(self, column, step, transition):
        progress = column > self.furthest
        self.furthest = torch.maximum(self.furthest, column)
        self.last_progress = torch.where(progress, step, self.last_progress)
        stalled = step - self.last_progress >= self.patience
        stalled = stalled & ~transition["terminated"] & ~transition["truncated"]
        transition["truncated"] |= stalled
        transition["info", "stalled"] = stalled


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
            self.stall_steps = None
            self.progress_cutoff = None
            self.step_penalty = step_penalty
            self.wall_penalty = wall_penalty
            self.progress_weight = 1.0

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

          Level 0: T's blueprint                Level 1: inside room A
          [A] B  B  X  X                         #  #  .  #  #
           X  J  T  D  X                         #  #  #  #  #
           A  U  B  K  A                        [.] .  .  .  .
           X  X  B  X  X                         #  #  #  #  #
           X  X  B  X  X                         #  #  .  #  #
          (0, 0) picks room A     -- zoom -->   (2, 0) picks its doorway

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
        if pos.shape[-2] == 1:
            return torch.full(pos.shape[:-2], self.init_room_id, dtype=torch.long, device=pos.device)

        room_id = self.init_room_id
        for level in pos[..., :-1, :].unbind(dim=-2):
            row = level[..., 0]
            col = level[..., 1]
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

    def reset(self, seed: int | None = None, start_row: int | None = None) -> TensorDict:
        if seed is not None:
            self.set_seed(seed)

        with torch.device(self.device):
            if start_row is None:
                agent_pos, room_id = self.compute_new_starting_agent_pos()
            else:
                if not 0 <= start_row < self.max_grid_size:
                    raise ValueError(f"Entrance row {start_row} is outside the workshop")
                global_pos = torch.tensor([start_row, 0])
                agent_pos = self.compute_local_pos_from_global_pos(global_pos)
                room_id = self._get_mundane_room_id(agent_pos)
                if not self.rooms_instance[room_id, agent_pos[-1, 0], 0]:
                    raise ValueError(f"Entrance row {start_row} is blocked by a wall")

            self.agent_pos = agent_pos
            self.current_mundane_room_id = room_id
            self.step_count = 0
            if self.stall_steps is not None:
                self.progress_cutoff = ProgressCutoff(self.stall_steps, (), self.device)
            obs = self._get_obs()
            info = {}

        return TensorDict({"obs": obs, "info": info}, device=self.device)

    def _get_obs(self) -> TensorDict:
        return self._observe(self.agent_pos, self.current_mundane_room_id)

    def _observe(self, agent_pos: torch.Tensor, room_id: torch.Tensor) -> TensorDict:
        return TensorDict(
            {
                "agent_pos": agent_pos.clone(),
                "local_room": self.rooms_instance[room_id].clone(),
            },
            batch_size=agent_pos.shape[:-2],
            device=self.device,
        )

    def step(self, action: torch.Tensor) -> TensorDict:
        self.step_count += 1
        delta = self.action_deltas[action]
        self.agent_pos, self.current_mundane_room_id, transition = self._step_agents(
            self.agent_pos, self.current_mundane_room_id, delta, self.step_count
        )
        if self.progress_cutoff is not None:
            column = self.convert_agent_pos_to_global_pos(self.agent_pos)[1]
            self.progress_cutoff.record(column, self.step_count, transition)
        return transition

    def _step_agents(
        self,
        agent_pos: torch.Tensor,
        room_id: torch.Tensor,
        delta: torch.Tensor,
        step_count: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, TensorDict]:
        next_pos, next_room_id = self._move_agents(agent_pos, room_id, delta)
        terminated = (next_pos[..., 1] == self.room_size - 1).all(dim=-1)
        truncated = torch.zeros_like(terminated)
        if self.max_step is not None:
            truncated = torch.as_tensor(step_count, device=self.device) >= self.max_step

        hit_wall = (next_pos == agent_pos).all(dim=-1).all(dim=-1)
        progress = (delta[..., 1] * ~hit_wall).float()
        reward = progress * self.progress_weight + self.step_penalty
        reward = reward + hit_wall.float() * self.wall_penalty + terminated.float() * 10.0
        transition = TensorDict(
            {
                "obs": self._observe(next_pos, next_room_id),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": {"hit_wall": hit_wall, "progress": progress},
            },
            batch_size=agent_pos.shape[:-2],
            device=self.device,
        )
        return next_pos, next_room_id, transition

    def compute_next_agent_pos(self, delta: torch.Tensor) -> torch.Tensor:
        """Return the position after an attempted move without updating the agent."""
        next_pos, _ = self._compute_next_agent_pos_and_room_id(delta)
        return next_pos

    def _compute_next_agent_pos_and_room_id(
        self, delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._move_agents(self.agent_pos, self.current_mundane_room_id, delta)

    def _move_agents(
        self, agent_pos: torch.Tensor, room_id: torch.Tensor, delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        next_global_pos = self.convert_agent_pos_to_global_pos(agent_pos) + delta
        clamped_pos = next_global_pos.clamp(0, self.max_grid_size - 1)
        in_bounds = (next_global_pos == clamped_pos).all(dim=-1)

        next_pos = self.compute_local_pos_from_global_pos(clamped_pos)
        next_room_id = self._get_mundane_room_id(next_pos)
        row = next_pos[..., -1, 0]
        col = next_pos[..., -1, 1]
        can_move = in_bounds & self.rooms_instance[next_room_id, row, col]
        next_pos = torch.where(can_move[..., None, None], next_pos, agent_pos)
        next_room_id = torch.where(can_move, next_room_id, room_id)
        return next_pos, next_room_id

    def convert_agent_pos_to_global_pos(self, agent_pos: torch.Tensor) -> torch.Tensor:
        """
        Converts hierarchical local coord to the global coord (global_row, global_col) in the fully expanded grid
        """
        return (agent_pos * self.powers).sum(dim=-2)

    def convert_agent_pos_to_global_index(self, agent_pos: torch.Tensor) -> int:
        """Return the position's index when the full grid is read row by row."""
        row, col = self.convert_agent_pos_to_global_pos(agent_pos).tolist()
        return row * self.max_grid_size + col

    def compute_local_pos_from_global_pos(
        self, global_pos: torch.Tensor
    ) -> torch.Tensor:
        return (global_pos.unsqueeze(-2) // self.powers) % self.room_size
