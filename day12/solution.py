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
            # Count T's blueprint, each expansion, and the final mundane tile.
            self.nb_levels = self.nb_expand + 2
            self.room_size = 5
            self.max_grid_size = self.room_size**self.nb_levels
            exponents = torch.arange(self.nb_levels - 1, -1, -1, dtype=torch.long)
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

    print("success!!!")


def main():
    print("hello sir")
    run_tests()


if __name__ == "__main__":
    main()
