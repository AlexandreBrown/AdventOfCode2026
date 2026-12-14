import torch
from env import WorkshopEnv
from pathlib import Path
from time import perf_counter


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


if __name__ == "__main__":
    run_tests()
