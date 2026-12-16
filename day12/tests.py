import torch
from env import WorkshopEnv
from pathlib import Path
from tabular_rl import EpsilonGreedyQLearningAgent
from time import perf_counter

from batch_env import BatchedWorkshopEnv
from inspect_recursive_policy import PolicyInspection, SIDES
from ppo import PPOAgent
from recursive_options import EAST, WEST, RecursiveOptions
from tensordict import TensorDict


DEMO = Path(__file__).with_name("demo_maze.txt")


def _test_batched_reset():
    env = WorkshopEnv(nb_expand=0, device="cpu", max_step=2, input_path=DEMO)
    batch = BatchedWorkshopEnv(env, 2)
    td = batch.reset(seed=42)
    row, _ = env.convert_agent_pos_to_global_pos(td["obs"]["agent_pos"][0]).tolist()
    env.reset(start_row=row)
    for action in (1, 0):
        scalar = env.step(torch.tensor(action))
        transition = batch.step(torch.tensor([action, 3]))
        assert bool((scalar == transition[0]).all())

    final_pos = transition["obs"]["agent_pos"].clone()
    assert transition["truncated"].tolist() == [True, True]
    reset = batch.reset_done(torch.tensor([True, False]))
    assert torch.equal(reset["obs"]["agent_pos"][1], final_pos[1])
    assert torch.equal(transition["obs"]["agent_pos"], final_pos)


def _test_ppo_advantages():
    agent = PPOAgent(max_levels=2, gamma=0.5, gae_lambda=1.0)
    rollout = TensorDict(
        {
            "reward": torch.tensor([[1.0], [2.0], [3.0]]),
            "value": torch.zeros(3, 1),
            "next_value": torch.tensor([[4.0], [5.0], [6.0]]),
            "terminated": torch.tensor([[False], [True], [False]]),
            "truncated": torch.tensor([[True], [False], [False]]),
        },
        batch_size=[3, 1],
    )
    expected = torch.tensor([[3.0], [2.0], [6.0]])
    torch.testing.assert_close(agent._advantages(rollout), expected)


def _test_recursive_options(input_path, base_moves, expanded_moves):
    env = WorkshopEnv(nb_expand=1, device="cpu", input_path=input_path)
    learner = RecursiveOptions(env)
    learner.train()
    assert learner.depth_results[0]["moves"] == base_moves
    option = (learner.max_depth, env.init_room_id, WEST, EAST)
    certificate = learner.certificate(option)
    assert certificate["moves"] == expanded_moves
    inspection = PolicyInspection(certificate, env.room_size)
    td = env.reset(start_row=62)
    env.max_step = None
    for number, action in enumerate(learner.primitive_actions(option), start=1):
        inspected = inspection.step(number)
        assert inspected["direction"] == SIDES[action]
        assert list(inspected["from"]) == env.convert_agent_pos_to_global_pos(td["obs"]["agent_pos"]).tolist()
        td = env.step(torch.tensor(action))
        assert not td["info"]["hit_wall"]
        assert list(inspected["to"]) == env.convert_agent_pos_to_global_pos(td["obs"]["agent_pos"]).tolist()
    assert td["terminated"] and env.step_count == expanded_moves


def run_tests():
    _test_batched_reset()
    _test_ppo_advantages()
    _test_recursive_options(DEMO, 34, 184)
    sample = Path(__file__).with_name("small_test_input.txt")
    if sample.is_file():
        _test_recursive_options(sample, 40, 222)
    env = WorkshopEnv(nb_expand=0, device=torch.device("cpu"), input_path=DEMO)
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

    # Preview crossing from room A to room B, then take the same step.
    start_pos = env.compute_local_pos_from_global_pos(torch.tensor([2, 4]))
    env.agent_pos = start_pos
    env.current_mundane_room_id = env.rooms_map["A"].id
    next_pos = env.compute_next_agent_pos(torch.tensor([0, 1]))
    assert env.convert_agent_pos_to_global_pos(next_pos).tolist() == [2, 5]
    assert env.convert_agent_pos_to_global_pos(env.agent_pos).tolist() == [2, 4]
    assert env.current_mundane_room_id == env.rooms_map["A"].id
    td = env.step(torch.tensor(1))
    assert torch.equal(td["obs"]["agent_pos"], next_pos)
    assert env.current_mundane_room_id == env.rooms_map["B"].id

    # expand 1 test and stuff
    env = WorkshopEnv(nb_expand=1, device=torch.device("cpu"), max_step=500, input_path=DEMO)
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
    env = WorkshopEnv(nb_expand=8, device=torch.device("cpu"), max_step=10_000, input_path=DEMO)
    td = env.reset(seed=42)
    assert td["obs"]["agent_pos"].shape == (10, 2)
    assert env.max_grid_size == 9_765_625
    for _ in range(200):
        action = torch.randint(0, 4, ())
        td = env.step(action)

    _test_puzzle_input()

    agent = EpsilonGreedyQLearningAgent(
        observation_space=2,
        action_space=2,
        device="cpu",
        exploration_epsilon=0.0,
        step_size=0.5,
        gamma=0.9,
    )
    for terminated, expected_value in ((False, 3.3), (True, 1.5)):
        agent.Q.copy_(torch.tensor([[0.0, 2.0], [4.0, 3.0]]))
        expected_table = agent.Q.clone()
        expected_table[0, 1] = expected_value
        agent.update(0, torch.tensor(1), 1, torch.tensor(1.0), terminated)
        torch.testing.assert_close(agent.Q, expected_table)

    print("success!!!")


def _test_puzzle_input():
    puzzle_input = Path(__file__).with_name("puzzle_input.txt")
    if not puzzle_input.is_file():
        return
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
        last_coordinate = env.max_grid_size - 1
        bottom_right = torch.tensor(
            [last_coordinate, last_coordinate], device=device
        )
        bottom_right_pos = env.compute_local_pos_from_global_pos(bottom_right)
        last_index = env.max_grid_size**2 - 1
        assert env.convert_agent_pos_to_global_index(bottom_right_pos) == last_index
        td = env.reset(seed=42)
        entrance = td["obs"]["agent_pos"]
        assert env.convert_agent_pos_to_global_pos(entrance)[1].item() == 0
        assert td["obs"]["local_room"][entrance[-1, 0], 0]
        can_move_right = bool(td["obs"]["local_room"][entrance[-1, 0], 1])
        td = env.step(torch.tensor(1, device=device))
        assert td["info"]["progress"].item() == int(can_move_right)

if __name__ == "__main__":
    run_tests()
