import torch
from env import WorkshopEnv


def main():
    env = WorkshopEnv(
        nb_expand=8,
        device=torch.device("cpu"),
        max_step=1_000_000,
        step_penalty=-0.01,
        wall_penalty=-0.05,
        input_path="day12/puzzle_input.txt",
    )
    print("Created env successfully!")


if __name__ == "__main__":
    main()
