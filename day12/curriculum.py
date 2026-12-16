from dataclasses import dataclass
from pathlib import Path

from env import WorkshopEnv


@dataclass(frozen=True)
class MazeStage:
    maze: str
    expansions: int

    @property
    def label(self):
        return f"{self.maze}_{self.expansions}"

    def build_env(self, device, episode_steps):
        filename = "puzzle_input.txt" if self.maze == "full" else "small_test_input.txt"
        return WorkshopEnv(
            nb_expand=self.expansions,
            device=device,
            max_step=episode_steps,
            step_penalty=-0.25,
            wall_penalty=-0.10,
            input_path=Path(__file__).with_name(filename),
        )


def parse_stages(text, default_maze):
    stages = []
    for entry in text.split(","):
        entry = entry.strip()
        if ":" in entry:
            maze, depth = entry.split(":", 1)
        else:
            maze, depth = default_maze, entry
        expansions = int(depth)
        if maze not in ("sample", "full") or expansions < 0:
            raise ValueError(f"Invalid maze stage {entry!r}. Use sample:0 or full:8.")
        stages.append(MazeStage(maze, expansions))
    return stages
