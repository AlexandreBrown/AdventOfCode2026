import torch


class EntranceBandit:
    """Learn an entrance preference from the navigation agent's own episodes."""

    def __init__(self, env):
        self.limit = env.max_step or 1
        self.width = env.max_grid_size
        rows = torch.arange(self.width, device=env.device)
        positions = torch.stack((rows, torch.zeros_like(rows)), dim=1)
        local = env.compute_local_pos_from_global_pos(positions)
        rooms = env._get_mundane_room_id(local)
        self.rows = rows[env.rooms_instance[rooms, local[:, -1, 0], 0]].tolist()
        self.values = {row: 0.0 for row in self.rows}
        self.attempts = {row: 0 for row in self.rows}
        self.crossings = {row: None for row in self.rows}

    def choose(self, epsilon):
        untried = [row for row in self.rows if not self.attempts[row]]
        if untried or float(torch.rand(())) < max(0.1, epsilon):
            choices = untried or self.rows
            return choices[int(torch.randint(len(choices), ()))]
        return max(self.rows, key=self.score)

    def observe(self, entrance, terminated, steps, furthest):
        if terminated:
            crossing = self.crossings[entrance]
            self.crossings[entrance] = steps if crossing is None else min(crossing, steps)
            reward = 2.0 - min(steps / self.limit, 1.0)
        else:
            reward = -1.0 + furthest / max(self.width - 1, 1)
        rate = 0.15 if self.attempts[entrance] else 1.0
        self.values[entrance] += rate * (reward - self.values[entrance])
        self.attempts[entrance] += 1

    def score(self, row):
        crossing = self.crossings[row]
        if crossing is not None:
            return 2.0 - 0.5 * crossing / self.limit + 0.01 * self.values[row]
        return self.values[row]
