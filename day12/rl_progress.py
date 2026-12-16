from collections import deque
from statistics import fmean

import torch
from tensordict import TensorDict


class EpisodeReturns:
    def __init__(self, num_envs: int, device: str | torch.device):
        self.active = torch.zeros(num_envs, device=device)
        self.completed = deque(maxlen=20)

    def record(self, transition: TensorDict) -> float | None:
        self.active += transition["reward"]
        done = (transition["terminated"] | transition["truncated"]).reshape(-1)
        self.completed.extend(self.active[done].tolist())
        self.active[done] = 0
        if self.completed:
            return fmean(self.completed)
        return None
