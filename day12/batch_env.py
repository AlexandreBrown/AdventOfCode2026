import torch
from tensordict import TensorDict

from env import ProgressCutoff, WorkshopEnv


class BatchedWorkshopEnv:
    """Step several agents together using one set of workshop blueprints."""

    def __init__(self, env: WorkshopEnv, num_envs: int):
        if num_envs < 1:
            raise ValueError("The number of environments must be positive")

        self.env = env
        self.num_envs = num_envs
        self.device = env.device
        self.room_size = env.room_size
        self.nb_levels = env.nb_levels
        self.max_grid_size = env.max_grid_size
        self.action_deltas = env.action_deltas
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.agent_pos = None
        self.progress_cutoff = None
        if env.stall_steps is not None:
            self.progress_cutoff = ProgressCutoff(env.stall_steps, (num_envs,), self.device)

    def reset(self, seed: int | None = None) -> TensorDict:
        if seed is not None:
            self.env.set_seed(seed)

        self.agent_pos, self.current_mundane_room_id = self._sample_starts(self.num_envs)
        self.step_count.zero_()
        if self.progress_cutoff is not None:
            self.progress_cutoff.reset(torch.ones_like(self.step_count, dtype=torch.bool))
        return self._current_transition()

    def get_obs(self) -> TensorDict:
        self._require_reset()
        return self.env._observe(self.agent_pos, self.current_mundane_room_id)

    def step(self, actions: torch.Tensor) -> TensorDict:
        self._require_reset()
        if actions.shape != (self.num_envs,):
            raise ValueError(f"Expected {self.num_envs} actions, one per environment")

        delta = self.action_deltas[actions.to(device=self.device, dtype=torch.long)]
        self.step_count += 1
        self.agent_pos, self.current_mundane_room_id, transition = self.env._step_agents(
            self.agent_pos, self.current_mundane_room_id, delta, self.step_count
        )
        if self.progress_cutoff is not None:
            columns = self.env.convert_agent_pos_to_global_pos(self.agent_pos)[:, 1]
            self.progress_cutoff.record(columns, self.step_count, transition)
        return transition

    def reset_done(self, done: torch.Tensor) -> TensorDict:
        self._require_reset()
        if done.shape != (self.num_envs,):
            raise ValueError(f"Expected {self.num_envs} flags, one per environment")

        done = done.to(device=self.device, dtype=torch.bool)
        count = int(done.sum())
        if count:
            positions, room_ids = self._sample_starts(count)
            self.agent_pos[done] = positions
            self.current_mundane_room_id[done] = room_ids
            self.step_count[done] = 0
            if self.progress_cutoff is not None:
                self.progress_cutoff.reset(done)
        return self._current_transition()

    def _sample_starts(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.zeros(
            (count, self.nb_levels, 2), dtype=torch.long, device=self.device
        )
        positions[:, :-1, 0] = torch.randint(
            self.room_size, (count, self.nb_levels - 1), device=self.device
        )
        room_ids = self.env._get_mundane_room_id(positions)
        entrances = self.env.rooms_instance[room_ids, :, 0]
        positions[:, -1, 0] = torch.multinomial(entrances.float(), 1).squeeze(-1)
        return positions, room_ids

    def _require_reset(self) -> None:
        if self.agent_pos is None:
            raise RuntimeError("Reset the batched workshop before using it")

    def _current_transition(self) -> TensorDict:
        return TensorDict(
            {"obs": self.get_obs(), "info": {}},
            batch_size=[self.num_envs],
            device=self.device,
        )
